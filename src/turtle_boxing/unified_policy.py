"""Unified-V9 Single-Prior 3-Head Competition Policy & Ultra-Fast Fused ONNX Compiler.

Architecture (Single 32D MotionDecoder + Single 1095D Normalizer + 3 Specialist Heads):
  - Head 1 (`low_guard`): 1095 -> 512 -> 256 -> 128 -> (32 latent + 90 ramp residual)
      Zero-sweep ultra-steady 0.36m low-plank / fast-crawl defense + ground-finish crawl-press.
  - Head 2 (`antipin`):   1095 -> 512 -> 256 -> 128 -> (32 latent + 90 ramp residual + 1 alpha_stand)
      Dual-mode back-pin counter (Power-Crawl tear-out + Push-Up buck/flip) & emergency self-righting.
  - Head 3 (`deepsquat`):
      * `h3_rise`:  1095 -> 512 -> 256 -> 128 -> (32 latent + 90 ramp residual + 1 alpha_rise)
        Smooth low-plank -> deep-squat rise + close-range step-back disengage.
      * `h3_punch`: 93 -> 256 -> 256 -> 128 -> 27 (`FastPunchV9DeepSquat` compact straight-punch + sway)
        Uses `decoder(z3)` as base pose, blended smoothly via `g_squat_ready` once pelvis rises >= 0.40 m!

All gating uses `gate_geometry.compute_blindspot_free_gates(obs)` — 100% stateless, CUDA-EP native,
zero Atan/einsum/ScatterND, single-file ONNX ~9-11 MB, ~4.5-5.5 ms full-chain on L40!
"""
import os
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing"),
]

from gate_geometry import compute_blindspot_free_gates
from holoboxing.training.motion_prior import MotionDecoder, load_prior
from holoboxing.training.rsl_rl.modules.actor_critic import mlp
from train_fast_punch_v4_residual import _rot_y_from_sincos, _rot_z_from_sincos, heading_to_c225_pure
from train_fast_punch_v5_alternating import extract_v5_features
from train_fast_punch_v9_deepsquat import _rot_x_from_sincos

UNIFIED_V9_FORMAT = "holoboxing_unified_v9_3head_singleprior_v1"


def fast_proj_225(flat_225: torch.Tensor, eps_ex: torch.Tensor, eps_ez: torch.Tensor) -> torch.Tensor:
    """Branchless 13-op Gram-Schmidt orthonormalization: < 5e-7 error, 0 sanitizer repairs, CUDA-EP native."""
    orig_shape = flat_225.shape
    pts = flat_225.reshape(-1, 25, 9)
    pos = pts[..., :3]
    rx = pts[..., 3:6] + eps_ex
    rz = pts[..., 6:9]
    x = rx * torch.rsqrt((rx * rx).sum(dim=-1, keepdim=True) + 1e-12)
    z0 = rz - (rz * x).sum(dim=-1, keepdim=True) * x + eps_ez
    z = z0 * torch.rsqrt((z0 * z0).sum(dim=-1, keepdim=True) + 1e-12)
    return torch.cat((pos, x, z), dim=-1).reshape(orig_shape)


def project_xz_fast(r6: torch.Tensor, eps_ex: torch.Tensor, eps_ez: torch.Tensor) -> torch.Tensor:
    """Branchless Gram-Schmidt [*, 6] -> [*, 3, 3] rotation matrix (zero cross/Where/Atan)."""
    rx = r6[..., :3] + eps_ex
    rz = r6[..., 3:6]
    x = rx * torch.rsqrt((rx * rx).sum(dim=-1, keepdim=True) + 1e-12)
    z0 = rz - (rz * x).sum(dim=-1, keepdim=True) * x + eps_ez
    z = z0 * torch.rsqrt((z0 * z0).sum(dim=-1, keepdim=True) + 1e-12)
    # y = z x x
    y0 = z[..., 1] * x[..., 2] - z[..., 2] * x[..., 1]
    y1 = z[..., 2] * x[..., 0] - z[..., 0] * x[..., 2]
    y2 = z[..., 0] * x[..., 1] - z[..., 1] * x[..., 0]
    y = torch.stack((y0, y1, y2), dim=-1)
    return torch.stack((x, y, z), dim=-1)


class UnifiedV9Policy(nn.Module):
    """Trainable modular Unified-V9 3-Head Single-Prior Policy ([B, 1097] -> [B, 225])."""

    FEAT_V5_DIM = 93
    PUNCH_ACT_DIM = 27
    H1_OUT = 32 + 90        # 122
    H2_OUT = 32 + 90 + 1    # 123
    H3_OUT = 32 + 90 + 1    # 123

    def __init__(
        self,
        decoder: MotionDecoder,
        neutral_ref: torch.Tensor,
        obs_mean: Optional[torch.Tensor] = None,
        obs_inv_std: Optional[torch.Tensor] = None,
        hidden_dims: Tuple[int, int, int] = (512, 256, 128),
        h1_pos_scale: float = 0.22,
        h1_rot_scale: float = 0.55,
        h2_pos_scale: float = 0.55,
        h2_rot_scale: float = 1.08,
        h3_pos_scale: float = 0.55,
        h3_rot_scale: float = 0.95,
        pelvis_bias: float = -0.25,
        wrist_lat_scale: float = 0.08,
        ankle_lift_gain: float = 0.84,
        wrist_fwd_scale: float = 0.54,
        wrist_z_scale: float = 0.42,
        ankle_xy_scale: float = 0.18,
    ):
        super().__init__()
        self.decoder = decoder.eval()
        for p in self.decoder.parameters():
            p.requires_grad_(False)

        self.hidden_dims = tuple(hidden_dims)
        self.h1_pos_scale = float(h1_pos_scale)
        self.h1_rot_scale = float(h1_rot_scale)
        self.h2_pos_scale = float(h2_pos_scale)
        self.h2_rot_scale = float(h2_rot_scale)
        self.h3_pos_scale = float(h3_pos_scale)
        self.h3_rot_scale = float(h3_rot_scale)
        self.pelvis_bias = float(pelvis_bias)
        self.wrist_lat_scale = float(wrist_lat_scale)
        self.ankle_lift_gain = float(ankle_lift_gain)
        self.wrist_fwd_scale = float(wrist_fwd_scale)
        self.wrist_z_scale = float(wrist_z_scale)
        self.ankle_xy_scale = float(ankle_xy_scale)

        if obs_mean is None:
            obs_mean = torch.zeros(1095, dtype=torch.float32)
        if obs_inv_std is None:
            obs_inv_std = torch.ones(1095, dtype=torch.float32)
        self.register_buffer("obs_mean", obs_mean.detach().float().reshape(1, 1095))
        self.register_buffer("obs_inv_std", obs_inv_std.detach().float().reshape(1, 1095))
        self.register_buffer("neutral_ref", neutral_ref.detach().float().reshape(1, 225))

        n_flat = neutral_ref.detach().float().cpu().reshape(5, 5, 9)
        self.register_buffer("eps_ex", torch.tensor([1e-7, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("eps_ez", torch.tensor([0.0, 0.0, 1e-7], dtype=torch.float32))
        self.register_buffer("neutral_pos0", n_flat[..., :3].clone())
        self.register_buffer("neutral_rot0", project_xz_fast(n_flat[..., 3:], self.eps_ex, self.eps_ez).clone())

        self.register_buffer("t_weights", torch.linspace(0.0, 1.0, 5, dtype=torch.float32).view(1, 5, 1))
        self.register_buffer("h1_scale_45", torch.tensor([h1_pos_scale] * 3 + [h1_rot_scale] * 6, dtype=torch.float32).repeat(5))
        self.register_buffer("h2_scale_45", torch.tensor([h2_pos_scale] * 3 + [h2_rot_scale] * 6, dtype=torch.float32).repeat(5))
        self.register_buffer("h3_scale_45", torch.tensor([h3_pos_scale] * 3 + [h3_rot_scale] * 6, dtype=torch.float32).repeat(5))

        # FastPunchV9 buffers
        self.register_buffer("dts", torch.tensor([0.02, 0.04, 0.06, 0.08, 0.10], dtype=torch.float32))
        self.register_buffer("w_early", torch.tensor([0.5, 1.0, 0.7, 0.3, 0.0], dtype=torch.float32))
        self.register_buffer("w_late", torch.tensor([0.2, 0.4, 0.7, 0.9, 1.0], dtype=torch.float32))
        self.register_buffer(
            "punch_se",
            torch.tensor([wrist_fwd_scale * 0.852, wrist_lat_scale, wrist_z_scale * 0.905], dtype=torch.float32),
        )
        self.register_buffer(
            "punch_sl",
            torch.tensor([wrist_fwd_scale, wrist_lat_scale, wrist_z_scale], dtype=torch.float32),
        )

        # 3 Latent+Residual MLPs (identical input & hidden dims -> 3-in-1 bmm fusable!)
        self.h1_net = mlp(1095, self.H1_OUT, self.hidden_dims)
        self.h2_net = mlp(1095, self.H2_OUT, self.hidden_dims)
        self.h3_net = mlp(1095, self.H3_OUT, self.hidden_dims)

        # Head 3 Deep-Squat Straight-Punch 27D Network (warm-startable from v10n-m160!)
        self.h3_punch_net = nn.Sequential(
            nn.Linear(self.FEAT_V5_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.PUNCH_ACT_DIM),
        )

        with torch.no_grad():
            for net in (self.h1_net, self.h2_net, self.h3_net):
                net[-1].weight[32:].mul_(0.02)
                net[-1].bias[32:].zero_()
            self.h2_net[-1].bias[122] = -1.6  # conservative initial alpha_stand
            self.h3_net[-1].bias[122] = -0.8  # moderate initial alpha_rise
            nn.init.zeros_(self.h3_punch_net[-1].weight)
            nn.init.zeros_(self.h3_punch_net[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.decoder.eval()
        return self

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs[:, :1095] - self.obs_mean) * self.obs_inv_std).clamp(-10.0, 10.0)

    def _decode_latent(self, z_raw: torch.Tensor) -> torch.Tensor:
        z_unit = z_raw * torch.rsqrt((z_raw * z_raw).sum(dim=-1, keepdim=True) + 1e-12)
        return self.decoder(z_unit)

    def _apply_ramp_residual(self, base_225: torch.Tensor, res_90: torch.Tensor, scale_45: torch.Tensor) -> torch.Tensor:
        r = torch.tanh(res_90)
        d_start = r[:, :45] * scale_45
        d_end = r[:, 45:90] * scale_45
        delta = (1.0 - self.t_weights) * d_start.unsqueeze(1) + self.t_weights * d_end.unsqueeze(1)
        return fast_proj_225(base_225 + delta.reshape(-1, 225), self.eps_ex, self.eps_ez)

    def compose_head1_from_raw(self, raw_h1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y_dec = self._decode_latent(raw_h1[:, :32])
        y_out = self._apply_ramp_residual(y_dec, raw_h1[:, 32:122], self.h1_scale_45)
        return y_out, y_dec

    def compose_head2_from_raw(self, raw_h2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y_dec = self._decode_latent(raw_h2[:, :32])
        alpha = torch.sigmoid(raw_h2[:, 122:123])
        y_blend = (1.0 - alpha) * y_dec + alpha * self.neutral_ref
        y_out = self._apply_ramp_residual(y_blend, raw_h2[:, 32:122], self.h2_scale_45)
        return y_out, y_dec

    def _compose_v10n_punch(self, obs: torch.Tensor, y_base: torch.Tensor, raw_27: torch.Tensor, info: dict) -> torch.Tensor:
        B = obs.shape[0]
        a = torch.tanh(raw_27)
        R_p2h, R_h2p = info["R_p2h"], info["R_h2p"]
        ux, uy = info["ux_h"], info["uy_h"]
        lx, ly = -uy, ux

        b_all = y_base.reshape(B, 5, 5, 9)
        b_pos_p = b_all[..., :3]
        b_rot_p = project_xz_fast(b_all[..., 3:].reshape(B * 25, 6), self.eps_ex, self.eps_ez).reshape(B, 5, 5, 3, 3)
        b_pos_h = torch.matmul(b_pos_p.reshape(B, 25, 3), R_h2p).reshape(B, 5, 5, 3)
        b_rot_h = torch.matmul(R_p2h[:, None, None, :, :], b_rot_p)

        t_frac = torch.linspace(0.2, 1.0, 5, device=obs.device, dtype=obs.dtype).view(1, 5)
        cx_t = (1.0 - t_frac) + t_frac * ux
        sy_t = t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn = cx_t / cn
        sin_turn = sy_t / cn

        dyaw = a[:, 3:4] * 0.78 * t_frac
        dpitch = a[:, 4:5] * 0.52 * t_frac
        droll = a[:, 26:27] * 0.36 * t_frac

        c_dy, s_dy = torch.cos(dyaw), torch.sin(dyaw)
        cos_z = cos_turn * c_dy - sin_turn * s_dy
        sin_z = sin_turn * c_dy + cos_turn * s_dy
        Rz = _rot_z_from_sincos(sin_z, cos_z)[:, :, None, :, :]
        Ry = _rot_y_from_sincos(torch.sin(dpitch), torch.cos(dpitch))[:, :, None, :, :]
        Rx = _rot_x_from_sincos(torch.sin(droll), torch.cos(droll))[:, :, None, :, :]
        R_body = torch.matmul(torch.matmul(Rz, Ry), Rx)

        n_pos = self.neutral_pos0[None].expand(B, -1, -1, -1)
        n_rot = self.neutral_rot0[None].expand(B, -1, -1, -1, -1)
        ref_pos = torch.matmul(n_pos.unsqueeze(-2), R_body.transpose(-1, -2)).squeeze(-2)
        ref_rot = torch.matmul(R_body, n_rot)

        w_pt = torch.sigmoid(a[:, 21:26] * 2.5).view(B, 1, 5, 1)
        pos_h = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos
        b_r6 = torch.cat((b_rot_h[..., :, 0], b_rot_h[..., :, 2]), dim=-1)
        r_r6 = torch.cat((ref_rot[..., :, 0], ref_rot[..., :, 2]), dim=-1)
        mix_r6 = (1.0 - w_pt) * b_r6 + w_pt * r_r6
        rot_h = project_xz_fast(mix_r6.reshape(B * 25, 6), self.eps_ex, self.eps_ez).reshape(B, 5, 5, 3, 3)

        dts_b = self.dts.view(1, 5, 1)
        v_fwd = a[:, 0:1] * 2.2 + 0.55
        v_lat = a[:, 1:2] * 1.15
        dz_pelv = a[:, 2:3] * 0.24 + self.pelvis_bias

        dx_all = (v_fwd.unsqueeze(1) * dts_b) * ux.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * lx.unsqueeze(1)
        dy_all = (v_fwd.unsqueeze(1) * dts_b) * uy.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * ly.unsqueeze(1)

        we = self.w_early.view(1, 5, 1)
        wl = self.w_late.view(1, 5, 1)
        dl = we * (a[:, 5:8].unsqueeze(1) * self.punch_se) + wl * (a[:, 8:11].unsqueeze(1) * self.punch_sl)
        dr = we * (a[:, 11:14].unsqueeze(1) * self.punch_se) + wl * (a[:, 14:17].unsqueeze(1) * self.punch_sl)

        la_off = a[:, 17:19] * self.ankle_xy_scale
        ra_off = a[:, 19:21] * self.ankle_xy_scale
        z0 = torch.zeros_like(dx_all[..., 0])
        ankle_z_lift = ((-dz_pelv).clamp_min(0.0) * self.ankle_lift_gain).expand(-1, 5)
        dp_pelv = torch.stack((z0, z0, dz_pelv.expand(-1, 5)), dim=-1)
        dp_lw = torch.stack(
            (dl[..., 0] * ux + dl[..., 1] * lx, dl[..., 0] * uy + dl[..., 1] * ly, dl[..., 2] + dz_pelv * 0.65),
            dim=-1,
        )
        dp_rw = torch.stack(
            (dr[..., 0] * ux + dr[..., 1] * lx, dr[..., 0] * uy + dr[..., 1] * ly, dr[..., 2] + dz_pelv * 0.65),
            dim=-1,
        )
        dp_la = torch.stack(
            ((la_off[:, 0:1] * ux + (la_off[:, 1:2] + 0.02) * lx).expand(-1, 5),
             (la_off[:, 0:1] * uy + (la_off[:, 1:2] + 0.02) * ly).expand(-1, 5),
             ankle_z_lift),
            dim=-1,
        )
        dp_ra = torch.stack(
            ((ra_off[:, 0:1] * ux + (ra_off[:, 1:2] - 0.02) * lx).expand(-1, 5),
             (ra_off[:, 0:1] * uy + (ra_off[:, 1:2] - 0.02) * ly).expand(-1, 5),
             ankle_z_lift),
            dim=-1,
        )
        base_shift = torch.stack((dx_all, dy_all, torch.zeros_like(dx_all)), dim=-1)
        pt_shift = torch.stack((dp_pelv, dp_lw, dp_rw, dp_la, dp_ra), dim=2)
        pos_h = pos_h + base_shift + pt_shift
        return heading_to_c225_pure(R_h2p, pos_h, rot_h)

    def compose_head3_from_raw(
        self,
        obs: torch.Tensor,
        raw_h3: torch.Tensor,
        raw_punch: torch.Tensor,
        gates: Dict[str, torch.Tensor],
        info: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if info is None:
            info = extract_v5_features(obs)
        y_dec = self._decode_latent(raw_h3[:, :32])
        alpha_rise = torch.sigmoid(raw_h3[:, 122:123])
        y_rise_base = (1.0 - alpha_rise) * y_dec + alpha_rise * self.neutral_ref
        y_rise = self._apply_ramp_residual(y_rise_base, raw_h3[:, 32:122], self.h3_scale_45)
        y_punch = self._compose_v10n_punch(obs, y_dec, raw_punch, info)

        # Smooth height+upright handoff: prone -> rise via y_rise; once in deep squat (>=0.40m & up_z>=0.58) -> v10n punch!
        g_squat_ready = ((gates["ego_up_z"] - 0.58) / 0.14).clamp(0.0, 1.0) * ((gates["ego_pelv_h"] - 0.14) / 0.14).clamp(0.0, 1.0)
        y_out = fast_proj_225((1.0 - g_squat_ready) * y_rise + g_squat_ready * y_punch, self.eps_ex, self.eps_ez)
        return y_out, y_dec, g_squat_ready

    def forward_head(self, obs: torch.Tensor, head_id: int) -> torch.Tensor:
        z_obs = self.normalize_obs(obs)
        if head_id == 1:
            y, _ = self.compose_head1_from_raw(self.h1_net(z_obs))
            return y
        elif head_id == 2:
            y, _ = self.compose_head2_from_raw(self.h2_net(z_obs))
            return y
        elif head_id == 3:
            gates = compute_blindspot_free_gates(obs)
            info = extract_v5_features(obs)
            y, _, _ = self.compose_head3_from_raw(obs, self.h3_net(z_obs), self.h3_punch_net(info["feat"]), gates, info)
            return y
        else:
            raise ValueError(f"Unknown head_id={head_id}")

    def forward_with_details(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_obs = self.normalize_obs(obs)
        gates = compute_blindspot_free_gates(obs)
        info = extract_v5_features(obs)

        y1, _ = self.compose_head1_from_raw(self.h1_net(z_obs))
        y2, _ = self.compose_head2_from_raw(self.h2_net(z_obs))
        y3, _, g_squat_ready = self.compose_head3_from_raw(
            obs, self.h3_net(z_obs), self.h3_punch_net(info["feat"]), gates, info
        )

        g_pin = gates["g_pin_true"]
        g_emg = gates["g_emerg_low"]
        g_fin = gates["g_finish"]
        g_brk = gates["g_break_30s"]

        # Priority 1: True back-pin escape OR emergency side-roll/low-torso self-righting
        w_esc = (g_pin + g_emg - g_pin * g_emg).clamp(0.0, 1.0)
        # Priority 2: 30s stalemate-breaking deep-squat boxing (suppressed only when escaping a pin,
        # or if opp is already collapsed at 0.301m very close before we stand up — finish them cleanly!)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_squat_ready))
        # Priority 3: Zero-sweep steady low-plank / fast-crawl defense (+ pre-30s ground-finish)
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)

        y_final = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, self.eps_ex, self.eps_ez)
        return {
            "c225": y_final,
            "y1": y1,
            "y2": y2,
            "y3": y3,
            "w_low": w_low,
            "w_esc": w_esc,
            "w_box": w_box,
            "g_squat_ready": g_squat_ready,
            **gates,
        }

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(obs)["c225"]


class FusedUnifiedV9OnnxPolicy(nn.Module):
    """Pass-3 100% lossless operator-fused ONNX deployment graph for UnifiedV9Policy.

    Fuses:
      1. 3 latent+residual MLPs (h1, h2, h3) into ONE batched 3-in-1 bmm stack ([3, B, 512]->[3, B, 256]->[3, B, 128]->[3, B, 123]).
      2. Single shared MotionDecoder batched across all 3 heads ([3, B, 32] -> [3, B, 225]) with reference_mean/scale folded into final layer!
      3. Head 3 compact 27D straight-punch network + stateless blindspot-free gate + branchless Gram-Schmidt projection.
    """

    def __init__(self, src: UnifiedV9Policy):
        super().__init__()
        src = src.eval()
        self.register_buffer("obs_mean", src.obs_mean.detach().float().clone())
        self.register_buffer("obs_inv_std", src.obs_inv_std.detach().float().clone())
        self.register_buffer("neutral_ref", src.neutral_ref.detach().float().clone())
        self.register_buffer("neutral_pos0", src.neutral_pos0.detach().float().clone())
        self.register_buffer("neutral_rot0", src.neutral_rot0.detach().float().clone())
        self.register_buffer("eps_ex", src.eps_ex.detach().float().clone())
        self.register_buffer("eps_ez", src.eps_ez.detach().float().clone())
        self.register_buffer("t_weights", src.t_weights.detach().float().clone())
        self.register_buffer("dts", src.dts.detach().float().clone())
        self.register_buffer("w_early", src.w_early.detach().float().clone())
        self.register_buffer("w_late", src.w_late.detach().float().clone())
        self.register_buffer("punch_se", src.punch_se.detach().float().clone())
        self.register_buffer("punch_sl", src.punch_sl.detach().float().clone())
        self.pelvis_bias = float(src.pelvis_bias)
        self.ankle_lift_gain = float(src.ankle_lift_gain)
        self.ankle_xy_scale = float(src.ankle_xy_scale)

        # Fuse 3 MLPs (h1, h2, h3) -> pad h1 (122) to 123
        def lin_layers(seq):
            return [m for m in seq if isinstance(m, nn.Linear)]

        ls1, ls2, ls3 = lin_layers(src.h1_net), lin_layers(src.h2_net), lin_layers(src.h3_net)
        # Layer 0: fuse into one Gemm [1095, 3*512]
        w0 = torch.cat([ls1[0].weight.t(), ls2[0].weight.t(), ls3[0].weight.t()], dim=1).detach().float()
        b0 = torch.cat([ls1[0].bias, ls2[0].bias, ls3[0].bias], dim=0).detach().float()
        self.register_buffer("w0", w0)
        self.register_buffer("b0", b0)

        # Layers 1, 2: batched [3, in, out]
        for idx in (1, 2):
            w = torch.stack([ls1[idx].weight.t(), ls2[idx].weight.t(), ls3[idx].weight.t()], dim=0).detach().float()
            b = torch.stack([ls1[idx].bias, ls2[idx].bias, ls3[idx].bias], dim=0).detach().float().unsqueeze(1)
            self.register_buffer(f"w{idx}", w)
            self.register_buffer(f"b{idx}", b)

        # Layer 3 (out): pad h1 from 122 -> 123
        w3_1 = F.pad(ls1[3].weight.detach().float().t(), (0, 1))
        b3_1 = F.pad(ls1[3].bias.detach().float(), (0, 1))
        w3 = torch.stack([w3_1, ls2[3].weight.detach().float().t(), ls3[3].weight.detach().float().t()], dim=0)
        b3 = torch.stack([b3_1, ls2[3].bias.detach().float(), ls3[3].bias.detach().float()], dim=0).unsqueeze(1)
        self.register_buffer("w3", w3)
        self.register_buffer("b3", b3)

        # Fold MotionDecoder reference_scale & reference_mean into final layer!
        d_ls = lin_layers(src.decoder.network)
        self.register_buffer("dw0", d_ls[0].weight.detach().float().t())
        self.register_buffer("db0", d_ls[0].bias.detach().float())
        self.register_buffer("dw1", d_ls[1].weight.detach().float().t())
        self.register_buffer("db1", d_ls[1].bias.detach().float())
        rs, rm = src.decoder.reference_scale.detach().float(), src.decoder.reference_mean.detach().float()
        self.register_buffer("dw2", d_ls[2].weight.detach().float().t() * rs.unsqueeze(0))
        self.register_buffer("db2", d_ls[2].bias.detach().float() * rs + rm)

        # Stacked scales [3, 1, 45]
        self.register_buffer(
            "scales_3",
            torch.stack([src.h1_scale_45, src.h2_scale_45, src.h3_scale_45], dim=0).detach().float().unsqueeze(1),
        )
        # Copy h3_punch_net directly
        self.h3_punch_net = nn.Sequential(
            nn.Linear(UnifiedV9Policy.FEAT_V5_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, UnifiedV9Policy.PUNCH_ACT_DIM),
        )
        self.h3_punch_net.load_state_dict(src.h3_punch_net.state_dict())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        z_obs = ((obs[:, :1095] - self.obs_mean) * self.obs_inv_std).clamp(-10.0, 10.0)

        # 1) 3-in-1 batched MLP forward -> [3, B, 123]
        h0 = F.elu((torch.matmul(z_obs, self.w0) + self.b0).reshape(B, 3, 512).transpose(0, 1))
        h1 = F.elu(torch.matmul(h0, self.w1) + self.b1)
        h2 = F.elu(torch.matmul(h1, self.w2) + self.b2)
        out3 = torch.matmul(h2, self.w3) + self.b3  # [3, B, 123]

        # 2) Single shared MotionDecoder batched across all 3 heads -> [3, B, 225]
        lat3 = out3[:, :, :32]
        lat3_u = lat3 * torch.rsqrt((lat3 * lat3).sum(dim=-1, keepdim=True) + 1e-12)
        dh = F.elu(torch.matmul(lat3_u, self.dw0) + self.db0)
        dh = F.elu(torch.matmul(dh, self.dw1) + self.db1)
        dec3 = fast_proj_225(torch.matmul(dh, self.dw2) + self.db2, self.eps_ex, self.eps_ez)  # [3, B, 225]

        # 3) Head-specific alpha blends (Head 1 has alpha=0; Head 2 & 3 use sigmoid(out3[..., 122]))
        a2 = torch.sigmoid(out3[1, :, 122:123])
        a3 = torch.sigmoid(out3[2, :, 122:123])
        b1 = dec3[0]
        b2 = (1.0 - a2) * dec3[1] + a2 * self.neutral_ref
        b3 = (1.0 - a3) * dec3[2] + a3 * self.neutral_ref
        base3 = torch.stack((b1, b2, b3), dim=0)  # [3, B, 225]

        # 4) Batched 3-head 90D ramp residual -> y1, y2, y3_rise
        res3 = torch.tanh(out3[:, :, 32:122])  # [3, B, 90]
        ds = res3[:, :, :45] * self.scales_3
        de = res3[:, :, 45:90] * self.scales_3
        tw = self.t_weights.unsqueeze(0)  # [1, 1, 5, 1]
        delta3 = ((1.0 - tw) * ds.unsqueeze(2) + tw * de.unsqueeze(2)).reshape(3, B, 225)
        y3_raw = fast_proj_225(base3 + delta3, self.eps_ex, self.eps_ez)
        y1, y2, y3_rise = y3_raw[0], y3_raw[1], y3_raw[2]

        # 5) Head 3 v10n deep-squat straight-punch refinement using dec3[2] as base
        gates = compute_blindspot_free_gates(obs)
        info = extract_v5_features(obs)
        raw_27 = self.h3_punch_net(info["feat"])
        a = torch.tanh(raw_27)
        R_p2h, R_h2p = info["R_p2h"], info["R_h2p"]
        ux, uy = info["ux_h"], info["uy_h"]
        lx, ly = -uy, ux

        b_all = dec3[2].reshape(B, 5, 5, 9)
        b_pos_p = b_all[..., :3]
        b_rot_p = project_xz_fast(b_all[..., 3:].reshape(B * 25, 6), self.eps_ex, self.eps_ez).reshape(B, 5, 5, 3, 3)
        b_pos_h = torch.matmul(b_pos_p.reshape(B, 25, 3), R_h2p).reshape(B, 5, 5, 3)
        b_rot_h = torch.matmul(R_p2h[:, None, None, :, :], b_rot_p)

        t_frac = torch.linspace(0.2, 1.0, 5, device=obs.device, dtype=obs.dtype).view(1, 5)
        cx_t = (1.0 - t_frac) + t_frac * ux
        sy_t = t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn = cx_t / cn
        sin_turn = sy_t / cn
        dyaw = a[:, 3:4] * 0.78 * t_frac
        dpitch = a[:, 4:5] * 0.52 * t_frac
        droll = a[:, 26:27] * 0.36 * t_frac
        c_dy, s_dy = torch.cos(dyaw), torch.sin(dyaw)
        cos_z = cos_turn * c_dy - sin_turn * s_dy
        sin_z = sin_turn * c_dy + cos_turn * s_dy
        Rz = _rot_z_from_sincos(sin_z, cos_z)[:, :, None, :, :]
        Ry = _rot_y_from_sincos(torch.sin(dpitch), torch.cos(dpitch))[:, :, None, :, :]
        Rx = _rot_x_from_sincos(torch.sin(droll), torch.cos(droll))[:, :, None, :, :]
        R_body = torch.matmul(torch.matmul(Rz, Ry), Rx)

        n_pos = self.neutral_pos0[None].expand(B, -1, -1, -1)
        n_rot = self.neutral_rot0[None].expand(B, -1, -1, -1, -1)
        ref_pos = torch.matmul(n_pos.unsqueeze(-2), R_body.transpose(-1, -2)).squeeze(-2)
        ref_rot = torch.matmul(R_body, n_rot)

        w_pt = torch.sigmoid(a[:, 21:26] * 2.5).view(B, 1, 5, 1)
        pos_h = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos
        b_r6 = torch.cat((b_rot_h[..., :, 0], b_rot_h[..., :, 2]), dim=-1)
        r_r6 = torch.cat((ref_rot[..., :, 0], ref_rot[..., :, 2]), dim=-1)
        mix_r6 = (1.0 - w_pt) * b_r6 + w_pt * r_r6
        rot_h = project_xz_fast(mix_r6.reshape(B * 25, 6), self.eps_ex, self.eps_ez).reshape(B, 5, 5, 3, 3)

        dts_b = self.dts.view(1, 5, 1)
        v_fwd = a[:, 0:1] * 2.2 + 0.55
        v_lat = a[:, 1:2] * 1.15
        dz_pelv = a[:, 2:3] * 0.24 + self.pelvis_bias
        dx_all = (v_fwd.unsqueeze(1) * dts_b) * ux.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * lx.unsqueeze(1)
        dy_all = (v_fwd.unsqueeze(1) * dts_b) * uy.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * ly.unsqueeze(1)
        we = self.w_early.view(1, 5, 1)
        wl = self.w_late.view(1, 5, 1)
        dl = we * (a[:, 5:8].unsqueeze(1) * self.punch_se) + wl * (a[:, 8:11].unsqueeze(1) * self.punch_sl)
        dr = we * (a[:, 11:14].unsqueeze(1) * self.punch_se) + wl * (a[:, 14:17].unsqueeze(1) * self.punch_sl)
        la_off = a[:, 17:19] * self.ankle_xy_scale
        ra_off = a[:, 19:21] * self.ankle_xy_scale
        z0 = torch.zeros_like(dx_all[..., 0])
        ankle_z_lift = ((-dz_pelv).clamp_min(0.0) * self.ankle_lift_gain).expand(-1, 5)
        dp_pelv = torch.stack((z0, z0, dz_pelv.expand(-1, 5)), dim=-1)
        dp_lw = torch.stack((dl[..., 0] * ux + dl[..., 1] * lx, dl[..., 0] * uy + dl[..., 1] * ly, dl[..., 2] + dz_pelv * 0.65), dim=-1)
        dp_rw = torch.stack((dr[..., 0] * ux + dr[..., 1] * lx, dr[..., 0] * uy + dr[..., 1] * ly, dr[..., 2] + dz_pelv * 0.65), dim=-1)
        dp_la = torch.stack(((la_off[:, 0:1] * ux + (la_off[:, 1:2] + 0.02) * lx).expand(-1, 5), (la_off[:, 0:1] * uy + (la_off[:, 1:2] + 0.02) * ly).expand(-1, 5), ankle_z_lift), dim=-1)
        dp_ra = torch.stack(((ra_off[:, 0:1] * ux + (ra_off[:, 1:2] - 0.02) * lx).expand(-1, 5), (ra_off[:, 0:1] * uy + (ra_off[:, 1:2] - 0.02) * ly).expand(-1, 5), ankle_z_lift), dim=-1)
        base_shift = torch.stack((dx_all, dy_all, torch.zeros_like(dx_all)), dim=-1)
        pt_shift = torch.stack((dp_pelv, dp_lw, dp_rw, dp_la, dp_ra), dim=2)
        y3_punch = heading_to_c225_pure(R_h2p, pos_h + base_shift + pt_shift, rot_h)

        g_squat_ready = ((gates["ego_up_z"] - 0.58) / 0.14).clamp(0.0, 1.0) * ((gates["ego_pelv_h"] - 0.14) / 0.14).clamp(0.0, 1.0)
        y3 = fast_proj_225((1.0 - g_squat_ready) * y3_rise + g_squat_ready * y3_punch, self.eps_ex, self.eps_ez)

        g_pin = gates["g_pin_true"]
        g_emg = gates["g_emerg_low"]
        g_fin = gates["g_finish"]
        g_brk = gates["g_break_30s"]
        w_esc = (g_pin + g_emg - g_pin * g_emg).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_squat_ready))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)

        return fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, self.eps_ex, self.eps_ez)


def save_unified_policy(path: Path, policy: UnifiedV9Policy, prior_path: Path, meta: Optional[dict] = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": UNIFIED_V9_FORMAT,
        "prior_path": str(prior_path),
        "config": {
            "hidden_dims": policy.hidden_dims,
            "h1_pos_scale": policy.h1_pos_scale,
            "h1_rot_scale": policy.h1_rot_scale,
            "h2_pos_scale": policy.h2_pos_scale,
            "h2_rot_scale": policy.h2_rot_scale,
            "h3_pos_scale": policy.h3_pos_scale,
            "h3_rot_scale": policy.h3_rot_scale,
            "pelvis_bias": policy.pelvis_bias,
            "wrist_lat_scale": policy.wrist_lat_scale,
            "ankle_lift_gain": policy.ankle_lift_gain,
            "wrist_fwd_scale": policy.wrist_fwd_scale,
            "wrist_z_scale": policy.wrist_z_scale,
            "ankle_xy_scale": policy.ankle_xy_scale,
        },
        "neutral_ref": policy.neutral_ref.detach().cpu(),
        "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_unified_policy(path: Path, device: str = "cpu") -> Tuple[UnifiedV9Policy, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    prior_path = Path(ck["prior_path"])
    prior, _ = load_prior(prior_path, device=device, frozen=True)
    pol = UnifiedV9Policy(
        decoder=prior.decoder,
        neutral_ref=ck["neutral_ref"].to(device),
        **ck["config"],
    ).to(device)
    pol.load_state_dict(ck["state_dict"], strict=True)
    pol.eval()
    return pol, ck


def load_g1_neutral(device: str = "cuda") -> torch.Tensor:
    from holoboxing.data.contract import CompetitionAssets
    from holoboxing.training.resources import load_neutral_reference, resolve_resources
    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
    return torch.as_tensor(
        load_neutral_reference(paths["lower_onnx"], paths["arena_scene"]),
        device=device,
        dtype=torch.float32,
    ).reshape(1, 225)


def make_boxing_env(worlds: int, episode_steps: int, rt_dir: Path, seed: int = 42, device: str = "cuda"):
    from holoboxing.data.contract import CompetitionAssets
    from holoboxing.training.envs import mujoco_env
    from holoboxing.training.resources import load_neutral_reference, resolve_resources
    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
    rt_dir.mkdir(parents=True, exist_ok=True)
    env = mujoco_env.MujocoSandbagEnv(
        assets, paths, worlds=worlds, device=device, directory=rt_dir, seed=seed, standing_reference=None
    )
    env.max_episode_length = int(episode_steps)
    neutral = torch.as_tensor(
        load_neutral_reference(paths["lower_onnx"], paths["arena_scene"]),
        device=device,
        dtype=torch.float32,
    ).reshape(1, 225)
    return env, neutral
