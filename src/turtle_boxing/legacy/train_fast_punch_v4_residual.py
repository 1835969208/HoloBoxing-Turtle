"""Stage 4 (Wave 4 - Residual PPO on top of Stage 1->2->3->4 fast-punch-v1 Spherical Policy):
Unlocks explosive 5-20+ official 5 N*s alternating pelvis/torso HITs + wide low horse stance + fast closing
while keeping a 100% pure stateless single-file ONNX [1, 1097] -> [1, 225] (zero Atan/einsum, strict CUDA-EP PASS).

Architecture:
  - Base backbone: our from-scratch fast-punch-v1 Stage 1->2->3->4 SphericalActor + Motion Prior Decoder
    (provides wide horse-stance low posture & boxing foundation).
  - Learnable Residual MLP (zero-initialized output layer): reads exact 10-frame (0.20s = exact 200ms cooldown)
    heading-frame combat features purely from obs[0:1097] and outputs bounded heading-frame 5-point refinements:
      * Pelvis sprint lead & low horse-stance crouch depth
      * Pelvis yaw-twist & torso forward pitch (full-body rotational power behind alternating punches!)
      * Left & right wrist 2-stage (early + peak) short-stroke overshooting punch trajectory aimed at opponent pelvis/torso
      * Left & right ankle wide horse-stance bracing offsets
  - Trained end-to-end with batched GPU PPO across all 5 opponent archetypes (Standing, V2_96, T32, Crawler_4A, Sweep_v3)
    using untouched 200 Hz MuJoCo physics & production OfficialContactScorer (5 N*s / 20 ms / 200 ms cooldown + 3s KO).
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(BASE / "scripts/leg_attacks_v3"),
]

import fast_punch_contacts
from holoboxing.data.common import sha256, write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import project_xz, rot_xz
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS
from holoboxing.training.tasks.combat.mdp.geometry import matrix

V2_96_CKPT = BASE / "outputs/rl-six-v2-96-v1/frozen-opponent/model_96.pt"
T32_CKPT = BASE / "HoloMotion/results/anchored32-counter-v1/score-repair-v2/terminal-train/model_32.pt"
SWEEP_V3_CKPT = BASE / "outputs/sweep-v1/rl-v3-exact-vs-v2-96/model_512.pt"
CRAWLER_4A_CKPT = BASE / "outputs/crawl-prior-v3/stage4a/rl4a-comb-diverse4/model_512.pt"


def _norm3(v: torch.Tensor) -> torch.Tensor:
    return v / torch.sqrt((v * v).sum(dim=-1, keepdim=True).clamp_min(1e-8))


def _cross3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        dim=-1,
    )


def extract_combat_heading_features(obs: torch.Tensor):
    """Pure CUDA-EP-native (zero Atan/einsum) extraction of 3D pelvis-to-heading basis & 10-frame history features.

    obs layout (confirmed in HoloMotion representation.py):
      [0:1080] = 10 frames x 108 (oldest -> newest). In frame t (base = 108*t):
        +0..3   : pelvis angular velocity (3)
        +3..48  : 5 points x 9 (pelvis, lw, rw, la, ra; each 3 pos + 6 rot_xz in current pelvis 3D frame)
                  Wait: current frame is t=9 (offset 972):
                  pelvis pos 975:978, pelvis rot_x 978:981, pelvis rot_z 981:984 (world-up / pelvis orientation!)
                  lw pos 984:987, rw pos 993:996, la pos 1002:1005, ra pos 1011:1014
        +48..63 : 5 points x 3 linear velocity (pelvis, lw, rw, la, ra) -> t=9: 1020:1035
        +63..108: previous target pose (45)
      [1080:1095] = opponent 5 points x 3 (pelvis, lw, rw, la, ra) in ego current pelvis 3D frame!
    """
    B = obs.shape[0]
    hist = obs[:, :1080].reshape(B, 10, 108)

    # Current pelvis 3D orientation in heading frame (rot_x, rot_z columns in frame 9)
    rx = obs[:, 978:981]  # [B, 3]
    rz = obs[:, 981:984]  # [B, 3]
    ry = _cross3(rz, rx)  # [B, 3]
    # R_p2h rows are (rx_h, ry_h, rz_h): maps vector in ego pelvis 3D frame -> ego heading frame!
    # Wait: in HoloMotion obs, (rx, ry, rz) are the world-heading columns of pelvis orientation:
    # A vector v_pelvis in pelvis frame maps to heading frame via R_p2h @ v_pelvis where R_p2h = stack(rx, ry, rz, dim=-1)
    # Verify: z_world in pelvis frame = [rx_z, ry_z, rz_z] = row 2 of R_p2h!
    R_p2h = torch.stack((rx, ry, rz), dim=-1)  # [B, 3, 3]: v_heading = (R_p2h @ v_pelvis.unsqueeze(-1)).squeeze(-1)
    R_h2p = R_p2h.transpose(-1, -2)            # [B, 3, 3]: v_pelvis  = (R_h2p @ v_heading.unsqueeze(-1)).squeeze(-1)

    # Transform opponent 5 points from pelvis frame -> heading frame
    opp_p = obs[:, 1080:1095].reshape(B, 5, 3)
    opp_h = torch.matmul(opp_p, R_h2p)  # [B, 5, 3] = (R_p2h @ opp_p^T)^T

    op_pelv_h = opp_h[:, 0]  # [B, 3]
    dxy = torch.sqrt((op_pelv_h[:, 0:1] ** 2 + op_pelv_h[:, 1:2] ** 2).clamp_min(1e-6))
    ux_h = op_pelv_h[:, 0:1] / dxy  # [B, 1]
    uy_h = op_pelv_h[:, 1:2] / dxy  # [B, 1]

    # Ego current pelvis height & uprightness from ankle midpoint in heading frame
    la_p = obs[:, 1002:1005]
    ra_p = obs[:, 1011:1014]
    la_h = torch.matmul(la_p.unsqueeze(1), R_h2p).squeeze(1)
    ra_h = torch.matmul(ra_p.unsqueeze(1), R_h2p).squeeze(1)
    ego_h = (-0.5 * (la_h[:, 2:3] + ra_h[:, 2:3]) + 0.04).clamp(0.0, 1.2)
    opp_z_est = (ego_h + op_pelv_h[:, 2:3]).clamp(0.0, 1.2)
    ego_up_z = rz[:, 2:3].clamp(-1.0, 1.0)

    # 10-frame wrist history (crucial 0.20s memory for stateless left-right alternating fast punches!)
    lw_hist = hist[:, :, 12:15]  # [B, 10, 3] in pelvis frame
    rw_hist = hist[:, :, 21:24]  # [B, 10, 3]
    # Subsample 5 evenly-spaced frames (t=1,3,5,7,9 -> 0.04s spacing across 0.16s window) = 30 dims
    lw_5 = lw_hist[:, 1::2, :].reshape(B, 15)
    rw_5 = rw_hist[:, 1::2, :].reshape(B, 15)
    # Current 5-point velocities (15 dims) + pelvis ang vel (3 dims) + ankles (6 dims)
    vel5_p = obs[:, 1020:1035].reshape(B, 5, 3)
    vel5_h = torch.matmul(vel5_p, R_h2p).reshape(B, 15) * 0.25
    ang_v = obs[:, 972:975] * 0.25

    # Compact, O(1)-scaled 87-dim feature vector for residual MLP
    feat_vec = torch.cat(
        (
            opp_h.reshape(B, 15) * 0.5,         # 15: opponent 5 pts in ego heading frame
            dxy * 0.5,                           # 1
            ux_h, uy_h,                          # 2: unit horizontal direction to opponent
            ego_h, opp_z_est, ego_up_z,          # 3
            rx, rz,                              # 6: pelvis 3D tilt/roll/pitch
            la_h, ra_h,                          # 6: own feet in heading frame
            lw_5, rw_5,                          # 30: 0.20s alternating wrist history
            vel5_h,                              # 15: 5-point velocities in heading frame
            ang_v,                               # 3: pelvis angvel
            (opp_h[:, 0] - torch.matmul(obs[:, 984:987].unsqueeze(1), R_h2p).squeeze(1)),  # 3: L wrist -> opp pelvis
            (opp_h[:, 0] - torch.matmul(obs[:, 993:996].unsqueeze(1), R_h2p).squeeze(1)),  # 3: R wrist -> opp pelvis
        ),
        dim=-1,
    )  # [B, 87]

    return {
        "feat": feat_vec,
        "R_p2h": R_p2h,
        "R_h2p": R_h2p,
        "dxy": dxy,
        "ux_h": ux_h,
        "uy_h": uy_h,
        "ego_h": ego_h,
        "opp_z_est": opp_z_est,
        "ego_up_z": ego_up_z,
        "op_pelv_h": op_pelv_h,
    }


def _rot_z_from_sincos(sin_a: torch.Tensor, cos_a: torch.Tensor) -> torch.Tensor:
    """Pure CUDA-EP-native Z rotation matrix from sin/cos. Input shape [*], output [*, 3, 3]."""
    z = torch.zeros_like(sin_a)
    o = torch.ones_like(sin_a)
    row0 = torch.stack((cos_a, -sin_a, z), dim=-1)
    row1 = torch.stack((sin_a, cos_a, z), dim=-1)
    row2 = torch.stack((z, z, o), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _rot_y_from_sincos(sin_a: torch.Tensor, cos_a: torch.Tensor) -> torch.Tensor:
    """Pure CUDA-EP-native Y (pitch) rotation matrix from sin/cos. Input shape [*], output [*, 3, 3]."""
    z = torch.zeros_like(sin_a)
    o = torch.ones_like(sin_a)
    row0 = torch.stack((cos_a, z, sin_a), dim=-1)
    row1 = torch.stack((z, o, z), dim=-1)
    row2 = torch.stack((-sin_a, z, cos_a), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def heading_to_c225_pure(R_h2p: torch.Tensor, pos_h: torch.Tensor, rot_h: torch.Tensor) -> torch.Tensor:
    """Convert heading-frame [B, 5, 5, 3] pos and [B, 5, 5, 3, 3] rot to legal pelvis-frame C225 using pure matmul."""
    B = pos_h.shape[0]
    # pos_p = R_h2p @ pos_h  =>  pos_h @ R_h2p^T
    R_p2h = R_h2p.transpose(-1, -2)
    pos_p = torch.matmul(pos_h.reshape(B, 25, 3), R_p2h).reshape(B, 5, 5, 3)
    # rot_p = R_h2p @ rot_h, then re-project onto SO(3) X/Z so X and Z are strictly orthonormal unit vectors even under TF32/noise!
    rot_p = torch.matmul(R_h2p[:, None, None, :, :], rot_h)  # [B, 5, 5, 3, 3]
    r6_raw = torch.cat((rot_p[..., :, 0], rot_p[..., :, 2]), dim=-1)  # [B, 5, 5, 6]
    rot_clean = project_xz(r6_raw.reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)
    r6 = torch.cat((rot_clean[..., :, 0], rot_clean[..., :, 2]), dim=-1)
    return torch.cat((pos_p, r6), dim=-1).reshape(B, 225)


class FastPunchResidualActorCritic(nn.Module):
    """Competition-legal stateless residual policy built directly on our Stage 1->2->3->4 fast-punch-v1 backbone.

    Action space (dim = 26):
      0..2   : pelvis heading-frame target velocity (vx_opp, vy_lat, dz_crouch)
      3..4   : pelvis yaw-twist (dyaw) & forward torso pitch (dpitch) -> drives hip/torso torque into punches!
      5..10  : left wrist 2-stage heading-frame offset (t=40ms: 3, t=100ms: 3)
      11..16 : right wrist 2-stage heading-frame offset (t=40ms: 3, t=100ms: 3)
      17..20 : left/right ankle heading-frame xy bracing offset (4)
      21..25 : 5-point base-vs-refined blend logits (pelvis, lw, rw, la, ra)
    """

    ACT_DIM = 26

    def __init__(self, base_policy: nn.Module, neutral_c225: torch.Tensor, init_std: float = 0.35):
        super().__init__()
        self.base_policy = base_policy.eval()
        for p in self.base_policy.parameters():
            p.requires_grad_(False)

        n_flat = neutral_c225.reshape(5, 5, 9).clone()
        self.register_buffer("neutral_pos0", n_flat[..., :3])                  # [5, 5, 3]
        self.register_buffer("neutral_rot0", project_xz(n_flat[..., 3:]))      # [5, 5, 3, 3]
        self.register_buffer("dts", torch.tensor([0.02, 0.04, 0.06, 0.08, 0.10], dtype=torch.float32))
        self.register_buffer("w_early", torch.tensor([0.5, 1.0, 0.7, 0.3, 0.0], dtype=torch.float32))
        self.register_buffer("w_late", torch.tensor([0.2, 0.4, 0.7, 0.9, 1.0], dtype=torch.float32))

        self.actor_net = nn.Sequential(
            nn.Linear(87, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.ACT_DIM),
        )
        # Zero-init last layer so training starts smoothly near our fast-punch-v1 backbone + crisp sprint-in
        nn.init.zeros_(self.actor_net[-1].weight)
        nn.init.zeros_(self.actor_net[-1].bias)

        self.critic_net = nn.Sequential(
            nn.Linear(87, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((self.ACT_DIM,), math.log(init_std), dtype=torch.float32))

    def _compose_c225(self, obs: torch.Tensor, raw_act: torch.Tensor, info: dict) -> torch.Tensor:
        B = obs.shape[0]
        a = torch.tanh(raw_act)  # bounded [-1, 1]
        R_p2h, R_h2p = info["R_p2h"], info["R_h2p"]
        ux, uy = info["ux_h"], info["uy_h"]  # [B, 1]
        lx, ly = -uy, ux                     # left perpendicular in heading frame [B, 1]

        # Base Stage 1->2->3->4 fast-punch-v1 output converted to heading frame
        with torch.no_grad():
            y_base = self.base_policy(obs)   # [B, 225]
        b_all = y_base.reshape(B, 5, 5, 9)
        b_pos_p = b_all[..., :3]
        b_rot_p = project_xz(b_all[..., 3:].reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)
        b_pos_h = torch.matmul(b_pos_p.reshape(B, 25, 3), R_h2p).reshape(B, 5, 5, 3)
        b_rot_h = torch.matmul(R_p2h[:, None, None, :, :], b_rot_p)

        # Also build clean opponent-aligned neutral reference in heading frame (for smooth sprint/turning!)
        # Unit direction (ux, uy) IS (cos_yaw, sin_yaw) toward opponent! Zero atan2 needed!!
        # Blend yaw step smoothly across the 5 future frames (20..100ms)
        t_frac = (self.dts / 0.10).view(1, 5)  # [1, 5]
        # Heading-aligned neutral frame rotated toward (ux, uy) by incremental turn + learnable dyaw twist!
        # Pure trig-free incremental rotation: slerp-like linear blend of (1,0) -> (ux, uy) renormalized!
        cx_t = 1.0 + t_frac * (ux - 1.0)
        sy_t = t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn = cx_t / cn
        sin_turn = sy_t / cn

        # Add learnable pelvis yaw-twist (up to +-0.60 rad) & forward torso pitch (up to +-0.55 rad)
        dyaw = a[:, 3:4] * 0.60 * t_frac       # [B, 5]
        dpitch = a[:, 4:5] * 0.55 * t_frac     # [B, 5]
        # Combine turn + dyaw using exact angle-addition identities: cos(A+B)=cA cB - sA sB
        c_dy, s_dy = torch.cos(dyaw), torch.sin(dyaw)
        cos_z = cos_turn * c_dy - sin_turn * s_dy
        sin_z = sin_turn * c_dy + cos_turn * s_dy
        Rz = _rot_z_from_sincos(sin_z, cos_z)[:, :, None, :, :]            # [B, 5, 1, 3, 3]
        Ry = _rot_y_from_sincos(torch.sin(dpitch), torch.cos(dpitch))[:, :, None, :, :]
        R_body = torch.matmul(Rz, Ry)                                      # [B, 5, 1, 3, 3]

        n_pos = self.neutral_pos0[None].expand(B, -1, -1, -1)              # [B, 5, 5, 3]
        n_rot = self.neutral_rot0[None].expand(B, -1, -1, -1, -1)
        # Rotate neutral pose by R_body: pos_h = (R_body @ n_pos^T)^T = n_pos @ R_body^T
        ref_pos = torch.matmul(n_pos.unsqueeze(-2), R_body.transpose(-1, -2)).squeeze(-2)  # [B, 5, 5, 3]
        ref_rot = torch.matmul(R_body, n_rot)                                              # [B, 5, 5, 3, 3]

        # Learnable per-point blend between our fast-punch-v1 base policy & opponent-aligned heading frame
        # Default bias 0 -> sigmoid(0)=0.5 blend of fast-punch-v1 backbone & opponent-aligned frame
        w_pt = torch.sigmoid(a[:, 21:26] * 2.5).view(B, 1, 5, 1)  # [B, 1, 5, 1]
        pos_h = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos
        # Rotation: blend via exact 6D projection!
        b_r6 = torch.cat((b_rot_h[..., :, 0], b_rot_h[..., :, 2]), dim=-1)
        r_r6 = torch.cat((ref_rot[..., :, 0], ref_rot[..., :, 2]), dim=-1)
        mix_r6 = (1.0 - w_pt) * b_r6 + w_pt * r_r6
        rot_h = project_xz(mix_r6.reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)

        # Apply bounded heading-frame whole-body translation lead (forward toward opp, lateral, crouch dz)
        dts_b = self.dts.view(1, 5, 1)  # [1, 5, 1]
        # Allow strong forward sprint up to +2.8 m/s and backstep -1.2 m/s!
        v_fwd = a[:, 0:1] * 2.2 + 0.6   # biased slightly forward (+0.6 m/s) at init so it closes immediately!
        v_lat = a[:, 1:2] * 1.0
        dz_pelv = a[:, 2:3] * 0.24 - 0.08  # biased slightly crouched (-0.08 m) into low horse stance!

        dx_all = (v_fwd.unsqueeze(1) * dts_b) * ux.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * lx.unsqueeze(1)  # [B, 5, 1]
        dy_all = (v_fwd.unsqueeze(1) * dts_b) * uy.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * ly.unsqueeze(1)  # [B, 5, 1]

        # Left & right wrist 2-stage short-stroke overshooting punch offsets in opponent-aligned frame!
        we = self.w_early.view(1, 5, 1)
        wl = self.w_late.view(1, 5, 1)
        # Each 3-vector = (forward_toward_opp, lateral_left, vertical_z)
        dl_e = a[:, 5:8].unsqueeze(1) * torch.tensor([0.45, 0.30, 0.38], device=obs.device)
        dl_l = a[:, 8:11].unsqueeze(1) * torch.tensor([0.55, 0.30, 0.42], device=obs.device)
        dr_e = a[:, 11:14].unsqueeze(1) * torch.tensor([0.45, 0.30, 0.38], device=obs.device)
        dr_l = a[:, 14:17].unsqueeze(1) * torch.tensor([0.55, 0.30, 0.42], device=obs.device)
        dl = we * dl_e + wl * dl_l  # [B, 5, 3]
        dr = we * dr_e + wl * dr_l  # [B, 5, 3]

        # Left & right ankle wide horse-stance bracing offsets in opponent-aligned frame
        la_off = a[:, 17:19] * 0.22  # (fwd, lat)
        ra_off = a[:, 19:21] * 0.22
        z0 = torch.zeros_like(dx_all[..., 0])
        dp_pelv = torch.stack((z0, z0, dz_pelv.expand(-1, 5)), dim=-1)
        dp_lw = torch.stack(
            (
                dl[..., 0] * ux + dl[..., 1] * lx,
                dl[..., 0] * uy + dl[..., 1] * ly,
                dl[..., 2] + dz_pelv * 0.5,
            ),
            dim=-1,
        )
        dp_rw = torch.stack(
            (
                dr[..., 0] * ux + dr[..., 1] * lx,
                dr[..., 0] * uy + dr[..., 1] * ly,
                dr[..., 2] + dz_pelv * 0.5,
            ),
            dim=-1,
        )
        dp_la = torch.stack(
            (
                (la_off[:, 0:1] * ux + (la_off[:, 1:2] + 0.08) * lx).expand(-1, 5),
                (la_off[:, 0:1] * uy + (la_off[:, 1:2] + 0.08) * ly).expand(-1, 5),
                z0,
            ),
            dim=-1,
        )
        dp_ra = torch.stack(
            (
                (ra_off[:, 0:1] * ux + (ra_off[:, 1:2] - 0.08) * lx).expand(-1, 5),
                (ra_off[:, 0:1] * uy + (ra_off[:, 1:2] - 0.08) * ly).expand(-1, 5),
                z0,
            ),
            dim=-1,
        )
        base_shift = torch.stack((dx_all, dy_all, torch.zeros_like(dx_all)), dim=-1)
        pt_shift = torch.stack((dp_pelv, dp_lw, dp_rw, dp_la, dp_ra), dim=2)
        pos_h = pos_h + base_shift + pt_shift

        return heading_to_c225_pure(R_h2p, pos_h, rot_h)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic deployment / ONNX export forward: [B, 1097] -> [B, 225]."""
        info = extract_combat_heading_features(obs)
        mean = self.actor_net(info["feat"])
        return self._compose_c225(obs, mean, info)

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        info = extract_combat_heading_features(obs)
        feat = info["feat"]
        mean = self.actor_net(feat)
        val = self.critic_net(feat).squeeze(-1)
        std = self.log_std.exp().clamp(0.05, 0.80)
        if deterministic:
            raw_act = mean
        else:
            raw_act = mean + std * torch.randn_like(mean)
        logp = -0.5 * (((raw_act - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        c225 = self._compose_c225(obs, raw_act, info)
        return c225, raw_act, logp, val, feat

    def evaluate_actions(self, feat: torch.Tensor, raw_act: torch.Tensor):
        mean = self.actor_net(feat)
        val = self.critic_net(feat).squeeze(-1)
        std = self.log_std.exp().clamp(0.05, 0.80)
        logp = -0.5 * (((raw_act - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val


def load_v4_residual_policy(ckpt_path: Path, device: str = "cpu") -> FastPunchResidualActorCritic:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_pol = load_policy(Path(ck["base_checkpoint"])).to(device).eval()
    pol = FastPunchResidualActorCritic(base_pol, ck["neutral_c225"].to(device)).to(device)
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--init-v4-ckpt", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=320)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--episode-steps", type=int, default=650)
    ap.add_argument("--close-spawn-prob", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init-std", type=float, default=0.32)
    ap.add_argument("--hit-w", type=float, default=22.0)
    ap.add_argument("--alt-w", type=float, default=16.0)
    ap.add_argument("--pt-w", type=float, default=10.0)
    ap.add_argument("--bridge-w", type=float, default=2.2)
    ap.add_argument("--stance-w", type=float, default=1.0)
    ap.add_argument("--ko-win-w", type=float, default=80.0)
    ap.add_argument("--ko-loss-w", type=float, default=-100.0)
    ap.add_argument("--self-play-ckpt", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=44001)
    ap.add_argument("--save-every", type=int, default=40)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_everything(args.seed)
    device = "cuda:0"
    args.output.mkdir(parents=True, exist_ok=True)

    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
    neutral = torch.as_tensor(load_neutral_reference(paths["lower_onnx"], paths["arena_scene"]), device=device, dtype=torch.float32)

    base_pol = load_policy(args.base_ckpt).to(device).eval()
    policy = FastPunchResidualActorCritic(base_pol, neutral, init_std=args.init_std).to(device)
    if args.init_v4_ckpt is not None and args.init_v4_ckpt.is_file():
        ck = torch.load(args.init_v4_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"])
        print(f"Warm-started v4 residual weights from {args.init_v4_ckpt}", flush=True)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, eps=1e-5)

    # Load all 5 opponent archetypes on GPU
    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()
    opp_t32 = load_policy(T32_CKPT).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_CKPT).to(device).eval()
    opp_sw = load_policy(SWEEP_V3_CKPT).to(device).eval()
    opp_sp = None
    if args.self_play_ckpt is not None and args.self_play_ckpt.is_file():
        opp_sp = load_v4_residual_policy(args.self_play_ckpt, device)

    N = args.num_envs
    rt = BASE / f".rt_v4_{os.getpid()}"
    env = mujoco_env.MujocoSandbagEnv(assets, paths, N, device, rt, args.seed, standing_reference=None)
    env.max_episode_length = args.episode_steps

    # Dual-spawn curriculum (e.g., 35% close pocket 0.58-0.90m, 65% official 2.0m)
    if args.close_spawn_prob > 0.0:
        orig_reset_env = env._reset

        def curr_reset(ids):
            orig_reset_env(ids)
            if len(ids) == 0:
                return
            mask = torch.rand(len(ids), device=device) < args.close_spawn_prob
            if not bool(mask.any()):
                return
            cids = ids[mask]
            qpos = wp.to_torch(env.physics.data.qpos)
            qi0, qi1 = env.physics.root_qi[0], env.physics.root_qi[1]
            p0, p1 = qpos[cids, qi0 : qi0 + 2], qpos[cids, qi1 : qi1 + 2]
            mid = 0.5 * (p0 + p1)
            diff = p1 - p0
            u = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            td = 0.58 + 0.34 * torch.rand((len(cids), 1), device=device)
            qpos[cids, qi0 : qi0 + 2] = mid - 0.5 * td * u
            qpos[cids, qi1 : qi1 + 2] = mid + 0.5 * td * u

        env._reset = curr_reset

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    last_hit_hand = torch.full((N,), -1, dtype=torch.long, device=device)
    time_since_any = torch.full((N,), 10.0, device=device)
    time_since_hand = torch.full((N, 2), 10.0, device=device)

    def obs_sub():
        orig_sub()
        observer.observe()

    def obs_res(ids):
        orig_res(ids)
        observer.reset(ids)
        last_hit_hand[ids] = -1
        time_since_any[ids] = 10.0
        time_since_hand[ids] = 10.0

    env.physics.substep = obs_sub
    env.physics.reset = obs_res

    point_ids = [BODY_NAMES.index(n) for n in POINTS]
    torso_id = BODY_NAMES.index("torso_link")
    floor_h = float(env.physics.floor_height)

    obs = env.reset()
    H = args.horizon
    metrics_path = args.output / "metrics.jsonl"

    # Buffers
    buf_feat = torch.zeros((H, N, 87), device=device)
    buf_act = torch.zeros((H, N, policy.ACT_DIM), device=device)
    buf_logp = torch.zeros((H, N), device=device)
    buf_val = torch.zeros((H, N), device=device)
    buf_rew = torch.zeros((H, N), device=device)
    buf_done = torch.zeros((H, N), device=device)
    prev_raw_act = torch.zeros((N, policy.ACT_DIM), device=device)

    try:
        for it in range(1, args.updates + 1):
            t_it = time.monotonic()
            # Linear LR decay gently from lr -> 0.25*lr
            cur_lr = args.lr * (1.0 - 0.75 * (it - 1) / max(1, args.updates))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            it_hits = it_opp_hits = it_pt_hits = it_alt_hits = it_oko = it_sko = 0
            it_sum_d = it_sum_ph = it_sum_sep = it_sum_imp = it_sum_rew = 0.0
            it_wl_frames = it_sprawl_frames = 0

            with torch.no_grad():
                for step in range(H):
                    observer.begin_control_step()
                    for buf in env.continuous_time_buffers.values():
                        buf.zero_()

                    oa = obs["robot_A"]["task_policy"]
                    ob = obs["robot_B"]["task_policy"]
                    c225_a, raw_a, logp_a, val_a, feat_a = policy.act_and_value(oa, deterministic=False)

                    # Multi-opponent roster across 128 envs:
                    # 0..24 Standing | 24..56 V2_96 | 56..80 T32 | 80..104 Crawler_4A | 104..128 Sweep_v3 (or 112..128 self-play)
                    act_b = torch.empty((N, 225), device=device, dtype=ob.dtype)
                    act_b[0:24] = neutral
                    act_b[24:56] = opp_v2(ob[24:56])
                    act_b[56:80] = opp_t32(ob[56:80])
                    act_b[80:104] = opp_cr(ob[80:104])
                    if opp_sp is not None:
                        act_b[104:116] = opp_sw(ob[104:116])
                        act_b[116:128] = opp_sp(ob[116:128])
                    else:
                        act_b[104:128] = opp_sw(ob[104:128])

                    obs, _, done, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                    max_f, imp = observer.finish_control_step()
                    invalid = infos["invalid_envs"]
                    valid = ~invalid

                    counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                    hand_h = torch.as_tensor(observer.official.hand_hits.copy(), device=device)
                    counts[invalid] = 0.0
                    hand_h[invalid] = 0.0
                    ko_a = infos["robot_A"]["terminated"] & valid
                    ko_b = infos["robot_B"]["terminated"] & valid

                    time_since_any.add_(DT)
                    time_since_hand.add_(DT)
                    lh = (hand_h[:, 0, 0] > 0.5) & valid
                    rh = (hand_h[:, 0, 1] > 0.5) & valid
                    anyh = lh | rh

                    l_pt_imp = imp[:, 0] + imp[:, 2]
                    r_pt_imp = imp[:, 1] + imp[:, 3]
                    pt_h = (lh & (l_pt_imp > 0.05)).float() + (rh & (r_pt_imp > 0.05)).float()
                    alt_h = (
                        (lh & (last_hit_hand == 1) & (time_since_any <= 1.0)).float()
                        + (rh & (last_hit_hand == 0) & (time_since_any <= 1.0)).float()
                        + (lh & rh).float()
                    )
                    time_since_hand[:, 0] = torch.where(lh, torch.zeros_like(time_since_hand[:, 0]), time_since_hand[:, 0])
                    time_since_hand[:, 1] = torch.where(rh, torch.zeros_like(time_since_hand[:, 1]), time_since_hand[:, 1])
                    time_since_any[:] = torch.where(anyh, torch.zeros_like(time_since_any), time_since_any)
                    last_hit_hand[:] = torch.where(lh & (~rh), torch.zeros_like(last_hit_hand), last_hit_hand)
                    last_hit_hand[:] = torch.where(rh & (~lh), torch.ones_like(last_hit_hand), last_hit_hand)
                    last_hit_hand[:] = torch.where(lh & rh, 1 - last_hit_hand.clamp(0, 1), last_hit_hand)

                    # Kinematics
                    ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
                    ep, ev = ed.body_pos_w[:, point_ids], ed.body_lin_vel_w[:, point_ids]
                    etp, etv, etq = ed.body_pos_w[:, torso_id], ed.body_lin_vel_w[:, torso_id], ed.body_quat_w[:, torso_id]
                    op, otp, oq = od.body_pos_w[:, point_ids], od.body_pos_w[:, torso_id], od.body_quat_w[:, torso_id]

                    eph = ep[:, 0, 2] - floor_h
                    eth = etp[:, 2] - floor_h
                    efh = ep[:, 3:5, 2] - floor_h
                    oph = op[:, 0, 2] - floor_h
                    erot = matrix(ed.body_quat_w[:, point_ids[0]])
                    efwd = erot[:, :2, 0] / erot[:, :2, 0].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    etuz = matrix(etq)[:, 2, 2].clamp(-1.0, 1.0)
                    ouz = matrix(oq)[:, 2, 2].clamp(-1.0, 1.0)

                    ego_low = env.metrics["robot_A"]["fallen"] & valid
                    opp_low = env.metrics["robot_B"]["fallen"] & valid
                    sprawling = (max_f[:, 6] >= 12.0) | (eph < 0.36) | (eth < 0.40) | (etuz < 0.45)
                    safe = (~sprawling) & (~ego_low) & valid

                    to_opp = op[:, 0, :2] - ep[:, 0, :2]
                    dxy = to_opp.norm(dim=-1).clamp_min(1e-6)
                    dir_opp = to_opp / dxy[:, None]
                    cos_face = (efwd * dir_opp).sum(-1)
                    face_sc = ((cos_face + 0.1) / 1.1).clamp(0.0, 1.0)

                    # 1. Aggressive closing-in & pocket retention
                    opp_crawl = (oph < 0.52).float()
                    t_dist = 0.52 - 0.08 * opp_crawl
                    v_tow = (ev[:, 0, :2] * dir_opp).sum(-1)
                    need_close = (dxy > (t_dist + 0.10)).float()
                    dist_prog = (2.50 - (dxy - t_dist).clamp_min(0.0)).clamp(0.0, 2.50) / 2.50
                    far_pen = -2.5 * (dxy > 0.95).float()
                    r_app = (4.5 * need_close * v_tow.clamp(-0.5, 2.5) + 3.0 * dist_prog + 1.5 * face_sc) * safe.float() + far_pen

                    # 2. Pocket-gated wide low horse-stance posture (宽马步低姿态)
                    pocket_gate = torch.exp(-(((dxy - 0.62).clamp_min(0.0) / 0.36) ** 2))
                    asep = (ep[:, 3, :2] - ep[:, 4, :2]).norm(dim=-1)
                    sep_err = (0.42 - asep).clamp_min(0.0) + (asep - 0.72).clamp_min(0.0)
                    wide_sc = torch.exp(-((sep_err / 0.14) ** 2))
                    ph_err = (0.48 - eph).clamp_min(0.0) * 2.0 + (eph - 0.66).clamp_min(0.0)
                    low_sc = torch.exp(-((ph_err / 0.10) ** 2))
                    torso_sc = ((etuz - 0.55) / 0.20).clamp(0.0, 1.0)
                    foot_pen = (efh.max(dim=-1).values - 0.25).clamp_min(0.0) * 4.0
                    r_stance = args.stance_w * (
                        pocket_gate * (2.5 * wide_sc + 2.5 * low_sc + 1.0 * torso_sc * face_sc) * safe.float() - foot_pen
                    )
                    r_sprawl = -8.0 * sprawling.float() - 6.0 * ego_low.float()

                    # 3. Short-amplitude alternating fast punches aimed at opponent pelvis & torso!
                    aim_pos = 0.55 * op[:, 0] + 0.45 * otp
                    lv_rel, rv_rel = ev[:, 1] - etv, ev[:, 2] - etv
                    dl_v, dr_v = aim_pos - ep[:, 1], aim_pos - ep[:, 2]
                    dl_d, dr_d = dl_v.norm(dim=-1).clamp_min(1e-6), dr_v.norm(dim=-1).clamp_min(1e-6)
                    v_aim_l = (lv_rel * (dl_v / dl_d[:, None])).sum(-1)
                    v_aim_r = (rv_rel * (dr_v / dr_d[:, None])).sum(-1)
                    vf_l = (lv_rel[:, :2] * efwd).sum(-1)
                    vf_r = (rv_rel[:, :2] * efwd).sum(-1)
                    anti_ph = torch.tanh((-vf_l * vf_r).clamp_min(0.0) / 3.0)
                    close_l = torch.exp(-(dl_d ** 2) / 0.22)
                    close_r = torch.exp(-(dr_d ** 2) / 0.22)
                    ready_l = (time_since_hand[:, 0] >= 0.18).float()
                    ready_r = (time_since_hand[:, 1] >= 0.18).float()
                    in_pock = (dxy < 1.05).float() * safe.float() * (cos_face > 0.35).float()
                    r_kin = in_pock * (
                        3.5 * (ready_l * torch.tanh(v_aim_l.clamp_min(0.0) / 2.2) * (0.3 + 0.7 * close_l)
                               + ready_r * torch.tanh(v_aim_r.clamp_min(0.0) / 2.2) * (0.3 + 0.7 * close_r))
                        + 3.0 * anti_ph * (0.35 + 0.65 * torch.maximum(close_l, close_r))
                        + 1.2 * (close_l + close_r)
                    )

                    # 4. Dense 200 Hz Pelvis & Torso Normal Impulse Bridge (smoothly bridges 0 -> 5 N*s!)
                    l_br = (1.20 * imp[:, 0] + 1.00 * imp[:, 2]).clamp(0.0, 5.0) / 5.0
                    r_br = (1.20 * imp[:, 1] + 1.00 * imp[:, 3]).clamp(0.0, 5.0) / 5.0
                    r_bridge = args.bridge_w * safe.float() * (ready_l * l_br + ready_r * r_br)

                    # 5. Opponent destabilization & smooth action regularization
                    r_opp_down = (1.5 * (1.0 - ouz).clamp(0.0, 1.0) * (dxy < 1.3).float() + 8.0 * (opp_low & safe).float()) * safe.float()
                    r_smooth = -0.015 * ((torch.tanh(raw_a) - torch.tanh(prev_raw_act)) ** 2).mean(dim=-1)
                    prev_raw_act = torch.where(done.bool().unsqueeze(-1), torch.zeros_like(raw_a), raw_a)

                    rew = (
                        args.hit_w * counts[:, 0]
                        + args.pt_w * pt_h
                        + args.alt_w * alt_h
                        - 8.0 * counts[:, 1]
                        + args.ko_win_w * ko_b.float()
                        + args.ko_loss_w * ko_a.float()
                        + r_bridge
                        + DT * (r_app + r_stance + r_sprawl + r_kin + r_opp_down)
                        + r_smooth
                    )
                    rew[invalid] = 0.0

                    buf_feat[step] = feat_a
                    buf_act[step] = raw_a
                    buf_logp[step] = logp_a
                    buf_val[step] = val_a
                    buf_rew[step] = rew
                    buf_done[step] = ((done > 0) | invalid).float()

                    it_hits += int(counts[:, 0].sum().item())
                    it_opp_hits += int(counts[:, 1].sum().item())
                    it_pt_hits += int(pt_h.sum().item())
                    it_alt_hits += int(alt_h.sum().item())
                    it_oko += int(ko_b.sum().item())
                    it_sko += int(ko_a.sum().item())
                    it_sum_d += float(dxy[valid].mean().item())
                    it_sum_ph += float(eph[valid].mean().item())
                    it_sum_sep += float(asep[valid].mean().item())
                    it_sum_imp += float((l_pt_imp + r_pt_imp)[valid].mean().item())
                    it_sum_rew += float(rew[valid].mean().item())
                    it_wl_frames += int((safe & (dxy < 0.95) & (asep >= 0.38) & (eph >= 0.44) & (eph <= 0.70)).sum().item())
                    it_sprawl_frames += int((sprawling & valid).sum().item())

                # Bootstrap final value
                next_feat = extract_combat_heading_features(obs["robot_A"]["task_policy"])["feat"]
                next_val = policy.critic_net(next_feat).squeeze(-1)

                # GAE
                gamma, lam = 0.99, 0.95
                adv = torch.zeros_like(buf_rew)
                last_gae = torch.zeros(N, device=device)
                for step in reversed(range(H)):
                    nv = next_val if step == H - 1 else buf_val[step + 1]
                    nt = 1.0 - buf_done[step]
                    delta = buf_rew[step] + gamma * nv * nt - buf_val[step]
                    last_gae = delta + gamma * lam * nt * last_gae
                    adv[step] = last_gae
                ret = adv + buf_val

            # PPO update (4 epochs x 4 minibatches)
            flat_feat = buf_feat.reshape(H * N, 87)
            flat_act = buf_act.reshape(H * N, policy.ACT_DIM)
            flat_logp = buf_logp.reshape(H * N)
            flat_adv = adv.reshape(H * N)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std().clamp_min(1e-6))
            flat_ret = ret.reshape(H * N)
            flat_val = buf_val.reshape(H * N)

            tot_n = H * N
            mb = tot_n // 4
            kls = []
            for _ in range(4):
                perm = torch.randperm(tot_n, device=device)
                for s0 in range(0, tot_n, mb):
                    idx = perm[s0 : s0 + mb]
                    new_lp, ent, new_v = policy.evaluate_actions(flat_feat[idx], flat_act[idx])
                    ratio = (new_lp - flat_logp[idx]).clamp(-6.0, 6.0).exp()
                    surr1 = ratio * flat_adv[idx]
                    surr2 = ratio.clamp(0.8, 1.2) * flat_adv[idx]
                    p_loss = -torch.minimum(surr1, surr2).mean()
                    v_clip = flat_val[idx] + (new_v - flat_val[idx]).clamp(-0.5, 0.5)
                    v_loss = 0.5 * torch.maximum((new_v - flat_ret[idx]) ** 2, (v_clip - flat_ret[idx]) ** 2).mean()
                    loss = p_loss + 0.5 * v_loss - 0.004 * ent.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    kls.append(float((flat_logp[idx] - new_lp).mean().abs().item()))

            row = {
                "iteration": it,
                "transitions": it * H * N,
                "elapsed_s": round(time.monotonic() - t0, 1),
                "lr": round(cur_lr, 6),
                "std_mean": round(float(policy.log_std.exp().mean().item()), 3),
                "kl": round(float(np.mean(kls)), 4),
                "rew_mean": round(it_sum_rew / H, 4),
                "hits_ego": it_hits,
                "hits_opp": it_opp_hits,
                "pt_hits": it_pt_hits,
                "alt_hits": it_alt_hits,
                "ko_win": it_oko,
                "ko_loss": it_sko,
                "dist_m": round(it_sum_d / H, 3),
                "pelvis_h": round(it_sum_ph / H, 3),
                "ankle_sep": round(it_sum_sep / H, 3),
                "pt_imp_ns": round(it_sum_imp / H, 4),
                "wl_ratio": round(it_wl_frames / (H * N), 3),
                "sprawl_ratio": round(it_sprawl_frames / (H * N), 4),
            }
            with metrics_path.open("a") as fp:
                fp.write(json.dumps(row) + "\n")

            if it == 1 or it % 10 == 0 or it == args.updates:
                print(
                    f"[v4 it={it:3d}/{args.updates}] rew={row['rew_mean']:+.3f} "
                    f"HIT={it_hits:3d}:{it_opp_hits:<2d} (PT={it_pt_hits:3d} ALT={it_alt_hits:2d}) "
                    f"KO={it_oko:2d}:{it_sko:<2d} | imp={row['pt_imp_ns']:.3f}Ns "
                    f"d={row['dist_m']:.2f}m ph={row['pelvis_h']:.2f}m sep={row['ankle_sep']:.2f}m "
                    f"wl={row['wl_ratio']:.2f} sp={row['sprawl_ratio']:.3f} std={row['std_mean']:.2f} ({row['elapsed_s']}s)",
                    flush=True,
                )

            if it % args.save_every == 0 or it == args.updates:
                torch.save(
                    {
                        "format": "fast_punch_v4_residual_v1",
                        "iteration": it,
                        "base_checkpoint": str(args.base_ckpt),
                        "base_sha256": sha256(args.base_ckpt),
                        "neutral_c225": neutral.cpu(),
                        "state_dict": policy.state_dict(),
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        "metrics": row,
                    },
                    args.output / f"model_{it}.pt",
                )
    finally:
        shutil.rmtree(rt, ignore_errors=True)

    write_json(args.output / "v4-complete.json", {"status": "PASS", "updates": args.updates, "elapsed_s": round(time.monotonic() - t0, 1)})
    print(f"V4_COMPLETE updates={args.updates} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
