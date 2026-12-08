"""Stage 4 (Wave 9 - Deep Squat Low-COG + Tight Body-Hugging Short-Stroke Fast Punches
+ Coordinated Body Sway / Torso Rotation High-Damage PPO):

Builds a dedicated competition-legal stateless policy `FastPunchV9DeepSquatPolicy`
(4.63 MB single-file ONNX, [1, 1097] -> [1, 225], zero Atan/einsum/ScatterND, strict CUDA-EP PASS),
warm-start compatible with Wave 5/6/8 checkpoints.

Implements the exact 2 user directives on real 3D MuJoCo physics & action-space geometry:
  1. Wide Horse Stance -> Compact Deep Squat Low Center-of-Gravity (深蹲降重心，稳保骨盆高度):
     - Action space: removes Wave 5/8 hardcoded wide-stance lateral ankle spread (+-0.11m -> +-0.02m)
       and shifts pelvis crouch bias deeper (dz_pelv = a * 0.24 - 0.20) so deep squat is effortless.
     - Target pelvis height: eph in [0.39, 0.48] m (center ~0.435 m — 16-19 cm lower than Wave 8,
       with a crisp safety wall below 0.36 m to stay safely above the 0.30 m official KO threshold!).
     - Compact deep-squat foot width: ankle_sep in [0.24, 0.42] m (deep knee bend, zero wide split!).
  2. Eliminate Wide Swinging Punches -> Tight Body-Hugging Short-Amplitude Fast Punches + Body Sway:
     - Action space: tightens lateral wrist swing scale from 0.30 m -> 0.18 m AND adds explicit
       body-sway roll control (`droll`) alongside amplified torso yaw rotation (`dyaw = 0.78`).
     - Tight body-hugging punch corridor: wrists kept close along body sides (|lat| in [0.06, 0.25] m),
       elbows tucked to ribs (|elb_lat| <= 0.23 m), short forward piston travel (fwd in [0.06, 0.48] m),
       strong anti-swing penalty + Compact-Hit Jackpot (+26 per tucked official HIT!).
     - Coordinated Body Sway & High-Damage Power: couples left/right short punches with synchronized
       torso yaw twist (`+-torso_yaw_vel`) and lateral weight-transfer body sway (`v_sway`), plus a
       Heavy-Damage Impulse Bonus above the 5.0 N*s official threshold so compact body-driven punches
       hit faster AND harder!
     - Retains Wave 8 distance-locking footwork & anti-crawler dorsal back-attack scoring.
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
from train_fast_punch_v4_residual import (
    CRAWLER_4A_CKPT,
    SWEEP_V3_CKPT,
    T32_CKPT,
    V2_96_CKPT,
    _rot_y_from_sincos,
    _rot_z_from_sincos,
    extract_combat_heading_features,
    heading_to_c225_pure,
)
from train_fast_punch_v5_alternating import (
    extract_v5_features,
    load_v5_policy,
)
from holoboxing.data.common import sha256, write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import project_xz
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS
from holoboxing.training.tasks.combat.mdp.geometry import matrix


def _rot_x_from_sincos(sin_a: torch.Tensor, cos_a: torch.Tensor) -> torch.Tensor:
    """Pure CUDA-EP-native X (roll/body-sway) rotation matrix from sin/cos. Output [*, 3, 3]."""
    z = torch.zeros_like(sin_a)
    o = torch.ones_like(sin_a)
    row0 = torch.stack((o, z, z), dim=-1)
    row1 = torch.stack((z, cos_a, -sin_a), dim=-1)
    row2 = torch.stack((z, sin_a, cos_a), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


class FastPunchV9DeepSquatPolicy(nn.Module):
    """Stateless [B, 1097] -> [B, 225] Deep-Squat + Tight Body-Hugging Fast-Punch + Body-Sway Policy.

    Action space (dim = 27):
      0..2   : pelvis heading-frame target velocity (v_fwd, v_lat, dz_pelv centered deep at -0.20 m)
      3..4   : amplified pelvis/torso yaw twist (dyaw=0.78) & forward lean (dpitch=0.52)
      5..10  : left wrist 2-stage compact heading offset (tight lateral scale = 0.18 m!)
      11..16 : right wrist 2-stage compact heading offset (tight lateral scale = 0.18 m!)
      17..20 : compact deep-squat ankle xy offsets (neutral +-0.02 m bias, NO wide split!)
      21..25 : 5-point base-vs-refined blend logits
      26     : coordinated body-sway roll (droll=0.36) for bob-and-weave + punch weight transfer!
    """

    FEAT_DIM = 93
    ACT_DIM = 27

    def __init__(
        self,
        base_policy: nn.Module,
        neutral_c225: torch.Tensor,
        init_std: float = 0.28,
        pelvis_bias: float = -0.20,
        wrist_lat_scale: float = 0.18,
        ankle_lift_gain: float = 0.0,
        wrist_fwd_scale: float = 0.54,
        wrist_z_scale: float = 0.42,
        wrist_fwd_bias: float = 0.0,
        wrist_ref_floor: float = 0.0,
        ankle_xy_scale: float = 0.18,
        piston_box_mode: bool = False,
        piston_x_min: float = 0.27,
        piston_x_max: float = 0.63,
        piston_lat_center: float = 0.085,
        piston_lat_half: float = 0.040,
        piston_z_base: float = 0.19,
        piston_z_scale: float = 0.055,
        dyaw_scale: float = 0.20,
        dpitch_center: float = 0.30,
        dpitch_scale: float = 0.12,
        droll_scale: float = 0.06,
        dz_scale: float = 0.08,
        foot_stagger_bias: float = 0.10,
        v_fwd_scale: float = 1.40,
        v_fwd_bias: float = 0.32,
        v_lat_scale: float = 0.60,
        body_ref_floor: float = 0.60,
        piston_r_x_offset: float = 0.0,
        piston_z_min_stand: float = 0.09,
        crawl_drop_thresh: float = 0.50,
        crawl_dz_drop: float = 0.06,
        clock_freqs: tuple = (2.0, 3.0, 4.0),
        piston_snap_gain: float = 2.0,
        piston_vel_lead: float = 0.0,
        piston_yaw_couple: float = 0.0,
        resonance_mode: bool = False,
        res_freq_hz: float = 3.85,
        res_crawl_freq_hz: float = 2.7,
        res_sharp: float = 3.0,
        res_bias: float = 0.20,
        res_asym: float = 0.20,
        res_amp_bias: float = 1.2,
        res_r_yaw_mult: float = 1.20,
        res_r_x_extra: float = 0.045,
        res_lead_gain: float = 0.0,
        res_range_cut: float = 1.05,
        res_recoil_damp: float = 1.0,
        res_yaw_delay: float = 0.0,
        res_surge_x: float = 0.0,
        res_surge_pitch: float = 0.0,
        res_lat_converge: float = 0.0,
        res_x_clip_max: float = 1.06,
    ):
        super().__init__()
        self.base_policy = base_policy.eval()
        for p in self.base_policy.parameters():
            p.requires_grad_(False)
        self.pelvis_bias = float(pelvis_bias)
        self.wrist_lat_scale = float(wrist_lat_scale)
        self.ankle_lift_gain = float(ankle_lift_gain)
        self.wrist_fwd_scale = float(wrist_fwd_scale)
        self.wrist_z_scale = float(wrist_z_scale)
        self.wrist_fwd_bias = float(wrist_fwd_bias)
        self.wrist_ref_floor = float(wrist_ref_floor)
        self.ankle_xy_scale = float(ankle_xy_scale)
        self.piston_box_mode = bool(piston_box_mode)
        self.piston_x_min = float(piston_x_min)
        self.piston_x_max = float(piston_x_max)
        self.piston_lat_center = float(piston_lat_center)
        self.piston_lat_half = float(piston_lat_half)
        self.piston_z_base = float(piston_z_base)
        self.piston_z_scale = float(piston_z_scale)
        self.dyaw_scale = float(dyaw_scale)
        self.dpitch_center = float(dpitch_center)
        self.dpitch_scale = float(dpitch_scale)
        self.droll_scale = float(droll_scale)
        self.dz_scale = float(dz_scale)
        self.foot_stagger_bias = float(foot_stagger_bias)
        self.v_fwd_scale = float(v_fwd_scale)
        self.v_fwd_bias = float(v_fwd_bias)
        self.v_lat_scale = float(v_lat_scale)
        self.body_ref_floor = float(body_ref_floor)
        self.piston_r_x_offset = float(piston_r_x_offset)
        self.piston_z_min_stand = float(piston_z_min_stand)
        self.crawl_drop_thresh = float(crawl_drop_thresh)
        self.crawl_dz_drop = float(crawl_dz_drop)
        self.clock_freqs = tuple(float(f) for f in clock_freqs)
        self.piston_snap_gain = float(piston_snap_gain)
        self.piston_vel_lead = float(piston_vel_lead)
        self.piston_yaw_couple = float(piston_yaw_couple)
        self.resonance_mode = bool(resonance_mode)
        self.res_freq_hz = float(res_freq_hz)
        self.res_crawl_freq_hz = float(res_crawl_freq_hz)
        self.res_sharp = float(res_sharp)
        self.res_bias = float(res_bias)
        self.res_asym = float(res_asym)
        self.res_amp_bias = float(res_amp_bias)
        self.res_r_yaw_mult = float(res_r_yaw_mult)
        self.res_r_x_extra = float(res_r_x_extra)
        self.res_lead_gain = float(res_lead_gain)
        self.res_range_cut = float(res_range_cut)
        self.res_recoil_damp = float(res_recoil_damp)
        self.res_yaw_delay = float(res_yaw_delay)
        self.res_surge_x = float(res_surge_x)
        self.res_surge_pitch = float(res_surge_pitch)
        self.res_lat_converge = float(res_lat_converge)
        self.res_x_clip_max = float(res_x_clip_max)

        n_flat = neutral_c225.reshape(5, 5, 9).clone()
        self.register_buffer("neutral_pos0", n_flat[..., :3])
        self.register_buffer("neutral_rot0", project_xz(n_flat[..., 3:]))
        self.register_buffer("dts", torch.tensor([0.02, 0.04, 0.06, 0.08, 0.10], dtype=torch.float32))
        self.register_buffer("w_early", torch.tensor([0.5, 1.0, 0.7, 0.3, 0.0], dtype=torch.float32))
        self.register_buffer("w_late", torch.tensor([0.2, 0.4, 0.7, 0.9, 1.0], dtype=torch.float32))
        self.register_buffer("piston_we", torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0], dtype=torch.float32), persistent=False)
        self.register_buffer("piston_wl", torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], dtype=torch.float32), persistent=False)

        self.actor_net = nn.Sequential(
            nn.Linear(self.FEAT_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.ACT_DIM),
        )
        nn.init.zeros_(self.actor_net[-1].weight)
        nn.init.zeros_(self.actor_net[-1].bias)

        self.critic_net = nn.Sequential(
            nn.Linear(self.FEAT_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((self.ACT_DIM,), math.log(init_std), dtype=torch.float32))

    def load_v8_warmstart(self, v8_state: dict, init_std: float = 0.28):
        """Warm-start all shared 93->256->256->128->26 weights from Wave 5/6/8; zero-init new 27th droll output."""
        own = self.state_dict()
        for k, v in v8_state.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k].copy_(v)
            elif k == "actor_net.6.weight" and v.shape[0] == 26:
                own[k].zero_()
                own[k][:26, :].copy_(v)
                # Gentle init on 27th body-sway roll dim so PPO immediately explores sway!
                nn.init.normal_(own[k][26:27, :], mean=0.0, std=0.02)
            elif k == "actor_net.6.bias" and v.shape[0] == 26:
                own[k].zero_()
                own[k][:26].copy_(v)
        self.load_state_dict(own)
        with torch.no_grad():
            self.log_std.fill_(math.log(init_std))

    def _compose_c225(self, obs: torch.Tensor, raw_act: torch.Tensor, info: dict) -> torch.Tensor:
        B = obs.shape[0]
        a = torch.tanh(raw_act)
        R_p2h, R_h2p = info["R_p2h"], info["R_h2p"]
        ux, uy = info["ux_h"], info["uy_h"]
        lx, ly = -uy, ux

        with torch.no_grad():
            y_base = self.base_policy(obs)
        b_all = y_base.reshape(B, 5, 5, 9)
        b_pos_p = b_all[..., :3]
        b_rot_p = project_xz(b_all[..., 3:].reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)
        b_pos_h = torch.matmul(b_pos_p.reshape(B, 25, 3), R_h2p).reshape(B, 5, 5, 3)
        b_rot_h = torch.matmul(R_p2h[:, None, None, :, :], b_rot_p)

        t_frac = (self.dts / 0.10).view(1, 5)
        cx_t = 1.0 + t_frac * (ux - 1.0)
        sy_t = t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn = cx_t / cn
        sin_turn = sy_t / cn

        if self.piston_box_mode:
            opp_z = info["opp_z_est"]
            is_crawl = torch.sigmoid((self.crawl_drop_thresh - opp_z) * 25.0)
            dts_2d = self.dts.view(1, 5)

            we_p = self.piston_we.view(1, 5)
            wl_p = self.piston_wl.view(1, 5)
            sg = self.piston_snap_gain
            ap_le = torch.tanh(raw_act[:, 5:6] * sg)
            ap_ll = torch.tanh(raw_act[:, 8:9] * sg)
            ap_re = torch.tanh(raw_act[:, 11:12] * sg)
            ap_rl = torch.tanh(raw_act[:, 14:15] * sg)
            u_lin_l = 0.5 * (we_p * ap_le + wl_p * ap_ll + 1.0)
            u_lin_r = 0.5 * (we_p * ap_re + wl_p * ap_rl + 1.0)

            if self.resonance_mode:
                # Wave 14: Phase-Coherent Curved 5-Frame Ballistic Dual-Piston Generator (100% stateless ONNX!)
                t_rem = obs[:, 1095:1096]
                has_t = (t_rem.abs() > 1e-4).to(obs.dtype)
                t_real_fut = (60.0 - t_rem) + dts_2d  # strictly increasing future timestamps [B, 5]
                in_rng = torch.sigmoid((self.res_range_cut - info["dxy"]) * 8.0)

                # Standing/boxer high-frequency wave vs crawler slower heavy-hammer wave (smoothly blended, zero chirp!)
                phi_s_l = (2.0 * math.pi * self.res_freq_hz) * t_real_fut
                phi_s_r = phi_s_l + math.pi
                phi_c_l = (2.0 * math.pi * self.res_crawl_freq_hz) * t_real_fut
                phi_c_r = phi_c_l + math.pi

                k_s, b_s, asym_s = self.res_sharp, self.res_bias, self.res_asym
                w_s_l = torch.sigmoid(k_s * (torch.sin(phi_s_l) + asym_s * torch.sin(2.0 * phi_s_l) - b_s))
                w_s_r = torch.sigmoid(k_s * (torch.sin(phi_s_r) + asym_s * torch.sin(2.0 * phi_s_r) - b_s))
                w_c_l = torch.sigmoid(k_s * (torch.sin(phi_c_l) + asym_s * torch.sin(2.0 * phi_c_l) - b_s))
                w_c_r = torch.sigmoid(k_s * (torch.sin(phi_c_r) + asym_s * torch.sin(2.0 * phi_c_r) - b_s))

                u_wave_l = (1.0 - is_crawl) * w_s_l + is_crawl * w_c_l
                u_wave_r = (1.0 - is_crawl) * w_s_r + is_crawl * w_c_r

                # RL controls per-hand amplitude gate & subtle offset residual; auto-calms on far approach!
                amp_l = torch.sigmoid(raw_act[:, 8:9] * 1.5 + self.res_amp_bias) * in_rng * has_t
                amp_r = torch.sigmoid(raw_act[:, 14:15] * 1.5 + self.res_amp_bias) * in_rng * has_t
                u_l = (1.0 - amp_l) * u_lin_l + amp_l * (u_wave_l + 0.14 * ap_le).clamp(0.0, 1.0)
                u_r = (1.0 - amp_r) * u_lin_r + amp_r * (u_wave_r + 0.14 * ap_re).clamp(0.0, 1.0)

                # Phase-coherent 5-frame synchronized boxing shoulder/hip micro-yaw snap (Wave 15: impact-phase aligned!)
                if self.res_yaw_delay != 0.0:
                    ys_l = torch.sigmoid(k_s * (torch.sin(phi_s_l - self.res_yaw_delay) + asym_s * torch.sin(2.0 * (phi_s_l - self.res_yaw_delay)) - b_s))
                    ys_r = torch.sigmoid(k_s * (torch.sin(phi_s_r - self.res_yaw_delay) + asym_s * torch.sin(2.0 * (phi_s_r - self.res_yaw_delay)) - b_s))
                    yc_l = torch.sigmoid(k_s * (torch.sin(phi_c_l - self.res_yaw_delay) + asym_s * torch.sin(2.0 * (phi_c_l - self.res_yaw_delay)) - b_s))
                    yc_r = torch.sigmoid(k_s * (torch.sin(phi_c_r - self.res_yaw_delay) + asym_s * torch.sin(2.0 * (phi_c_r - self.res_yaw_delay)) - b_s))
                    uy_l = (1.0 - amp_l) * u_lin_l + amp_l * ((1.0 - is_crawl) * ys_l + is_crawl * yc_l)
                    uy_r = (1.0 - amp_r) * u_lin_r + amp_r * ((1.0 - is_crawl) * ys_r + is_crawl * yc_r)
                else:
                    uy_l, uy_r = u_l, u_r
                dyaw = a[:, 3:4] * self.dyaw_scale * t_frac + self.piston_yaw_couple * (
                    self.res_r_yaw_mult * uy_r - uy_l
                ) * in_rng
                surge_pulse = (
                    0.5 * (1.0 - torch.cos(2.0 * (phi_s_l - self.res_yaw_delay))) * (1.0 - is_crawl) * in_rng * has_t
                    if (self.res_surge_x != 0.0 or self.res_surge_pitch != 0.0)
                    else None
                )
            else:
                u_l, u_r = u_lin_l, u_lin_r
                surge_pulse = None
                dyaw = a[:, 3:4] * self.dyaw_scale * t_frac
                if self.piston_yaw_couple != 0.0:
                    dyaw = dyaw + self.piston_yaw_couple * (u_r - u_l) * (0.45 + 0.55 * t_frac)
            dpitch = (self.dpitch_center + a[:, 4:5] * self.dpitch_scale) * (0.65 + 0.35 * t_frac)
            if surge_pulse is not None and self.res_surge_pitch != 0.0:
                dpitch = dpitch + self.res_surge_pitch * surge_pulse
            droll = a[:, 26:27] * self.droll_scale * t_frac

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
            bf = self.body_ref_floor
            b_mask = torch.tensor([bf, 1.0, 1.0, bf, bf], device=obs.device, dtype=obs.dtype).view(1, 1, 5, 1)
            w_pt = b_mask + (1.0 - b_mask) * w_pt
            pos_base = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos

            v_fwd = a[:, 0:1] * self.v_fwd_scale + self.v_fwd_bias
            v_lat = a[:, 1:2] * self.v_lat_scale
            dz_pelv = a[:, 2:3] * self.dz_scale + self.pelvis_bias - self.crawl_dz_drop * is_crawl

            dx_all = (v_fwd * dts_2d) * ux + (v_lat * dts_2d) * lx
            dy_all = (v_fwd * dts_2d) * uy + (v_lat * dts_2d) * ly
            if surge_pulse is not None and self.res_surge_x != 0.0:
                dx_all = dx_all + (self.res_surge_x * surge_pulse) * ux
                dy_all = dy_all + (self.res_surge_x * surge_pulse) * uy

            p0 = pos_base[:, :, 0, :] + torch.stack((dx_all, dy_all, dz_pelv.expand(B, 5)), dim=-1)

            # Hard-constrained shoulder-front [+0.25m, +0.48m] narrow piston corridor + optional ballistic velocity-lead
            r_x_max = self.piston_x_max + (self.res_r_x_extra if self.resonance_mode else 0.0)
            xl = self.piston_x_min + u_l * (self.piston_x_max - self.piston_x_min)
            xr = (self.piston_x_min + self.piston_r_x_offset) + u_r * (r_x_max - self.piston_x_min)
            if self.resonance_mode and self.res_lead_gain != 0.0:
                # Per-frame central-difference PD-feedforward lead (cancels holomotion-v2 low-pass lag on strike & recoil!)
                du_l_k = torch.cat(
                    (u_l[:, 1:2] - u_l[:, 0:1], 0.5 * (u_l[:, 2:5] - u_l[:, 0:3]), u_l[:, 4:5] - u_l[:, 3:4]),
                    dim=1,
                )
                du_r_k = torch.cat(
                    (u_r[:, 1:2] - u_r[:, 0:1], 0.5 * (u_r[:, 2:5] - u_r[:, 0:3]), u_r[:, 4:5] - u_r[:, 3:4]),
                    dim=1,
                )
                if self.res_recoil_damp < 0.999:
                    du_l_k = torch.relu(du_l_k) - self.res_recoil_damp * torch.relu(-du_l_k)
                    du_r_k = torch.relu(du_r_k) - self.res_recoil_damp * torch.relu(-du_r_k)
                    x_lo_od = max(0.15, self.piston_x_min - 0.05)
                else:
                    x_lo_od = max(0.04, self.piston_x_min - 0.14)
                xl = (xl + self.res_lead_gain * du_l_k).clamp(x_lo_od, self.res_x_clip_max)
                xr = (xr + (self.res_lead_gain * 1.15) * du_r_k).clamp(x_lo_od, self.res_x_clip_max + 0.04)
            elif self.piston_vel_lead != 0.0:
                if self.resonance_mode:
                    # True finite-difference future velocity lead along the curved 5-frame wave!
                    du_l = u_l[:, 4:5] - u_l[:, 0:1]
                    du_r = u_r[:, 4:5] - u_r[:, 0:1]
                    xl = (xl + self.piston_vel_lead * du_l * wl_p).clamp(self.piston_x_min, 1.04)
                    xr = (xr + (self.piston_vel_lead + 0.04) * du_r * wl_p).clamp(
                        self.piston_x_min + self.piston_r_x_offset, 1.08
                    )
                else:
                    xl = (xl + self.piston_vel_lead * (ap_ll - ap_le) * wl_p).clamp(self.piston_x_min, 1.04)
                    xr = (xr + self.piston_vel_lead * (ap_rl - ap_re) * wl_p).clamp(
                        self.piston_x_min + self.piston_r_x_offset, 1.08
                    )

            lat_l = we_p * a[:, 6:7] + wl_p * a[:, 9:10]
            lat_r = we_p * a[:, 12:13] + wl_p * a[:, 15:16]
            yl = self.piston_lat_center + lat_l * self.piston_lat_half
            yr = -self.piston_lat_center - lat_r * self.piston_lat_half
            if self.resonance_mode and self.res_lat_converge != 0.0:
                yl = yl - self.res_lat_converge * u_l
                yr = yr + self.res_lat_converge * u_r

            za_l = we_p * a[:, 7:8] + wl_p * a[:, 10:11]
            za_r = we_p * a[:, 13:14] + wl_p * a[:, 16:17]
            z_aim_stand = (self.piston_z_base + (opp_z - 0.58).clamp(-0.06, 0.10) * 0.60).clamp(self.piston_z_min_stand + 0.03, 0.27)
            z_stand_l = (z_aim_stand + za_l * self.piston_z_scale).clamp(self.piston_z_min_stand, 0.30)
            z_stand_r = (z_aim_stand + za_r * self.piston_z_scale).clamp(self.piston_z_min_stand, 0.30)
            z_crawl_l = (0.04 + za_l * 0.11).clamp(-0.07, 0.16)
            z_crawl_r = (0.04 + za_r * 0.11).clamp(-0.07, 0.16)
            zl = dz_pelv + (1.0 - is_crawl) * z_stand_l + is_crawl * z_crawl_l
            zr = dz_pelv + (1.0 - is_crawl) * z_stand_r + is_crawl * z_crawl_r

            p1 = torch.stack((dx_all + xl * ux + yl * lx, dy_all + xl * uy + yl * ly, zl), dim=-1)
            p2 = torch.stack((dx_all + xr * ux + yr * lx, dy_all + xr * uy + yr * ly, zr), dim=-1)

            la_off = a[:, 17:19] * self.ankle_xy_scale
            ra_off = a[:, 19:21] * self.ankle_xy_scale
            ankle_z_lift = ((-dz_pelv).clamp_min(0.0) * self.ankle_lift_gain).expand(B, 5)
            la_fx = (la_off[:, 0:1] - self.foot_stagger_bias) * ux + (la_off[:, 1:2] + 0.04) * lx
            la_fy = (la_off[:, 0:1] - self.foot_stagger_bias) * uy + (la_off[:, 1:2] + 0.04) * ly
            ra_fx = (ra_off[:, 0:1] + self.foot_stagger_bias) * ux + (ra_off[:, 1:2] - 0.04) * lx
            ra_fy = (ra_off[:, 0:1] + self.foot_stagger_bias) * uy + (ra_off[:, 1:2] - 0.04) * ly
            p3 = pos_base[:, :, 3, :] + torch.stack((dx_all + la_fx.expand(B, 5), dy_all + la_fy.expand(B, 5), ankle_z_lift), dim=-1)
            p4 = pos_base[:, :, 4, :] + torch.stack((dx_all + ra_fx.expand(B, 5), dy_all + ra_fy.expand(B, 5), ankle_z_lift), dim=-1)

            pos_h = torch.stack((p0, p1, p2, p3, p4), dim=2)

            b_r6 = torch.cat((b_rot_h[..., :, 0], b_rot_h[..., :, 2]), dim=-1)
            r_r6 = torch.cat((ref_rot[..., :, 0], ref_rot[..., :, 2]), dim=-1)
            mix_r6 = (1.0 - w_pt) * b_r6 + w_pt * r_r6
            z_up_f = torch.full_like(ux, 0.14)
            one_f = torch.ones_like(ux)
            fist_r6 = torch.cat((ux, uy, z_up_f, -0.14 * ux, -0.14 * uy, one_f), dim=-1).unsqueeze(1).expand(B, 5, 6)
            all_r6 = torch.stack((mix_r6[:, :, 0, :], fist_r6, fist_r6, mix_r6[:, :, 3, :], mix_r6[:, :, 4, :]), dim=2)
            rot_h = project_xz(all_r6.reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)

            return heading_to_c225_pure(R_h2p, pos_h, rot_h)

        # Amplified yaw twist + athletic pitch + coordinated body-sway roll!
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
        if self.wrist_ref_floor > 0.0:
            wf = self.wrist_ref_floor
            w_mask = torch.tensor([0.0, wf, wf, 0.0, 0.0], device=obs.device, dtype=obs.dtype).view(1, 1, 5, 1)
            w_pt = w_mask + (1.0 - w_mask) * w_pt
        pos_h = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos
        b_r6 = torch.cat((b_rot_h[..., :, 0], b_rot_h[..., :, 2]), dim=-1)
        r_r6 = torch.cat((ref_rot[..., :, 0], ref_rot[..., :, 2]), dim=-1)
        mix_r6 = (1.0 - w_pt) * b_r6 + w_pt * r_r6
        rot_h = project_xz(mix_r6.reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)

        dts_b = self.dts.view(1, 5, 1)
        v_fwd = a[:, 0:1] * 2.2 + 0.55
        v_lat = a[:, 1:2] * 1.15
        # Deep-squat pelvis bias: easily drops pelvis to 0.39..0.48 m while safely adjustable!
        dz_pelv = a[:, 2:3] * 0.24 + self.pelvis_bias

        dx_all = (v_fwd.unsqueeze(1) * dts_b) * ux.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * lx.unsqueeze(1)
        dy_all = (v_fwd.unsqueeze(1) * dts_b) * uy.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * ly.unsqueeze(1)

        # Tight body-hugging short-amplitude wrist trajectory
        we = self.w_early.view(1, 5, 1)
        wl = self.w_late.view(1, 5, 1)
        s_e = torch.tensor(
            [self.wrist_fwd_scale * 0.852, self.wrist_lat_scale, self.wrist_z_scale * 0.905],
            device=obs.device,
            dtype=obs.dtype,
        )
        s_l = torch.tensor(
            [self.wrist_fwd_scale, self.wrist_lat_scale, self.wrist_z_scale],
            device=obs.device,
            dtype=obs.dtype,
        )
        dl_e = a[:, 5:8].unsqueeze(1) * s_e
        dl_l = a[:, 8:11].unsqueeze(1) * s_l
        dr_e = a[:, 11:14].unsqueeze(1) * s_e
        dr_l = a[:, 14:17].unsqueeze(1) * s_l
        dl = we * dl_e + wl * dl_l
        dr = we * dr_e + wl * dr_l
        if self.wrist_fwd_bias != 0.0:
            fb = torch.tensor([self.wrist_fwd_bias, 0.0, 0.0], device=obs.device, dtype=obs.dtype)
            dl = dl + fb
            dr = dr + fb

        # Compact deep-squat ankle positioning + true knee-flexion ankle_z lift in pelvis frame!
        # Lifting target ankle_z upward relative to upright neutral_pos0 (-0.68m) commands deep knee bend!
        la_off = a[:, 17:19] * self.ankle_xy_scale
        ra_off = a[:, 19:21] * self.ankle_xy_scale
        z0 = torch.zeros_like(dx_all[..., 0])
        ankle_z_lift = ((-dz_pelv).clamp_min(0.0) * self.ankle_lift_gain).expand(-1, 5)
        dp_pelv = torch.stack((z0, z0, dz_pelv.expand(-1, 5)), dim=-1)
        dp_lw = torch.stack(
            (
                dl[..., 0] * ux + dl[..., 1] * lx,
                dl[..., 0] * uy + dl[..., 1] * ly,
                dl[..., 2] + dz_pelv * 0.65,
            ),
            dim=-1,
        )
        dp_rw = torch.stack(
            (
                dr[..., 0] * ux + dr[..., 1] * lx,
                dr[..., 0] * uy + dr[..., 1] * ly,
                dr[..., 2] + dz_pelv * 0.65,
            ),
            dim=-1,
        )
        dp_la = torch.stack(
            (
                (la_off[:, 0:1] * ux + (la_off[:, 1:2] + 0.02) * lx).expand(-1, 5),
                (la_off[:, 0:1] * uy + (la_off[:, 1:2] + 0.02) * ly).expand(-1, 5),
                ankle_z_lift,
            ),
            dim=-1,
        )
        dp_ra = torch.stack(
            (
                (ra_off[:, 0:1] * ux + (ra_off[:, 1:2] - 0.02) * lx).expand(-1, 5),
                (ra_off[:, 0:1] * uy + (ra_off[:, 1:2] - 0.02) * ly).expand(-1, 5),
                ankle_z_lift,
            ),
            dim=-1,
        )
        base_shift = torch.stack((dx_all, dy_all, torch.zeros_like(dx_all)), dim=-1)
        pt_shift = torch.stack((dp_pelv, dp_lw, dp_rw, dp_la, dp_ra), dim=2)
        pos_h = pos_h + base_shift + pt_shift

        return heading_to_c225_pure(R_h2p, pos_h, rot_h)

    def _extract_features(self, obs: torch.Tensor):
        if self.clock_freqs == (2.0, 3.0, 4.0):
            return extract_v5_features(obs)
        info = extract_combat_heading_features(obs)
        t_rem = obs[:, 1095:1096]
        f1, f2, f3 = self.clock_freqs
        w1 = 2.0 * math.pi * f1 * t_rem
        w2 = 2.0 * math.pi * f2 * t_rem
        w3 = 2.0 * math.pi * f3 * t_rem
        has_t = (t_rem.abs() > 1e-4).to(obs.dtype)
        clock = torch.cat(
            (
                torch.sin(w1), torch.cos(w1),
                torch.sin(w2), torch.cos(w2),
                torch.sin(w3), torch.cos(w3),
            ),
            dim=-1,
        ) * has_t
        info["feat"] = torch.cat((info["feat"], clock), dim=-1)
        info["clock"] = clock
        return info

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        info = self._extract_features(obs)
        mean = self.actor_net(info["feat"])
        return self._compose_c225(obs, mean, info)

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        info = self._extract_features(obs)
        feat = info["feat"]
        mean = self.actor_net(feat)
        val = self.critic_net(feat).squeeze(-1)
        std = self.log_std.exp().clamp(0.05, 0.70)
        raw_act = mean if deterministic else (mean + std * torch.randn_like(mean))
        logp = -0.5 * (((raw_act - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        c225 = self._compose_c225(obs, raw_act, info)
        return c225, raw_act, logp, val, feat

    def evaluate_actions(self, feat: torch.Tensor, raw_act: torch.Tensor):
        mean = self.actor_net(feat)
        val = self.critic_net(feat).squeeze(-1)
        std = self.log_std.exp().clamp(0.05, 0.70)
        logp = -0.5 * (((raw_act - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val


def load_v9_policy(ckpt_path: Path, device: str = "cpu") -> FastPunchV9DeepSquatPolicy:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_pol = load_policy(Path(ck["base_checkpoint"])).to(device).eval()
    pol = FastPunchV9DeepSquatPolicy(
        base_pol,
        ck["neutral_c225"].to(device),
        pelvis_bias=float(ck.get("pelvis_bias", -0.20)),
        wrist_lat_scale=float(ck.get("wrist_lat_scale", 0.18)),
        ankle_lift_gain=float(ck.get("ankle_lift_gain", 0.0)),
        wrist_fwd_scale=float(ck.get("wrist_fwd_scale", 0.54)),
        wrist_z_scale=float(ck.get("wrist_z_scale", 0.42)),
        wrist_fwd_bias=float(ck.get("wrist_fwd_bias", 0.0)),
        wrist_ref_floor=float(ck.get("wrist_ref_floor", 0.0)),
        ankle_xy_scale=float(ck.get("ankle_xy_scale", 0.18)),
        piston_box_mode=bool(ck.get("piston_box_mode", False)),
        piston_x_min=float(ck.get("piston_x_min", 0.27)),
        piston_x_max=float(ck.get("piston_x_max", 0.63)),
        piston_lat_center=float(ck.get("piston_lat_center", 0.085)),
        piston_lat_half=float(ck.get("piston_lat_half", 0.040)),
        piston_z_base=float(ck.get("piston_z_base", 0.19)),
        piston_z_scale=float(ck.get("piston_z_scale", 0.055)),
        dyaw_scale=float(ck.get("dyaw_scale", 0.20)),
        dpitch_center=float(ck.get("dpitch_center", 0.30)),
        dpitch_scale=float(ck.get("dpitch_scale", 0.12)),
        droll_scale=float(ck.get("droll_scale", 0.06)),
        dz_scale=float(ck.get("dz_scale", 0.08)),
        foot_stagger_bias=float(ck.get("foot_stagger_bias", 0.10)),
        v_fwd_scale=float(ck.get("v_fwd_scale", 1.40)),
        v_fwd_bias=float(ck.get("v_fwd_bias", 0.32)),
        v_lat_scale=float(ck.get("v_lat_scale", 0.60)),
        body_ref_floor=float(ck.get("body_ref_floor", 0.60)),
        piston_r_x_offset=float(ck.get("piston_r_x_offset", 0.0)),
        piston_z_min_stand=float(ck.get("piston_z_min_stand", 0.09)),
        crawl_drop_thresh=float(ck.get("crawl_drop_thresh", 0.50)),
        crawl_dz_drop=float(ck.get("crawl_dz_drop", 0.06)),
        clock_freqs=tuple(ck.get("clock_freqs", (2.0, 3.0, 4.0))),
        piston_snap_gain=float(ck.get("piston_snap_gain", 2.0)),
        piston_vel_lead=float(ck.get("piston_vel_lead", 0.0)),
        piston_yaw_couple=float(ck.get("piston_yaw_couple", 0.0)),
        resonance_mode=bool(ck.get("resonance_mode", False)),
        res_freq_hz=float(ck.get("res_freq_hz", 3.85)),
        res_crawl_freq_hz=float(ck.get("res_crawl_freq_hz", 2.7)),
        res_sharp=float(ck.get("res_sharp", 3.0)),
        res_bias=float(ck.get("res_bias", 0.20)),
        res_asym=float(ck.get("res_asym", 0.20)),
        res_amp_bias=float(ck.get("res_amp_bias", 1.2)),
        res_r_yaw_mult=float(ck.get("res_r_yaw_mult", 1.20)),
        res_r_x_extra=float(ck.get("res_r_x_extra", 0.045)),
        res_lead_gain=float(ck.get("res_lead_gain", 0.0)),
        res_range_cut=float(ck.get("res_range_cut", 1.05)),
        res_recoil_damp=float(ck.get("res_recoil_damp", 1.0)),
        res_yaw_delay=float(ck.get("res_yaw_delay", 0.0)),
        res_surge_x=float(ck.get("res_surge_x", 0.0)),
        res_surge_pitch=float(ck.get("res_surge_pitch", 0.0)),
        res_lat_converge=float(ck.get("res_lat_converge", 0.0)),
        res_x_clip_max=float(ck.get("res_x_clip_max", 1.06)),
    ).to(device)
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--warmstart-v8", type=Path, default=None)
    ap.add_argument("--warmstart-v9", type=Path, default=None)
    ap.add_argument("--self-play-ckpt", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=320)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--episode-steps", type=int, default=750)
    ap.add_argument("--close-spawn-prob", type=float, default=0.30)
    ap.add_argument("--crawler-envs", type=int, default=32)
    ap.add_argument("--pelvis-bias", type=float, default=-0.20)
    ap.add_argument("--wrist-lat-scale", type=float, default=0.18)
    ap.add_argument("--ankle-lift-gain", type=float, default=0.0)
    ap.add_argument("--squat-hit-w", type=float, default=0.0)
    ap.add_argument("--target-ph-lo", type=float, default=0.39)
    ap.add_argument("--target-ph-hi", type=float, default=0.48)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--init-std", type=float, default=0.28)
    ap.add_argument("--hit-w", type=float, default=34.0)
    ap.add_argument("--pt-w", type=float, default=20.0)
    ap.add_argument("--alt-w", type=float, default=68.0)
    ap.add_argument("--balance-w", type=float, default=28.0)
    ap.add_argument("--compact-hit-w", type=float, default=26.0)
    ap.add_argument("--heavy-dmg-w", type=float, default=18.0)
    ap.add_argument("--crawler-back-hit-w", type=float, default=55.0)
    ap.add_argument("--hit-recv-w", type=float, default=-16.0)
    ap.add_argument("--bridge-w", type=float, default=4.2)
    ap.add_argument("--dist-lock-w", type=float, default=3.2)
    ap.add_argument("--squat-w", type=float, default=4.2)
    ap.add_argument("--tight-w", type=float, default=4.8)
    ap.add_argument("--sway-w", type=float, default=3.0)
    ap.add_argument("--ko-win-w", type=float, default=100.0)
    ap.add_argument("--ko-loss-w", type=float, default=-300.0)
    ap.add_argument("--seed", type=int, default=99001)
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
    policy = FastPunchV9DeepSquatPolicy(
        base_pol,
        neutral,
        init_std=args.init_std,
        pelvis_bias=args.pelvis_bias,
        wrist_lat_scale=args.wrist_lat_scale,
        ankle_lift_gain=args.ankle_lift_gain,
    ).to(device)
    if args.warmstart_v9 is not None and args.warmstart_v9.is_file():
        ck = torch.load(args.warmstart_v9, map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            policy.log_std.fill_(math.log(args.init_std))
        print(f"Warm-started Wave 9 from v9 checkpoint {args.warmstart_v9}", flush=True)
    elif args.warmstart_v8 is not None and args.warmstart_v8.is_file():
        ck = torch.load(args.warmstart_v8, map_location=device, weights_only=False)
        policy.load_v8_warmstart(ck["state_dict"], init_std=args.init_std)
        print(f"Warm-started Wave 9 Deep-Squat Policy from Wave 8 {args.warmstart_v8}", flush=True)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, eps=1e-5)

    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()
    opp_t32 = load_policy(T32_CKPT).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_CKPT).to(device).eval()
    opp_sw = load_policy(SWEEP_V3_CKPT).to(device).eval()
    opp_sp = None
    if args.self_play_ckpt is not None and args.self_play_ckpt.is_file():
        raw_sp = torch.load(args.self_play_ckpt, map_location="cpu", weights_only=False)
        if raw_sp.get("format") == "fast_punch_v9_deepsquat_v1":
            opp_sp = load_v9_policy(args.self_play_ckpt, device)
        else:
            opp_sp = load_v5_policy(args.self_play_ckpt, device)

    N = args.num_envs
    n_cr = max(16, min(44, args.crawler_envs))
    n_stand = 16
    n_v2 = 30
    n_t32 = 20
    n_rem = N - (n_stand + n_v2 + n_t32 + n_cr)
    if opp_sp is not None and n_rem >= 16:
        n_sw = n_rem // 2
        n_sp = n_rem - n_sw
    else:
        n_sw = n_rem
        n_sp = 0
    s_stand = (0, n_stand)
    s_v2 = (s_stand[1], s_stand[1] + n_v2)
    s_t32 = (s_v2[1], s_v2[1] + n_t32)
    s_cr = (s_t32[1], s_t32[1] + n_cr)
    s_sw = (s_cr[1], s_cr[1] + n_sw)
    s_sp = (s_sw[1], N)
    print(
        f"Wave 9 Roster (N={N}): Standing={n_stand}, V2_96={n_v2}, T32={n_t32}, "
        f"Crawler_4A={n_cr}, Sweep_v3={n_sw}, SelfPlay={n_sp} | "
        f"DeepSquat target ph=[{args.target_ph_lo:.2f},{args.target_ph_hi:.2f}]m latScale={args.wrist_lat_scale:.2f}m",
        flush=True,
    )

    rt = BASE / f".rt_v9_{os.getpid()}"
    env = mujoco_env.MujocoSandbagEnv(assets, paths, N, device, rt, args.seed, standing_reference=None)
    env.max_episode_length = args.episode_steps

    ep_step = torch.zeros(N, dtype=torch.float32, device=device)
    clock_drop_mask = torch.ones(N, dtype=torch.float32, device=device)
    ep_start_offset = torch.zeros(N, dtype=torch.float32, device=device)
    orig_reset_env = env._reset

    def curr_reset(ids):
        orig_reset_env(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        ep_start_offset[ids] = torch.rand(len(ids), device=device) * 40.0
        clock_drop_mask[ids] = (torch.rand(len(ids), device=device) >= 0.15).float()
        if args.close_spawn_prob <= 0.0:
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
        td = 0.48 + 0.34 * torch.rand((len(cids), 1), device=device)
        qpos[cids, qi0 : qi0 + 2] = mid - 0.5 * td * u
        qpos[cids, qi1 : qi1 + 2] = mid + 0.5 * td * u

    env._reset = curr_reset

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    last_hit_hand = torch.full((N,), -1, dtype=torch.long, device=device)
    time_since_any = torch.full((N,), 10.0, device=device)
    time_since_hand = torch.full((N, 2), 10.0, device=device)
    ep_l_hits = torch.zeros(N, device=device)
    ep_r_hits = torch.zeros(N, device=device)

    def obs_sub():
        orig_sub()
        observer.observe()

    def obs_res(ids):
        orig_res(ids)
        observer.reset(ids)
        last_hit_hand[ids] = -1
        time_since_any[ids] = 10.0
        time_since_hand[ids] = 10.0
        ep_l_hits[ids] = 0.0
        ep_r_hits[ids] = 0.0

    env.physics.substep = obs_sub
    env.physics.reset = obs_res

    point_ids = [BODY_NAMES.index(n) for n in POINTS]
    torso_id = BODY_NAMES.index("torso_link")
    lelb_id = BODY_NAMES.index("left_elbow_link")
    relb_id = BODY_NAMES.index("right_elbow_link")
    floor_h = float(env.physics.floor_height)

    head_local_off = torch.tensor([0.02, 0.0, 0.38], device=device, dtype=torch.float32)
    chest_local_off = torch.tensor([0.04, 0.0, 0.10], device=device, dtype=torch.float32)
    back_torso_off = torch.tensor([-0.08, 0.0, 0.06], device=device, dtype=torch.float32)
    back_pelvis_off = torch.tensor([-0.06, 0.0, 0.05], device=device, dtype=torch.float32)

    obs = env.reset()
    H = args.horizon
    metrics_path = args.output / "metrics.jsonl"

    buf_feat = torch.zeros((H, N, policy.FEAT_DIM), device=device)
    buf_act = torch.zeros((H, N, policy.ACT_DIM), device=device)
    buf_logp = torch.zeros((H, N), device=device)
    buf_val = torch.zeros((H, N), device=device)
    buf_rew = torch.zeros((H, N), device=device)
    buf_done = torch.zeros((H, N), device=device)
    prev_raw_act = torch.zeros((N, policy.ACT_DIM), device=device)

    try:
        for it in range(1, args.updates + 1):
            cur_lr = args.lr * (1.0 - 0.75 * (it - 1) / max(1, args.updates))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            it_hits = it_opp_hits = it_l_hits = it_r_hits = it_pt_hits = it_alt_hits = it_chit = it_cr_hits = it_oko = it_sko = 0
            it_sum_d = it_sum_ph = it_sum_hz = it_sum_sep = it_sum_wlat = it_sum_tight = it_sum_sway = it_sum_imp = it_sum_rew = 0.0
            it_squat_frames = it_sprawl_frames = 0

            with torch.no_grad():
                for step in range(H):
                    observer.begin_control_step()
                    for buf in env.continuous_time_buffers.values():
                        buf.zero_()

                    oa = obs["robot_A"]["task_policy"].clone()
                    ob = obs["robot_B"]["task_policy"]
                    t_rem = (60.0 - ep_start_offset - ep_step * DT).clamp(0.0, 60.0) * clock_drop_mask
                    oa[:, 1095] = t_rem

                    c225_a, raw_a, logp_a, val_a, feat_a = policy.act_and_value(oa, deterministic=False)

                    act_b = torch.empty((N, 225), device=device, dtype=ob.dtype)
                    act_b[s_stand[0] : s_stand[1]] = neutral
                    act_b[s_v2[0] : s_v2[1]] = opp_v2(ob[s_v2[0] : s_v2[1]])
                    act_b[s_t32[0] : s_t32[1]] = opp_t32(ob[s_t32[0] : s_t32[1]])
                    act_b[s_cr[0] : s_cr[1]] = opp_cr(ob[s_cr[0] : s_cr[1]])
                    if n_sw > 0:
                        act_b[s_sw[0] : s_sw[1]] = opp_sw(ob[s_sw[0] : s_sw[1]])
                    if n_sp > 0 and opp_sp is not None:
                        ob_sp = ob[s_sp[0] : s_sp[1]].clone()
                        ob_sp[:, 1095] = t_rem[s_sp[0] : s_sp[1]]
                        act_b[s_sp[0] : s_sp[1]] = opp_sp(ob_sp)

                    obs, _, done, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                    ep_step.add_(1.0)
                    max_f, imp = observer.finish_control_step()
                    invalid = infos["invalid_envs"]
                    valid = ~invalid

                    counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                    hand_h = torch.as_tensor(observer.official.hand_hits.copy(), device=device)
                    counts[invalid] = 0.0
                    hand_h[invalid] = 0.0
                    ko_a = infos["robot_A"]["terminated"] & valid
                    ko_b = infos["robot_B"]["terminated"] & valid

                    # 3D Body kinematics
                    ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
                    ep, ev = ed.body_pos_w[:, point_ids], ed.body_lin_vel_w[:, point_ids]
                    etp, etv, etq = ed.body_pos_w[:, torso_id], ed.body_lin_vel_w[:, torso_id], ed.body_quat_w[:, torso_id]
                    etav = ed.body_ang_vel_w[:, torso_id]
                    lelb_w, relb_w = ed.body_pos_w[:, lelb_id], ed.body_pos_w[:, relb_id]
                    op, ov = od.body_pos_w[:, point_ids], od.body_lin_vel_w[:, point_ids]
                    otp, oq = od.body_pos_w[:, torso_id], od.body_quat_w[:, torso_id]
                    opq = od.body_quat_w[:, point_ids[0]]

                    eph = ep[:, 0, 2] - floor_h
                    eth = etp[:, 2] - floor_h
                    efh = ep[:, 3:5, 2] - floor_h
                    oph = op[:, 0, 2] - floor_h
                    oth = otp[:, 2] - floor_h

                    erot = matrix(ed.body_quat_w[:, point_ids[0]])
                    efwd = erot[:, :2, 0] / erot[:, :2, 0].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    eleft = torch.stack((-efwd[:, 1], efwd[:, 0]), dim=-1)
                    etrot = matrix(etq)
                    etuz = etrot[:, 2, 2].clamp(-1.0, 1.0)
                    otrot = matrix(oq)
                    oprot = matrix(opq)
                    ouz = otrot[:, 2, 2].clamp(-1.0, 1.0)

                    head_w = etp + torch.matmul(etrot, head_local_off)
                    head_z = head_w[:, 2] - floor_h
                    torso_tilt_fwd = (etrot[:, :2, 2] * efwd).sum(-1)
                    torso_pitch_deg = torch.rad2deg(torch.asin(torso_tilt_fwd.clamp(-0.99, 0.99)))

                    opp_chest_w = otp + torch.matmul(otrot, chest_local_off)
                    opp_crawler_b = (oph < 0.56) | (oth < 0.65) | (ouz < 0.68)
                    opp_crawler = opp_crawler_b.float()

                    # Dorsal BACK target on crawling/diving opponent
                    opp_back_torso = otp + torch.matmul(otrot, back_torso_off)
                    opp_back_pelvis = op[:, 0] + torch.matmul(oprot, back_pelvis_off)
                    horiz = ((0.60 - ouz) / 0.35).clamp(0.0, 1.0)
                    opp_back_torso = opp_back_torso + torch.stack(
                        (torch.zeros_like(horiz), torch.zeros_like(horiz), 0.06 * horiz), dim=-1
                    )
                    opp_back_pelvis = opp_back_pelvis + torch.stack(
                        (torch.zeros_like(horiz), torch.zeros_like(horiz), 0.05 * horiz), dim=-1
                    )

                    ego_low = env.metrics["robot_A"]["fallen"] & valid
                    opp_low = env.metrics["robot_B"]["fallen"] & valid
                    # Safe deep squat allows pelvis down to 0.36m; sprawling triggers only on floor contact or < 0.33m!
                    sprawling = (max_f[:, 6] >= 12.0) | (eph < 0.33) | (eth < 0.38) | (etuz < 0.45)
                    safe = (~sprawling) & (~ego_low) & valid

                    to_opp = op[:, 0, :2] - ep[:, 0, :2]
                    dxy = to_opp.norm(dim=-1).clamp_min(1e-6)
                    dir_opp = to_opp / dxy[:, None]
                    lat_opp = torch.stack((-dir_opp[:, 1], dir_opp[:, 0]), dim=-1)
                    cos_face = (efwd * dir_opp).sum(-1)
                    face_sc = ((cos_face + 0.1) / 1.1).clamp(0.0, 1.0)

                    # ===== 1. Tight Body-Hugging Wrist & Elbow Geometry (贴紧身体两侧小幅度出拳) =====
                    lw_p = ep[:, 1] - ep[:, 0]
                    rw_p = ep[:, 2] - ep[:, 0]
                    lw_fwd = (lw_p[:, :2] * efwd).sum(-1)
                    rw_fwd = (rw_p[:, :2] * efwd).sum(-1)
                    lw_lat_s = (lw_p[:, :2] * eleft).sum(-1)    # + = left side of body
                    rw_lat_s = -(rw_p[:, :2] * eleft).sum(-1)   # + = right side of body

                    lelb_lat_s = ((lelb_w[:, :2] - ep[:, 0, :2]) * eleft).sum(-1)
                    relb_lat_s = -((relb_w[:, :2] - ep[:, 0, :2]) * eleft).sum(-1)
                    lelb_fwd = ((lelb_w[:, :2] - ep[:, 0, :2]) * efwd).sum(-1)
                    relb_fwd = ((relb_w[:, :2] - ep[:, 0, :2]) * efwd).sum(-1)

                    # Strict body-hugging corridor:
                    # Wrists: lat_s in [0.05, 0.24] m, fwd in [0.06, 0.48] m
                    # Elbows: lat_s in [0.07, 0.23] m, fwd >= -0.05 m
                    swing_l = (
                        (lw_lat_s - 0.24).clamp_min(0.0) * 2.4
                        + (0.04 - lw_lat_s).clamp_min(0.0) * 1.0
                        + (lelb_lat_s - 0.23).clamp_min(0.0) * 2.2
                        + (0.06 - lw_fwd).clamp_min(0.0) * 1.8
                        + (-0.05 - lelb_fwd).clamp_min(0.0) * 1.4
                        + (lw_fwd - 0.50).clamp_min(0.0) * 1.0
                    )
                    swing_r = (
                        (rw_lat_s - 0.24).clamp_min(0.0) * 2.4
                        + (0.04 - rw_lat_s).clamp_min(0.0) * 1.0
                        + (relb_lat_s - 0.23).clamp_min(0.0) * 2.2
                        + (0.06 - rw_fwd).clamp_min(0.0) * 1.8
                        + (-0.05 - relb_fwd).clamp_min(0.0) * 1.4
                        + (rw_fwd - 0.50).clamp_min(0.0) * 1.0
                    )
                    tight_l = torch.exp(-((swing_l / 0.14) ** 2))
                    tight_r = torch.exp(-((swing_r / 0.14) ** 2))
                    both_tight_b = (lw_lat_s.abs() <= 0.26) & (rw_lat_s.abs() <= 0.26) & (lelb_lat_s.abs() <= 0.26) & (relb_lat_s.abs() <= 0.26)
                    r_tight = args.tight_w * (0.9 * (tight_l + tight_r) - 1.6 * (swing_l + swing_r)) * safe.float()

                    # ===== 2. Official Scoring Events (Fast Alt + Compact-Hit Jackpot + High-Damage Impulse!) =====
                    time_since_any.add_(DT)
                    time_since_hand.add_(DT)
                    lh = (hand_h[:, 0, 0] > 0.5) & valid
                    rh = (hand_h[:, 0, 1] > 0.5) & valid
                    anyh = lh | rh

                    l_pt_imp = imp[:, 0] + imp[:, 2]
                    r_pt_imp = imp[:, 1] + imp[:, 3]
                    pt_h = (lh & (l_pt_imp > 0.05)).float() + (rh & (r_pt_imp > 0.05)).float()

                    # Faster alternating cadence window (0.65 s!) for ultra-rapid short-stroke barrage!
                    alt_h = (
                        (lh & (last_hit_hand == 1) & (time_since_any <= 0.65)).float()
                        + (rh & (last_hit_hand == 0) & (time_since_any <= 0.65)).float()
                        + (lh & rh).float()
                    )
                    under_l = (lh & (ep_l_hits <= ep_r_hits)).float()
                    under_r = (rh & (ep_r_hits <= ep_l_hits)).float()
                    balance_hit_bonus = args.balance_w * (under_l + under_r)

                    # Compact body-hugging hit jackpot: extra reward when scoring with tight tucked arm!
                    compact_hit = lh.float() * tight_l + rh.float() * tight_r
                    compact_hit_cnt = (lh & (tight_l > 0.45)).float() + (rh & (tight_r > 0.45)).float()

                    # High-Damage Impulse Bonus: rewards body-sway powered heavy impacts above 5.0 N*s!
                    heavy_dmg = (
                        lh.float() * ((l_pt_imp - 4.5).clamp(0.0, 9.0) / 6.0)
                        + rh.float() * ((r_pt_imp - 4.5).clamp(0.0, 9.0) / 6.0)
                    )

                    # Crawler Back-Attack Jackpot
                    opp_torso_fwd = otrot[:, :, 0]
                    l_back_side = (((ep[:, 1] - otp) * (-opp_torso_fwd)).sum(-1) > -0.02) | (ep[:, 1, 2] > otp[:, 2] + 0.02)
                    r_back_side = (((ep[:, 2] - otp) * (-opp_torso_fwd)).sum(-1) > -0.02) | (ep[:, 2, 2] > otp[:, 2] + 0.02)
                    crawler_back_h = (
                        (lh & opp_crawler_b & ((l_pt_imp > 0.05) | l_back_side)).float()
                        + (rh & opp_crawler_b & ((r_pt_imp > 0.05) | r_back_side)).float()
                    )

                    ep_l_hits += lh.float()
                    ep_r_hits += rh.float()
                    time_since_hand[:, 0] = torch.where(lh, torch.zeros_like(time_since_hand[:, 0]), time_since_hand[:, 0])
                    time_since_hand[:, 1] = torch.where(rh, torch.zeros_like(time_since_hand[:, 1]), time_since_hand[:, 1])
                    time_since_any[:] = torch.where(anyh, torch.zeros_like(time_since_any), time_since_any)
                    last_hit_hand[:] = torch.where(lh & (~rh), torch.zeros_like(last_hit_hand), last_hit_hand)
                    last_hit_hand[:] = torch.where(rh & (~lh), torch.ones_like(last_hit_hand), last_hit_hand)
                    last_hit_hand[:] = torch.where(lh & rh, 1 - last_hit_hand.clamp(0, 1), last_hit_hand)

                    # ===== 3. Deep Squat Low-COG Stance (深蹲低重心 + 安全骨盆高度保护) =====
                    pocket_gate = torch.exp(-(((dxy - 0.72).clamp_min(0.0) / 0.45) ** 2))
                    asep = (ep[:, 3, :2] - ep[:, 4, :2]).norm(dim=-1)

                    # Pelvis height tightly held in deep squat [target_ph_lo, target_ph_hi] (e.g. 0.39..0.48 m)!
                    ph_too_low = (args.target_ph_lo - eph).clamp_min(0.0)
                    ph_too_high = (eph - args.target_ph_hi).clamp_min(0.0)
                    ph_err = 3.2 * ph_too_low + 1.8 * ph_too_high
                    deep_squat_h_sc = torch.exp(-((ph_err / 0.08) ** 2))
                    # Explicit KO safety floor below 0.36m & tall-standing penalty above 0.50m
                    ko_guard_pen = -12.0 * (0.36 - eph).clamp_min(0.0)
                    too_tall_pen = -5.5 * (eph - 0.50).clamp_min(0.0)

                    # Compact deep-squat stance width: ankle_sep in [0.24, 0.42] m (NO wide split!)
                    sep_too_narrow = (0.24 - asep).clamp_min(0.0)
                    sep_too_wide = (asep - 0.42).clamp_min(0.0)
                    squat_w_sc = torch.exp(-(((sep_too_narrow + 1.4 * sep_too_wide) / 0.11) ** 2))
                    wide_split_pen = -4.0 * (asep - 0.46).clamp_min(0.0)

                    # Balanced deep-squat torso (etuz >= 0.65, compact forward pitch 10°..26°, feet planted)
                    pitch_err = (10.0 - torso_pitch_deg).clamp_min(0.0) + (torso_pitch_deg - 26.0).clamp_min(0.0) * 1.4
                    pitch_sc = torch.exp(-((pitch_err / 9.0) ** 2))
                    torso_safe_sc = ((etuz - 0.58) / 0.18).clamp(0.0, 1.0)
                    foot_pen = (efh.max(dim=-1).values - 0.20).clamp_min(0.0) * 4.5

                    r_squat = args.squat_w * (
                        (0.65 + 0.35 * pocket_gate)
                        * (3.0 * deep_squat_h_sc + 1.8 * squat_w_sc + 0.8 * pitch_sc + 0.6 * torso_safe_sc * face_sc)
                        * safe.float()
                        + ko_guard_pen
                        + too_tall_pen
                        + wide_split_pen
                        - foot_pen
                    )
                    r_sprawl = -12.0 * sprawling.float() - 10.0 * ego_low.float()

                    # ===== 4. Stable Striking Distance Lock + Active Footwork =====
                    d_lo = 0.44 - 0.06 * opp_crawler
                    d_hi = 0.62 - 0.06 * opp_crawler
                    d_opt = 0.53 - 0.06 * opp_crawler

                    v_tow = (ev[:, 0, :2] * dir_opp).sum(-1)
                    v_opp_rad = (ov[:, 0, :2] * dir_opp).sum(-1)
                    too_far = (dxy - d_hi).clamp_min(0.0)
                    too_close = (d_lo - dxy).clamp_min(0.0)
                    dist_lock_sc = torch.exp(-(((too_far + 1.6 * too_close) / 0.12) ** 2))
                    in_sweet_pocket = ((dxy >= d_lo) & (dxy <= d_hi)).float()

                    need_close = (dxy > d_hi).float()
                    need_space = (dxy < d_lo).float()
                    dist_prog = (2.50 - (dxy - d_opt).abs()).clamp(0.0, 2.50) / 2.50
                    track_vel_sc = torch.exp(-(((v_tow - v_opp_rad) / 0.55) ** 2)) * in_sweet_pocket
                    far_pen = -2.8 * (dxy > 0.92).float()
                    clinch_pen = -3.2 * (0.36 - dxy).clamp_min(0.0) * (1.0 - 0.4 * opp_crawler)

                    r_dist_lock = (
                        args.dist_lock_w
                        * (
                            2.4 * dist_lock_sc * face_sc
                            + 1.3 * track_vel_sc
                            + 1.9 * need_close * v_tow.clamp(-0.4, 2.2)
                            + 1.6 * need_space * (-v_tow).clamp(-0.2, 1.4)
                            + 1.2 * dist_prog
                            + 0.8 * face_sc
                        )
                        * safe.float()
                        + far_pen
                        + clinch_pen
                    )

                    # ===== 5. High-Speed Compact Alternating Punches + Coordinated Body Sway & Rotation =====
                    # From deep squat, aim squarely at opponent pelvis (55%) & chest/torso (45%), or crawler dorsal back!
                    aim_stand = 0.55 * op[:, 0] + 0.45 * opp_chest_w
                    aim_crawl = 0.65 * opp_back_torso + 0.35 * opp_back_pelvis
                    aim_pos = (1.0 - opp_crawler.unsqueeze(-1)) * aim_stand + opp_crawler.unsqueeze(-1) * aim_crawl

                    lv_rel, rv_rel = ev[:, 1] - etv, ev[:, 2] - etv
                    dl_v, dr_v = aim_pos - ep[:, 1], aim_pos - ep[:, 2]
                    dl_d, dr_d = dl_v.norm(dim=-1).clamp_min(1e-6), dr_v.norm(dim=-1).clamp_min(1e-6)
                    v_aim_l = (lv_rel * (dl_v / dl_d[:, None])).sum(-1)
                    v_aim_r = (rv_rel * (dr_v / dr_d[:, None])).sum(-1)
                    vf_l = (lv_rel[:, :2] * efwd).sum(-1)
                    vf_r = (rv_rel[:, :2] * efwd).sum(-1)

                    anti_ph = torch.tanh((-vf_l * vf_r).clamp_min(0.0) / 1.6)
                    close_l = torch.exp(-(dl_d ** 2) / 0.22)
                    close_r = torch.exp(-(dr_d ** 2) / 0.22)

                    want_l = torch.where(
                        last_hit_hand == 1,
                        torch.full_like(dxy, 1.70),
                        torch.where(last_hit_hand == 0, torch.full_like(dxy, 0.65), torch.ones_like(dxy)),
                    ) * (time_since_hand[:, 0] >= 0.18).float()
                    want_r = torch.where(
                        last_hit_hand == 0,
                        torch.full_like(dxy, 1.70),
                        torch.where(last_hit_hand == 1, torch.full_like(dxy, 0.65), torch.ones_like(dxy)),
                    ) * (time_since_hand[:, 1] >= 0.18).float()

                    in_pock = (dxy < 0.98).float() * safe.float() * (cos_face > 0.35).float()

                    # Couple punch kinematics directly with tight tucked corridor (0.35 + 0.65 * tight)!
                    t_mult_l = 0.35 + 0.65 * tight_l
                    t_mult_r = 0.35 + 0.65 * tight_r
                    r_kin = in_pock * (
                        4.6 * (
                            want_l * t_mult_l * torch.tanh(v_aim_l.clamp_min(0.0) / 2.0) * (0.3 + 0.7 * close_l)
                            + want_r * t_mult_r * torch.tanh(v_aim_r.clamp_min(0.0) / 2.0) * (0.3 + 0.7 * close_r)
                        )
                        + 5.6 * anti_ph * (0.35 + 0.65 * torch.maximum(close_l, close_r))
                        + 1.1 * (close_l + close_r)
                    )

                    # Coordinated Body Sway & Torso Rotation Power (配合身体摆动打出高伤害!)
                    torso_yaw_vel = etav[:, 2]
                    pelv_yaw_vel = ed.body_ang_vel_w[:, point_ids[0], 2]
                    yaw_blend = 0.65 * torso_yaw_vel + 0.35 * pelv_yaw_vel
                    # Left punch -> clockwise torso twist (-yaw); Right punch -> CCW torso twist (+yaw)
                    rot_power = (
                        torch.tanh(v_aim_r.clamp_min(0.0) / 1.8) * torch.tanh(yaw_blend.clamp_min(0.0) / 2.2)
                        + torch.tanh(v_aim_l.clamp_min(0.0) / 1.8) * torch.tanh((-yaw_blend).clamp_min(0.0) / 2.2)
                    )
                    # Lateral torso sway relative to pelvis/heading synchronized with punch weight transfer!
                    v_torso_sway = ((etv[:, :2] - ev[:, 0, :2]) * eleft).sum(-1)
                    v_pelv_lat = (ev[:, 0, :2] * lat_opp).sum(-1)
                    # Left punch transfers weight slightly right (-eleft); Right punch transfers weight slightly left (+eleft)
                    sway_sync = (
                        torch.tanh(v_aim_l.clamp_min(0.0) / 1.8) * torch.tanh((-v_torso_sway).clamp_min(0.0) / 0.35)
                        + torch.tanh(v_aim_r.clamp_min(0.0) / 1.8) * torch.tanh((v_torso_sway).clamp_min(0.0) / 0.35)
                    )
                    # Active compact bob-and-weave sway energy in pocket (capped so it stays balanced!)
                    sway_spd = v_torso_sway.abs()
                    sway_active = torch.tanh(sway_spd / 0.30) * (1.0 - ((sway_spd - 0.90).clamp_min(0.0) / 0.5).clamp(0.0, 1.0))
                    # Anti-crawler flanking footwork
                    lat_evade_sc = torch.tanh(v_pelv_lat.abs() / 0.50) * (1.0 - ((v_pelv_lat.abs() - 1.30).clamp_min(0.0) / 0.6).clamp(0.0, 1.0))
                    anti_tangle_sc = opp_crawler * safe.float() * (
                        1.4 * lat_evade_sc + 1.5 * ((dxy >= 0.36) & (dxy <= 0.60)).float()
                    )

                    r_sway = args.sway_w * (
                        in_pock * (2.4 * rot_power + 1.8 * sway_sync + 0.9 * sway_active * deep_squat_h_sc)
                        + anti_tangle_sc
                    )

                    # Dense 200 Hz Pelvis & Torso Impulse Bridge (weighted by tight punch + crawler back mult!)
                    crawl_mult = 1.0 + 0.70 * opp_crawler
                    l_br = (1.30 * imp[:, 0] + 1.25 * imp[:, 2]).clamp(0.0, 5.5) / 5.0
                    r_br = (1.30 * imp[:, 1] + 1.25 * imp[:, 3]).clamp(0.0, 5.5) / 5.0
                    r_bridge = args.bridge_w * crawl_mult * safe.float() * (want_l * t_mult_l * l_br + want_r * t_mult_r * r_br)

                    r_opp_down = (1.6 * (1.0 - ouz).clamp(0.0, 1.0) * (dxy < 1.3).float() + 9.0 * (opp_low & safe).float()) * safe.float()
                    r_smooth = -0.010 * ((torch.tanh(raw_a) - torch.tanh(prev_raw_act)) ** 2).mean(dim=-1)
                    prev_raw_act = torch.where(done.bool().unsqueeze(-1), torch.zeros_like(raw_a), raw_a)

                    # Deep-squat hit jackpot: massive bonus when scoring while truly in deep squat (ph <= 0.50m)!
                    squat_hit_bonus = args.squat_hit_w * counts[:, 0] * deep_squat_h_sc * (0.4 + 0.6 * squat_w_sc)

                    rew = (
                        args.hit_w * counts[:, 0]
                        + squat_hit_bonus
                        + args.pt_w * pt_h
                        + args.alt_w * alt_h
                        + balance_hit_bonus
                        + args.compact_hit_w * compact_hit
                        + args.heavy_dmg_w * heavy_dmg
                        + args.crawler_back_hit_w * crawler_back_h
                        + args.hit_recv_w * counts[:, 1]
                        + args.ko_win_w * ko_b.float()
                        + args.ko_loss_w * ko_a.float()
                        + r_bridge
                        + DT * (r_squat + r_tight + r_dist_lock + r_kin + r_sway + r_sprawl + r_opp_down)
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
                    it_l_hits += int(lh.sum().item())
                    it_r_hits += int(rh.sum().item())
                    it_pt_hits += int(pt_h.sum().item())
                    it_alt_hits += int(alt_h.sum().item())
                    it_chit += int(compact_hit_cnt.sum().item())
                    it_cr_hits += int(crawler_back_h.sum().item())
                    it_oko += int(ko_b.sum().item())
                    it_sko += int(ko_a.sum().item())
                    it_sum_d += float(dxy[valid].mean().item())
                    it_sum_ph += float(eph[valid].mean().item())
                    it_sum_hz += float(head_z[valid].mean().item())
                    it_sum_sep += float(asep[valid].mean().item())
                    it_sum_wlat += float((0.5 * (lw_lat_s.abs() + rw_lat_s.abs()))[valid].mean().item())
                    it_sum_tight += float(both_tight_b[valid].float().mean().item())
                    it_sum_sway += float(torch.rad2deg(torso_yaw_vel.abs())[valid].mean().item())
                    it_sum_imp += float((l_pt_imp + r_pt_imp)[valid].mean().item())
                    it_sum_rew += float(rew[valid].mean().item())
                    it_squat_frames += int((safe & (eph >= 0.36) & (eph <= 0.52) & (asep <= 0.48)).sum().item())
                    it_sprawl_frames += int((sprawling & valid).sum().item())

                oa_n = obs["robot_A"]["task_policy"].clone()
                oa_n[:, 1095] = (60.0 - ep_start_offset - ep_step * DT).clamp(0.0, 60.0) * clock_drop_mask
                next_val = policy.critic_net(extract_v5_features(oa_n)["feat"]).squeeze(-1)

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

            flat_feat = buf_feat.reshape(H * N, policy.FEAT_DIM)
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
                "hits_L": it_l_hits,
                "hits_R": it_r_hits,
                "pt_hits": it_pt_hits,
                "alt_hits": it_alt_hits,
                "compact_hits": it_chit,
                "crawler_back_hits": it_cr_hits,
                "ko_win": it_oko,
                "ko_loss": it_sko,
                "dist_m": round(it_sum_d / H, 3),
                "pelvis_h": round(it_sum_ph / H, 3),
                "head_z": round(it_sum_hz / H, 3),
                "ankle_sep": round(it_sum_sep / H, 3),
                "deep_squat_ratio": round(it_squat_frames / (H * N), 3),
                "wrist_lat_m": round(it_sum_wlat / H, 3),
                "tight_ratio": round(it_sum_tight / H, 3),
                "sway_yaw_dps": round(it_sum_sway / H, 1),
                "pt_imp_ns": round(it_sum_imp / H, 4),
                "sprawl_ratio": round(it_sprawl_frames / (H * N), 4),
            }
            with metrics_path.open("a") as fp:
                fp.write(json.dumps(row) + "\n")

            if it == 1 or it % 10 == 0 or it == args.updates:
                print(
                    f"[v9 it={it:3d}/{args.updates}] rew={row['rew_mean']:+.3f} "
                    f"HIT={it_hits:3d}:{it_opp_hits:<2d} (L={it_l_hits:2d}/R={it_r_hits:2d} PT={it_pt_hits:3d} ALT={it_alt_hits:2d} CH={it_chit:2d} CB={it_cr_hits:2d}) "
                    f"KO={it_oko:2d}:{it_sko:<2d} | ph={row['pelvis_h']:.2f}m sep={row['ankle_sep']:.2f}m sq={row['deep_squat_ratio']:.2f} "
                    f"wLat={row['wrist_lat_m']:.2f}m(t={row['tight_ratio']:.2f}) yaw={row['sway_yaw_dps']:4.0f}d/s imp={row['pt_imp_ns']:.2f} sp={row['sprawl_ratio']:.3f} ({row['elapsed_s']}s)",
                    flush=True,
                )

            if it % args.save_every == 0 or it == args.updates:
                torch.save(
                    {
                        "format": "fast_punch_v9_deepsquat_v1",
                        "wave": "v9_deepsquat_tightpunch_sway",
                        "iteration": it,
                        "base_checkpoint": str(args.base_ckpt),
                        "base_sha256": sha256(args.base_ckpt),
                        "pelvis_bias": args.pelvis_bias,
                        "wrist_lat_scale": args.wrist_lat_scale,
                        "ankle_lift_gain": args.ankle_lift_gain,
                        "neutral_c225": neutral.cpu(),
                        "state_dict": policy.state_dict(),
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        "metrics": row,
                    },
                    args.output / f"model_{it}.pt",
                )
    finally:
        shutil.rmtree(rt, ignore_errors=True)

    write_json(args.output / "v9-complete.json", {"status": "PASS", "updates": args.updates, "elapsed_s": round(time.monotonic() - t0, 1)})
    print(f"V9_COMPLETE updates={args.updates} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
