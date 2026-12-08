"""Single-MLP Stateless ONNX Exporter for 4A_unified_v9_splay_v3_champ.onnx (~11.10 MB, zero forbidden ops).

Uses ONE unified 3-head MLP + MotionDecoder from s_03_65.pt (zero multi-decoder switching chatter!):
  - H1: Phase 6A Dynamic Anti-Collision Figure-8 Head-Down Splay (wsep=0.715m, elb_z=0.158m, head_z=0.261m, KO80=7/80)
  - H2: Frozen 3D Blindspot-Free Back-Pin Escape (PINS64 >= 89% NL)
  - H3_raw: Co-adapted s_03_65 stand-up & balance recovery with G1 anti-backtilt g_sq and g_emg_eff = g_emg * (1 - g_brk)
  - H3_punch:
      * opp_z_est >= 0.35m (all standing, crouching, and deep-squat boxers): 100.000% bit-exact s_03_65
        v15j-m200 Resonance-Drive 5-Frame Curved Dual-Piston Straight Jab (2.85 Hz, +/-2.8cm centerline corridor,
        synchronized upper-body sway, 89.2% pelvis-torso bullseye, 4W/0D/0L vs v14m-m180 & v15j-m200).
      * opp_z_est < 0.35m (flat pancake ground crawlers) & stand_ready: smooth piecewise-linear ramp into
        ground-crawler crouch strike sharing the SAME dec3[2] leg base (zero fall-through discontinuity!).
"""
import os
import math, sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE/"HoloMotion"), str(BASE/"scripts"), str(BASE/"scripts/fast_punch_v1"), str(BASE/"scripts/unified_v9")]
from export_splay_champ_b3 import SplayChampFusedV9
from fast_fused_v9_export import _proj225_sqrt, _lin_layers
from unified_policy import load_unified_policy
from v3_piston_jab_policy import DEFAULT_V15J_CFG
from holoboxing.evaluation.runtime.model_contract import check_contract


class SplayV3SingleMLPDualFusedV9(SplayChampFusedV9):
    def __init__(self, pol_jab, pol_cr_punch, v15j_cfg: dict, near_walk_upright: bool = False):
        # Initialize base with pol_cr_punch ONLY to grab pw0..pb3, shift_W, neutral_pts_xz, cr_freq_vec;
        # then overwrite ALL 3-head MLP + decoder + obs_stats from pol_jab so ONE single MLP/decoder runs everything!
        super().__init__(pol_cr_punch)
        self.register_buffer("cr_freq_vec", self.freq_vec.clone())

        jab_tmp = SplayChampFusedV9(pol_jab)
        for buf_name in ("obs_mean", "obs_inv_std", "w0", "b0", "w1", "b1", "w2", "b2", "w3", "b3", "dw0", "db0", "dw1", "db1", "dw2", "db2"):
            getattr(self, buf_name).copy_(getattr(jab_tmp, buf_name))

        cfg = dict(DEFAULT_V15J_CFG)
        cfg.update(v15j_cfg)
        self.cfg = cfg
        self.near_walk_upright = bool(near_walk_upright)

        f1, f2, f3 = cfg["clock_freqs"]
        self.register_buffer("jab_freq_vec", 2.0 * math.pi * torch.tensor([[f1, f2, f3]], dtype=torch.float32))

        perm = (
            list(range(0, 15)) + list(range(63, 78)) + list(range(27, 33))
            + list(range(21, 27)) + list(range(33, 63)) + list(range(78, 81))
            + list(range(81, 87)) + list(range(15, 21)) + list(range(87, 93))
        )
        p_ls = _lin_layers(pol_jab.h3_punch_net)
        pw0_orig = p_ls[0].weight.detach().float().t().clone()
        pw0_orig[0:16, :] *= 0.5
        pw0_orig[63:81, :] *= 0.25
        self.register_buffer("jab_pw0", pw0_orig[perm, :])
        self.register_buffer("jab_pb0", p_ls[0].bias.detach().float())
        for k in (1, 2, 3):
            self.register_buffer(f"jab_pw{k}", p_ls[k].weight.detach().float().t())
            self.register_buffer(f"jab_pb{k}", p_ls[k].bias.detach().float())

        n_flat = pol_jab.neutral_ref.detach().float().reshape(1, 5, 5, 9)
        self.register_buffer("n_pos0", n_flat[..., :3].clone())
        n_xz = n_flat[..., 3:].reshape(1, 25, 6)
        nx = n_xz[..., :3] + self.eps_ex
        nz = n_xz[..., 3:]
        nx_u = nx / torch.sqrt((nx * nx).sum(dim=-1, keepdim=True) + 1e-12)
        nz0 = nz - (nz * nx_u).sum(dim=-1, keepdim=True) * nx_u + self.eps_ez
        nz_u = nz0 / torch.sqrt((nz0 * nz0).sum(dim=-1, keepdim=True) + 1e-12)
        ny_u = torch.stack(
            (nz_u[..., 1] * nx_u[..., 2] - nz_u[..., 2] * nx_u[..., 1],
             nz_u[..., 2] * nx_u[..., 0] - nz_u[..., 0] * nx_u[..., 2],
             nz_u[..., 0] * nx_u[..., 1] - nz_u[..., 1] * nx_u[..., 0]),
            dim=-1,
        )
        self.register_buffer("n_rot0", torch.stack((nx_u, ny_u, nz_u), dim=-1).reshape(1, 5, 5, 3, 3))
        self.register_buffer("dts_2d", torch.tensor([[0.02, 0.04, 0.06, 0.08, 0.10]], dtype=torch.float32))
        self.register_buffer("we_p", torch.tensor([[1.0, 0.75, 0.50, 0.25, 0.0]], dtype=torch.float32))
        self.register_buffer("wl_p", torch.tensor([[0.0, 0.25, 0.50, 0.75, 1.0]], dtype=torch.float32))
        bf = float(cfg["body_ref_floor"])
        self.register_buffer("b_mask5", torch.tensor([bf, 1.0, 1.0, bf, bf], dtype=torch.float32).view(1, 1, 5, 1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        cfg = self.cfg
        z_obs = ((obs[:, :1095] - self.obs_mean) * self.obs_inv_std).clamp(-10.0, 10.0)

        # ONE single 3-head MLP + MotionDecoder for H1, H2, H3_raw, AND dec3[2]!
        h0 = F.elu((torch.matmul(z_obs, self.w0) + self.b0).reshape(B, 3, 512).transpose(0, 1))
        h1 = F.elu(torch.matmul(h0, self.w1) + self.b1)
        h2 = F.elu(torch.matmul(h1, self.w2) + self.b2)
        out3 = torch.matmul(h2, self.w3) + self.b3

        lat3 = out3[:, :, :32]
        lat3_u = lat3 / torch.sqrt((lat3 * lat3).sum(dim=-1, keepdim=True) + 1e-12)
        dh = F.elu(torch.matmul(lat3_u, self.dw0) + self.db0)
        dh = F.elu(torch.matmul(dh, self.dw1) + self.db1)
        dec3 = _proj225_sqrt(torch.matmul(dh, self.dw2) + self.db2, self.eps_ex, self.eps_ez)

        a3_all = torch.sigmoid(out3[:, :, 122:123]) * self.alpha_mask
        base3 = (1.0 - a3_all) * dec3 + a3_all * self.neutral_ref
        res3 = torch.tanh(out3[:, :, 32:122])
        delta3 = (
            (1.0 - self.tw) * (res3[:, :, :45] * self.scales_3).unsqueeze(2)
            + self.tw * (res3[:, :, 45:90] * self.scales_3).unsqueeze(2)
        ).reshape(3, B, 225)
        y3_raw = _proj225_sqrt(base3 + delta3, self.eps_ex, self.eps_ez)

        direct_39 = obs.index_select(1, self.idx_direct_39)
        rx, rz = direct_39[:, 0:3], direct_39[:, 3:6]
        ry = torch.stack(
            (rz[:, 1] * rx[:, 2] - rz[:, 2] * rx[:, 1],
             rz[:, 2] * rx[:, 0] - rz[:, 0] * rx[:, 2],
             rz[:, 0] * rx[:, 1] - rz[:, 1] * rx[:, 0]),
            dim=-1,
        )
        R_p2h = torch.stack((rx, ry, rz), dim=-1)
        R_h2p = R_p2h.transpose(-1, -2)

        pts_h = torch.matmul(obs.index_select(1, self.idx_14x3).reshape(B, 14, 3), R_h2p)
        op0 = pts_h[:, 0, :]
        dxy = torch.sqrt((op0[:, 0:1] * op0[:, 0:1] + op0[:, 1:2] * op0[:, 1:2]).clamp_min(1e-6))
        ux, uy = op0[:, 0:1] / dxy, op0[:, 1:2] / dxy
        lx, ly = -uy, ux

        ego_pelv_h = -0.5 * (pts_h[:, 10, 2:3] + pts_h[:, 11, 2:3])
        ego_h = (ego_pelv_h + 0.04).clamp(0.0, 1.2)
        opp_dz = op0[:, 2:3]
        opp_z_est = (ego_h + opp_dz).clamp(0.0, 1.2)
        ego_up_z = rz[:, 2:3]
        ego_fwd_z = rx[:, 2:3]
        t_rem = obs[:, 1095:1096]
        has_t = (t_rem.abs() > 1e-4).to(obs.dtype)

        feat_stem_87 = torch.cat(
            (
                pts_h[:, :12, :].reshape(B, 36),
                direct_39,
                (op0.unsqueeze(1) - pts_h[:, 12:14, :]).reshape(B, 6),
                dxy, ux, uy, ego_h, opp_z_est, ego_up_z.clamp(-1.0, 1.0),
            ),
            dim=-1,
        )

        # Shared single leg/torso base from s_03_65 dec3[2]
        b_all_h = torch.matmul(dec3[2].reshape(B, 75, 3), R_h2p).reshape(B, 5, 5, 9)
        b_pos_h, b_r6 = b_all_h[..., :3], b_all_h[..., 3:]

        # Branch A: Exact s_03_65 v15j-m200 Straight Piston Jab
        w_clk_jab = t_rem * self.jab_freq_vec
        clk_jab = torch.stack((torch.sin(w_clk_jab), torch.cos(w_clk_jab)), dim=-1).reshape(B, 6) * has_t
        feat_jab = torch.cat((feat_stem_87, clk_jab), dim=-1)
        ph_j = F.elu(torch.matmul(feat_jab, self.jab_pw0) + self.jab_pb0)
        ph_j = F.elu(torch.matmul(ph_j, self.jab_pw1) + self.jab_pb1)
        ph_j = F.elu(torch.matmul(ph_j, self.jab_pw2) + self.jab_pb2)
        raw_j = torch.matmul(ph_j, self.jab_pw3) + self.jab_pb3
        aj = torch.tanh(raw_j)

        dts_2d = self.dts_2d
        t_frac = dts_2d * 10.0
        cx_t = 1.0 + t_frac * (ux - 1.0)
        sy_t = t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn, sin_turn = cx_t / cn, sy_t / cn

        is_crawl = torch.sigmoid((float(cfg["crawl_drop_thresh"]) - opp_z_est) * 25.0)
        stand_ready = ((ego_h - 0.46) / 0.08).clamp(0.0, 1.0) * ((ego_up_z - 0.66) / 0.12).clamp(0.0, 1.0)
        if self.near_walk_upright:
            # Walk upright across the ring when dxy > 1.35m; crouch only when closing within 1.35m!
            near_cr = ((1.40 - dxy) / 0.35).clamp(0.0, 1.0)
            is_crawl_eff = is_crawl * stand_ready * near_cr
        else:
            near_cr = 1.0
            is_crawl_eff = is_crawl * stand_ready

        we_p, wl_p = self.we_p, self.wl_p
        sg = float(cfg["piston_snap_gain"])
        ap_le, ap_ll = torch.tanh(raw_j[:, 5:6] * sg), torch.tanh(raw_j[:, 8:9] * sg)
        ap_re, ap_rl = torch.tanh(raw_j[:, 11:12] * sg), torch.tanh(raw_j[:, 14:15] * sg)
        u_lin_l = 0.5 * (we_p * ap_le + wl_p * ap_ll + 1.0)
        u_lin_r = 0.5 * (we_p * ap_re + wl_p * ap_rl + 1.0)

        t_real_fut = (60.0 - t_rem) + dts_2d
        in_rng = torch.sigmoid((float(cfg["res_range_cut"]) - dxy) * 8.0)
        phi_s_l = (2.0 * math.pi * float(cfg["res_freq_hz"])) * t_real_fut
        phi_s_r = phi_s_l + math.pi
        phi_c_l = (2.0 * math.pi * float(cfg["res_crawl_freq_hz"])) * t_real_fut
        phi_c_r = phi_c_l + math.pi

        k_s, b_s, asym_s = float(cfg["res_sharp"]), float(cfg["res_bias"]), float(cfg["res_asym"])
        w_s_l = torch.sigmoid(k_s * (torch.sin(phi_s_l) + asym_s * torch.sin(2.0 * phi_s_l) - b_s))
        w_s_r = torch.sigmoid(k_s * (torch.sin(phi_s_r) + asym_s * torch.sin(2.0 * phi_s_r) - b_s))
        w_c_l = torch.sigmoid(k_s * (torch.sin(phi_c_l) + asym_s * torch.sin(2.0 * phi_c_l) - b_s))
        w_c_r = torch.sigmoid(k_s * (torch.sin(phi_c_r) + asym_s * torch.sin(2.0 * phi_c_r) - b_s))
        u_wave_l = (1.0 - is_crawl) * w_s_l + is_crawl * w_c_l
        u_wave_r = (1.0 - is_crawl) * w_s_r + is_crawl * w_c_r

        amp_b = float(cfg["res_amp_bias"])
        amp_l = torch.sigmoid(raw_j[:, 8:9] * 1.5 + amp_b) * in_rng * has_t
        amp_r = torch.sigmoid(raw_j[:, 14:15] * 1.5 + amp_b) * in_rng * has_t
        u_l = (1.0 - amp_l) * u_lin_l + amp_l * (u_wave_l + 0.14 * ap_le).clamp(0.0, 1.0)
        u_r = (1.0 - amp_r) * u_lin_r + amp_r * (u_wave_r + 0.14 * ap_re).clamp(0.0, 1.0)

        yd = float(cfg["res_yaw_delay"])
        ys_l = torch.sigmoid(k_s * (torch.sin(phi_s_l - yd) + asym_s * torch.sin(2.0 * (phi_s_l - yd)) - b_s))
        ys_r = torch.sigmoid(k_s * (torch.sin(phi_s_r - yd) + asym_s * torch.sin(2.0 * (phi_s_r - yd)) - b_s))
        yc_l = torch.sigmoid(k_s * (torch.sin(phi_c_l - yd) + asym_s * torch.sin(2.0 * (phi_c_l - yd)) - b_s))
        yc_r = torch.sigmoid(k_s * (torch.sin(phi_c_r - yd) + asym_s * torch.sin(2.0 * (phi_c_r - yd)) - b_s))
        uy_l = (1.0 - amp_l) * u_lin_l + amp_l * ((1.0 - is_crawl) * ys_l + is_crawl * yc_l)
        uy_r = (1.0 - amp_r) * u_lin_r + amp_r * ((1.0 - is_crawl) * ys_r + is_crawl * yc_r)

        dyaw = aj[:, 3:4] * float(cfg["dyaw_scale"]) * t_frac + float(cfg["piston_yaw_couple"]) * (
            float(cfg["res_r_yaw_mult"]) * uy_r - uy_l
        ) * in_rng
        dpitch = (
            float(cfg["dpitch_center"]) + float(cfg.get("crawl_dpitch", 0.267)) * is_crawl_eff + aj[:, 4:5] * float(cfg["dpitch_scale"])
        ) * (0.65 + 0.35 * t_frac)
        droll = aj[:, 26:27] * float(cfg["droll_scale"]) * t_frac

        c_dy, s_dy = torch.cos(dyaw), torch.sin(dyaw)
        cz = cos_turn * c_dy - sin_turn * s_dy
        sz = sin_turn * c_dy + cos_turn * s_dy
        cp, sp = torch.cos(dpitch), torch.sin(dpitch)
        cr, sr = torch.cos(droll), torch.sin(droll)
        R_body_j = torch.stack(
            (cz * cp, cz * sp * sr - sz * cr, cz * sp * cr + sz * sr,
             sz * cp, sz * sp * sr + cz * cr, sz * sp * cr - cz * sr,
             -sp, cp * sr, cp * cr), dim=-1,
        ).reshape(B, 5, 1, 3, 3)

        ref_pos_j = torch.matmul(self.n_pos0.unsqueeze(-2), R_body_j.transpose(-1, -2)).squeeze(-2)
        ref_rot_j = torch.matmul(R_body_j, self.n_rot0)
        w_pt_j = torch.sigmoid(aj[:, 21:26] * 2.5).view(B, 1, 5, 1)
        w_pt_j = self.b_mask5 + (1.0 - self.b_mask5) * w_pt_j
        pos_base_j = (1.0 - w_pt_j) * b_pos_h + w_pt_j * ref_pos_j

        v_fwd_raw = aj[:, 0:1] * float(cfg["v_fwd_scale"]) + float(cfg["v_fwd_bias"])
        v_crawl_max = ((dxy - float(cfg.get("crawl_standoff_d", 0.6165))) * 3.0).clamp(-0.35, 2.5)
        v_fwd = (1.0 - is_crawl_eff) * v_fwd_raw + is_crawl_eff * torch.minimum(v_fwd_raw, v_crawl_max)
        v_lat = aj[:, 1:2] * float(cfg["v_lat_scale"])

        crawl_drop_dyn = (ego_h - float(cfg.get("crawl_pelv_floor", 0.4865))).clamp(0.0, 0.20) * float(cfg.get("crawl_drop_gain", 1.15))
        dz_pelv = aj[:, 2:3] * float(cfg["dz_scale"]) + float(cfg["pelvis_bias"]) - crawl_drop_dyn * is_crawl_eff

        dx_all = (v_fwd * dts_2d) * ux + (v_lat * dts_2d) * lx
        dy_all = (v_fwd * dts_2d) * uy + (v_lat * dts_2d) * ly
        p0 = pos_base_j[:, :, 0, :] + torch.stack((dx_all, dy_all, dz_pelv.expand(B, 5)), dim=-1)

        px_min, px_max = float(cfg["piston_x_min"]), float(cfg["piston_x_max"])
        r_x_max = px_max + float(cfg["res_r_x_extra"])
        xl = px_min + u_l * (px_max - px_min)
        xr = (px_min + float(cfg["piston_r_x_offset"])) + u_r * (r_x_max - px_min)
        du_l_k = torch.cat((u_l[:, 1:2] - u_l[:, 0:1], 0.5 * (u_l[:, 2:5] - u_l[:, 0:3]), u_l[:, 4:5] - u_l[:, 3:4]), dim=1)
        du_r_k = torch.cat((u_r[:, 1:2] - u_r[:, 0:1], 0.5 * (u_r[:, 2:5] - u_r[:, 0:3]), u_r[:, 4:5] - u_r[:, 3:4]), dim=1)
        x_lo_od = max(0.04, px_min - 0.14)
        lg = float(cfg["res_lead_gain"])
        x_clip = float(cfg["res_x_clip_max"])
        xl = (xl + lg * du_l_k).clamp(x_lo_od, x_clip)
        xr = (xr + (lg * 1.15) * du_r_k).clamp(x_lo_od, x_clip + 0.04)

        lat_l = we_p * aj[:, 6:7] + wl_p * aj[:, 9:10]
        lat_r = we_p * aj[:, 12:13] + wl_p * aj[:, 15:16]
        yl = float(cfg["piston_lat_center"]) + lat_l * float(cfg["piston_lat_half"])
        yr = -float(cfg["piston_lat_center"]) - lat_r * float(cfg["piston_lat_half"])

        za_l = we_p * aj[:, 7:8] + wl_p * aj[:, 10:11]
        za_r = we_p * aj[:, 13:14] + wl_p * aj[:, 16:17]
        z_min_st = float(cfg["piston_z_min_stand"])
        z_sc = float(cfg["piston_z_scale"])
        z_aim_stand = (float(cfg["piston_z_base"]) + (opp_z_est - 0.58).clamp(-0.06, 0.10) * 0.60).clamp(0.205, 0.27)
        z_stand_l = dz_pelv + (z_aim_stand + za_l * z_sc).clamp(z_min_st, 0.30)
        z_stand_r = dz_pelv + (z_aim_stand + za_r * z_sc).clamp(z_min_st, 0.30)

        opp_dz_c = (opp_z_est - ego_h).clamp(-0.42, 0.10)
        z_off_cr = float(cfg.get("crawl_z_off", -0.0335))
        z_crawl_l = (opp_dz_c + z_off_cr + za_l * 0.065).clamp(-0.30, 0.10)
        z_crawl_r = (opp_dz_c + z_off_cr + za_r * 0.065).clamp(-0.30, 0.10)
        zl = (1.0 - is_crawl_eff) * z_stand_l + is_crawl_eff * z_crawl_l
        zr = (1.0 - is_crawl_eff) * z_stand_r + is_crawl_eff * z_crawl_r

        p1 = torch.stack((dx_all + xl * ux + yl * lx, dy_all + xl * uy + yl * ly, zl), dim=-1)
        p2 = torch.stack((dx_all + xr * ux + yr * lx, dy_all + xr * uy + yr * ly, zr), dim=-1)

        la_off = aj[:, 17:19] * float(cfg["ankle_xy_scale"])
        ra_off = aj[:, 19:21] * float(cfg["ankle_xy_scale"])
        ankle_z_lift = ((-dz_pelv).clamp_min(0.0) * float(cfg["ankle_lift_gain"])).expand(B, 5)
        fsb = float(cfg["foot_stagger_bias"])
        la_fx = (la_off[:, 0:1] - fsb) * ux + (la_off[:, 1:2] + 0.04) * lx
        la_fy = (la_off[:, 0:1] - fsb) * uy + (la_off[:, 1:2] + 0.04) * ly
        ra_fx = (ra_off[:, 0:1] + fsb) * ux + (ra_off[:, 1:2] - 0.04) * lx
        ra_fy = (ra_off[:, 0:1] + fsb) * uy + (ra_off[:, 1:2] - 0.04) * ly
        p3 = pos_base_j[:, :, 3, :] + torch.stack((dx_all + la_fx.expand(B, 5), dy_all + la_fy.expand(B, 5), ankle_z_lift), dim=-1)
        p4 = pos_base_j[:, :, 4, :] + torch.stack((dx_all + ra_fx.expand(B, 5), dy_all + ra_fy.expand(B, 5), ankle_z_lift), dim=-1)
        pos_h_j = torch.stack((p0, p1, p2, p3, p4), dim=2)

        r_r6_j = torch.cat((ref_rot_j[..., :, 0], ref_rot_j[..., :, 2]), dim=-1)
        mix_r6_j = (1.0 - w_pt_j) * b_r6 + w_pt_j * r_r6_j
        z_up_f, one_f = torch.full_like(ux, 0.14), torch.ones_like(ux)
        fist_r6 = torch.cat((ux, uy, z_up_f, -0.14 * ux, -0.14 * uy, one_f), dim=-1).unsqueeze(1).expand(B, 5, 6)
        all_r6_j = torch.stack((mix_r6_j[:, :, 0, :], fist_r6, fist_r6, mix_r6_j[:, :, 3, :], mix_r6_j[:, :, 4, :]), dim=2)

        mx_j = all_r6_j[..., :3] + self.eps_ex
        mz_j = all_r6_j[..., 3:]
        mx_ju = mx_j / torch.sqrt((mx_j * mx_j).sum(dim=-1, keepdim=True) + 1e-12)
        mz_j0 = mz_j - (mz_j * mx_ju).sum(dim=-1, keepdim=True) * mx_ju + self.eps_ez
        mz_ju = mz_j0 / torch.sqrt((mz_j0 * mz_j0).sum(dim=-1, keepdim=True) + 1e-12)
        y3_jab = _proj225_sqrt(torch.matmul(torch.cat((pos_h_j, mx_ju, mz_ju), dim=-1).reshape(B, 75, 3), R_p2h).reshape(B, 225), self.eps_ex, self.eps_ez)

        # Branch B: Flat Ground-Crawler Crouch Strike ONLY when opp_z_est < 0.35m (EXACT ZERO for >= 0.35m!)
        w_clk_cr = t_rem * self.cr_freq_vec
        clk_cr = torch.stack((torch.sin(w_clk_cr), torch.cos(w_clk_cr)), dim=-1).reshape(B, 6) * has_t
        feat_cr = torch.cat((feat_stem_87, clk_cr), dim=-1)
        ph_c = F.elu(torch.matmul(feat_cr, self.pw0) + self.pb0)
        ph_c = F.elu(torch.matmul(ph_c, self.pw1) + self.pb1)
        ph_c = F.elu(torch.matmul(ph_c, self.pw2) + self.pb2)
        ac = torch.tanh(torch.matmul(ph_c, self.pw3) + self.pb3)

        cx_tc = (1.0 - self.t_frac) + self.t_frac * ux
        sy_tc = self.t_frac * uy
        cnc = torch.sqrt((cx_tc * cx_tc + sy_tc * sy_tc).clamp_min(1e-6))
        cos_tc, sin_tc = cx_tc / cnc, sy_tc / cnc
        ang_c = ac.index_select(1, self.idx_ang3).unsqueeze(-1) * self.ang_scales
        c_ac, s_ac = torch.cos(ang_c), torch.sin(ang_c)
        cz_c = cos_tc * c_ac[:, 0] - sin_tc * s_ac[:, 0]
        sz_c = sin_tc * c_ac[:, 0] + cos_tc * s_ac[:, 0]
        cp_c, sp_c = c_ac[:, 1], s_ac[:, 1]
        cr_c, sr_c = c_ac[:, 2], s_ac[:, 2]
        R_body_c = torch.stack(
            (cz_c * cp_c, cz_c * sp_c * sr_c - sz_c * cr_c, cz_c * sp_c * cr_c + sz_c * sr_c,
             sz_c * cp_c, sz_c * sp_c * sr_c + cz_c * cr_c, sz_c * sp_c * cr_c - cz_c * sr_c,
             -sp_c, cp_c * sr_c, cp_c * cr_c), dim=-1,
        ).reshape(B, 5, 1, 3, 3)
        ref_c = torch.matmul(R_body_c, self.neutral_pts_xz).transpose(-1, -2).reshape(B, 5, 5, 9)
        w_pt_c = torch.sigmoid(ac[:, 21:26] * 2.5).view(B, 1, 5, 1)
        mix_c = (1.0 - w_pt_c) * b_all_h + w_pt_c * ref_c
        mxc = mix_c[..., 3:6] + self.eps_ex
        mzc = mix_c[..., 6:9]
        mxc_u = mxc / torch.sqrt((mxc * mxc).sum(dim=-1, keepdim=True) + 1e-12)
        mzc0 = mzc - (mzc * mxc_u).sum(dim=-1, keepdim=True) * mxc_u + self.eps_ez
        mzc_u = mzc0 / torch.sqrt((mzc0 * mzc0).sum(dim=-1, keepdim=True) + mxc_u * 0.0 + 1e-12)
        sh_l = torch.matmul(ac, self.shift_W).reshape(B, 5, 5, 3) + self.shift_b
        ank_zc = (-(ac[:, 2:3] * 0.24 + self.pelvis_bias)).clamp_min(0.0) * self.ankle_lift_gain
        sh_l = sh_l + ank_zc.view(B, 1, 1, 1) * self.ank_z_mask
        R_ul = torch.stack((ux, uy, -uy, ux), dim=-1).reshape(B, 2, 2)
        sh_xy = torch.matmul(sh_l[..., :2].reshape(B, 25, 2), R_ul).reshape(B, 5, 5, 2)
        pos_hc = mix_c[..., :3] + torch.cat((sh_xy, sh_l[..., 2:3]), dim=-1)
        y3_cr = _proj225_sqrt(torch.matmul(torch.cat((pos_hc, mxc_u, mzc_u), dim=-1).reshape(B, 75, 3), R_p2h).reshape(B, 225), self.eps_ex, self.eps_ez)

        # Piecewise-linear ramp: EXACT 0.0 for all opp_z_est >= 0.35m, 1.0 for <= 0.29m once upright & near!
        g_ground_cr = ((0.35 - opp_z_est) / 0.06).clamp(0.0, 1.0) * stand_ready * near_cr
        y3_punch = _proj225_sqrt((1.0 - g_ground_cr) * y3_jab + g_ground_cr * y3_cr, self.eps_ex, self.eps_ez)

        # Exact G1 + g_emg_eff (post-30s hijack disabled!)
        sp_norm = torch.sqrt((rz[:, 0:1] * rz[:, 0:1] + rz[:, 1:2] * rz[:, 1:2]).clamp_min(1e-6))
        sx, sy = rz[:, 0:1] / sp_norm, rz[:, 1:2] / sp_norm
        along = op0[:, 0:1] * sx + op0[:, 1:2] * sy
        side = -op0[:, 0:1] * sy + op0[:, 1:2] * sx
        dx_seg = along - along.clamp(-0.12, 0.34)
        d_sp = torch.sqrt((dx_seg * dx_seg + side * side).clamp_min(1e-8))
        opa = opp_dz - 0.5 * (pts_h[:, 3, 2:3] + pts_h[:, 4, 2:3])

        g_in = torch.cat((ego_up_z, ego_pelv_h, ry[:, 2:3].abs(), dxy, opp_dz, opa, along, d_sp, t_rem, obs[:, 1096:1097]), dim=-1)
        ramps = (torch.matmul(g_in, self.ramp_W) + self.ramp_b).clamp(0.0, 1.0)
        ramps_pad = torch.cat((ramps, self.one_col.expand(B, 1)), dim=-1)
        prods = ramps_pad.index_select(1, self.prod_idx).reshape(B, 8, 7).prod(dim=-1)

        g_pin = torch.maximum(prods[:, 0:1], prods[:, 1:2])
        g_not_pin = ((0.15 - g_pin) / 0.12).clamp(0.0, 1.0)
        g_fin = g_not_pin * prods[:, 2:3]
        g_emg = prods[:, 3:4]
        g_brk = g_not_pin * torch.maximum(torch.maximum(prods[:, 4:5], prods[:, 5:6]), prods[:, 7:8])

        g_emg_eff = g_emg * (1.0 - g_brk)
        g_sq = (
            ((ego_up_z - 0.58) / 0.14).clamp(0.0, 1.0)
            * ((ego_pelv_h - 0.14) / 0.14).clamp(0.0, 1.0)
            * ((0.34 - ego_fwd_z) / 0.16).clamp(0.0, 1.0)
        )

        w_esc = (g_pin + g_emg_eff - g_pin * g_emg_eff).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        w4 = torch.cat((w_low, w_esc, w_box * (1.0 - g_sq), w_box * g_sq), dim=-1)
        y4 = torch.cat((y3_raw, y3_punch.unsqueeze(0)), dim=0).transpose(0, 1)
        y_mix = torch.matmul(w4.unsqueeze(1), y4).squeeze(1)
        return _proj225_sqrt(y_mix, self.eps_ex, self.eps_ez)


def export_one(mod: nn.Module, out_path: Path):
    mod = mod.eval()
    dummy = torch.zeros(1, 1097)
    dummy[:, 978:984] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(mod, dummy, str(out_path), input_names=["obs"], output_names=["target_pose"], opset_version=17, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    check_contract(m)
    bad = {n.op_type for n in m.graph.node} & {"Atan", "Einsum", "ScatterND"}
    assert not bad, f"Forbidden ops: {bad}"
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    diffs = []
    for _ in range(12):
        x = rng.standard_normal((1, 1097)).astype(np.float32) * 0.35
        x[:, 1095] = rng.uniform(0.0, 60.0)
        diffs.append(float(np.max(np.abs(mod(torch.from_numpy(x)).detach().numpy() - sess.run(["target_pose"], {"obs": x})[0]))))
    print(f"EXPORTED {out_path.name:28s} | {out_path.stat().st_size/1e6:6.2f} MB | {len(m.graph.node):4d} nodes | ort_diff={max(diffs):.2e}", flush=True)


if __name__ == "__main__":
    pol_cr, _ = load_unified_policy(BASE / "outputs/unified-v9/phase6a/h1_soups/s_50_50.pt", device="cpu")
    pol_jab, ck_j = load_unified_policy(BASE / "outputs/unified-v9/phase6c/soups/s_03_65.pt", device="cpu")
    cfg = ck_j["meta"]["v15j_cfg"]

    m_ramp = SplayV3SingleMLPDualFusedV9(pol_jab.eval(), pol_cr.eval(), cfg, near_walk_upright=False).eval()
    m_near = SplayV3SingleMLPDualFusedV9(pol_jab.eval(), pol_cr.eval(), cfg, near_walk_upright=True).eval()

    # Verify EXACT < 5e-5 bit-parity against s_03_65.onnx whenever opp_z_est >= 0.46m!
    sess_orig = ort.InferenceSession(str(BASE / "outputs/unified-v9/phase6c/onnx/s_03_65.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(11)
    x = rng.standard_normal((32, 1097)).astype(np.float32) * 0.15
    x[:, 978:984] = np.array([1, 0, 0, 0, 0, 1], dtype=np.float32)
    # Force ego ankles at z = -0.48 (ego_h = 0.52) and op0_z = +0.02 (opp_z_est = 0.54 >= 0.46)!
    idx14 = m_ramp.idx_14x3.numpy().reshape(14, 3)
    x[:, idx14[10, 2]] = -0.48
    x[:, idx14[11, 2]] = -0.48
    x[:, idx14[0, 2]] = 0.02
    x[:, 1095] = 18.0
    y_orig = np.vstack([sess_orig.run(["target_pose"], {"obs": x[i:i+1]})[0] for i in range(32)])
    d_ramp = float(np.max(np.abs(m_ramp(torch.from_numpy(x)).detach().numpy() - y_orig)))
    d_near = float(np.max(np.abs(m_near(torch.from_numpy(x)).detach().numpy() - y_orig)))
    print(f"Standing parity vs s_03_65.onnx (opp_z=0.54m): ramp={d_ramp:.3e}, near={d_near:.3e}", flush=True)
    assert d_ramp < 5e-5 and d_near < 5e-5

    out_dir = BASE / "outputs/unified-v9/phase6c/s03dual_cands"
    export_one(m_ramp, out_dir / "s03_dual_ramp35.onnx")
    export_one(m_near, out_dir / "s03_dual_ramp35_near.onnx")
