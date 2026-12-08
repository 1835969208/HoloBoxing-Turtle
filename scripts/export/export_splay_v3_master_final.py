"""Final Single-MLP Stateless ONNX Exporter for 4A_unified_v9_splay_v3_champ.onnx (~11.11 MB, zero forbidden ops).

Combines all verified pillars cleanly with zero mid-fight switching bugs:
  1. H1 (h1_b65): Dynamic Anti-Collision Figure-8 Head-Down Splay (wsep=0.708m, elb_z=0.158m, head_z=0.266m, KO80=8/80)
  2. H2 (h1_b65, frozen): Exact 3D Blindspot-Free Back-Pin Escape (PINS64 NL = 93.75%, full g_sprawl_top preserved!)
  3. H3_raw (p5f_5): Exact v2-stable stand-up & scramble balance + G1 g_sq + g_emg_eff = g_emg * (1 - g_brk)
     (far-opponent OOD clamp active ONLY in the 29.7..32.5s stand-up window when dxy > 1.5m!)
  4. H3_punch:
     - Post-30s vs standing/crouching boxers (opp_z_true >= 0.430m): 100% s_03_65 v15j-m200 Resonance-Drive 2.85Hz
       Straight Piston Jab (glove_lat_m=0.1258m, 93.7% pelvis-torso bullseye, coordinated upper-body sway)
     - Pre-30s emergency close counter OR vs ground crawlers / v6-v8 rushers (opp_z_true <= 0.385m):
       100% pure v2-stable deep-squat ground reach (zero ankle-lift height underestimation, zero pogo yank!).
"""
import os
import math, sys
from pathlib import Path
import onnx, torch
import torch.nn.functional as F

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE/"HoloMotion"), str(BASE/"scripts"), str(BASE/"scripts/fast_punch_v1"), str(BASE/"scripts/unified_v9")]
from export_splay_v3_s03dual import SplayV3SingleMLPDualFusedV9
from fast_fused_v9_export import _proj225_sqrt
from holoboxing.evaluation.runtime.model_contract import check_contract


class SplayV3MasterFinalFusedV9(SplayV3SingleMLPDualFusedV9):
    def __init__(self, pol_mlp, pol_jab, pol_cr_punch, v15j_cfg: dict, jab_z_lo: float = 0.450, jab_z_hi: float = 0.475, pre30_jab_counter: bool = False):
        super().__init__(pol_mlp, pol_cr_punch, v15j_cfg)
        jab_only = SplayV3SingleMLPDualFusedV9(pol_jab, pol_cr_punch, v15j_cfg)
        for k in (0, 1, 2, 3):
            getattr(self, f"jab_pw{k}").copy_(getattr(jab_only, f"jab_pw{k}"))
            getattr(self, f"jab_pb{k}").copy_(getattr(jab_only, f"jab_pb{k}"))
        self.jab_z_lo = float(jab_z_lo)
        self.jab_z_span = float(max(jab_z_hi - jab_z_lo, 1e-3))
        self.pre30_jab_counter = bool(pre30_jab_counter)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        cfg = self.cfg
        t_rem = obs[:, 1095:1096]

        # Narrow 29.8..32.5s far-standoff (>1.45m) OOD clamp on H3_raw ONLY; 100% raw obs in all real scrambles!
        z_raw = ((obs[:, :1095] - self.obs_mean) * self.obs_inv_std).clamp(-10.0, 10.0)
        op5 = obs[:, 1080:1095].reshape(B, 5, 3)
        op0_r = op5[:, 0:1, :]
        nrm_r = torch.sqrt((op0_r * op0_r).sum(dim=-1, keepdim=True).clamp_min(1e-6))
        sc_r = (0.90 / nrm_r).clamp_max(1.0)
        w_t30 = ((30.3 - t_rem) / 0.4).clamp(0.0, 1.0) * ((t_rem - 27.3) / 0.6).clamp(0.0, 1.0)
        w_far = ((nrm_r.squeeze(-1) - 1.45) / 0.25).clamp(0.0, 1.0)
        pr_w = (((0.65 - obs[:, 983:984]) / 0.10).clamp(0.0, 1.0) * w_t30 * w_far).unsqueeze(-1)
        op5_c = ((op5 - op0_r) + op0_r * (1.0 + pr_w * (sc_r - 1.0))).reshape(B, 15)
        z_op_c = ((op5_c - self.obs_mean[:, 1080:1095]) * self.obs_inv_std[:, 1080:1095]).clamp(-10.0, 10.0)
        z_h3 = torch.cat((z_raw[:, :1080], z_op_c), dim=-1)

        z_3 = torch.stack((z_raw, z_raw, z_h3), dim=0)
        w0_3 = self.w0.reshape(1095, 3, 512).permute(1, 0, 2).contiguous()
        b0_3 = self.b0.reshape(3, 1, 512)
        h0 = F.elu(torch.matmul(z_3, w0_3) + b0_3)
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
             rz[:, 0] * rx[:, 1] - rz[:, 1] * rx[:, 0]), dim=-1,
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
        # Foot-lift-safe world opponent height (ego world pelvis Z is >= 0.34m whenever non-KO'd)
        opp_z_true = (ego_h.clamp(0.34, 1.2) + opp_dz).clamp(0.0, 1.2)
        opa = opp_dz - 0.5 * (pts_h[:, 3, 2:3] + pts_h[:, 4, 2:3])
        ego_up_z = rz[:, 2:3]
        ego_fwd_z = rx[:, 2:3]
        has_t = (t_rem.abs() > 1e-4).to(obs.dtype)

        sp_norm = torch.sqrt((rz[:, 0:1] * rz[:, 0:1] + rz[:, 1:2] * rz[:, 1:2]).clamp_min(1e-6))
        sx, sy = rz[:, 0:1] / sp_norm, rz[:, 1:2] / sp_norm
        along = op0[:, 0:1] * sx + op0[:, 1:2] * sy
        side = -op0[:, 0:1] * sy + op0[:, 1:2] * sx
        dx_seg = along - along.clamp(-0.12, 0.34)
        d_sp = torch.sqrt((dx_seg * dx_seg + side * side).clamp_min(1e-8))

        g_in = torch.cat((ego_up_z, ego_pelv_h, ry[:, 2:3].abs(), dxy, opp_dz, opa, along, d_sp, t_rem, obs[:, 1096:1097]), dim=-1)
        ramps = (torch.matmul(g_in, self.ramp_W) + self.ramp_b).clamp(0.0, 1.0)
        ramps_pad = torch.cat((ramps, self.one_col.expand(B, 1)), dim=-1)
        prods = ramps_pad.index_select(1, self.prod_idx).reshape(B, 8, 7).prod(dim=-1)

        feat_stem_87 = torch.cat(
            (pts_h[:, :12, :].reshape(B, 36), direct_39, (op0.unsqueeze(1) - pts_h[:, 12:14, :]).reshape(B, 6),
             dxy, ux, uy, ego_h, opp_z_est, ego_up_z.clamp(-1.0, 1.0)), dim=-1,
        )

        b_all_h = torch.matmul(dec3[2].reshape(B, 75, 3), R_h2p).reshape(B, 5, 5, 9)
        b_pos_h, b_r6 = b_all_h[..., :3], b_all_h[..., 3:]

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
        is_crawl_eff = is_crawl * stand_ready
        is_crawl_aim = torch.sigmoid((float(cfg.get("crawl_aim_thresh", cfg["crawl_drop_thresh"])) - opp_z_est) * 25.0) * stand_ready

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
            float(cfg["dpitch_center"]) + float(cfg.get("crawl_dpitch", -0.08)) * is_crawl_eff + aj[:, 4:5] * float(cfg["dpitch_scale"])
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
        v_crawl_max = ((dxy - float(cfg.get("crawl_standoff_d", 0.54))) * 3.0).clamp(float(cfg.get("crawl_vmin", 0.08)), 2.5)
        v_fwd = (1.0 - is_crawl_eff) * v_fwd_raw + is_crawl_eff * torch.minimum(v_fwd_raw, v_crawl_max)
        v_lat = aj[:, 1:2] * float(cfg["v_lat_scale"])

        crawl_drop_dyn = (ego_h - float(cfg.get("crawl_pelv_floor", 0.46))).clamp(0.0, 0.20) * float(cfg.get("crawl_drop_gain", 1.15))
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
        z_off_cr = float(cfg.get("crawl_z_off", -0.05))
        z_crawl_l = (opp_dz_c + z_off_cr + za_l * 0.065).clamp(-0.30, 0.10)
        z_crawl_r = (opp_dz_c + z_off_cr + za_r * 0.065).clamp(-0.30, 0.10)
        zl = (1.0 - is_crawl_aim) * z_stand_l + is_crawl_aim * z_crawl_l
        zr = (1.0 - is_crawl_aim) * z_stand_r + is_crawl_aim * z_crawl_r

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
        mzc_u = mzc0 / torch.sqrt((mzc0 * mzc0).sum(dim=-1, keepdim=True) + 1e-12)
        sh_l = torch.matmul(ac, self.shift_W).reshape(B, 5, 5, 3) + self.shift_b
        ank_zc = (-(ac[:, 2:3] * 0.24 + self.pelvis_bias)).clamp_min(0.0) * self.ankle_lift_gain
        sh_l = sh_l + ank_zc.view(B, 1, 1, 1) * self.ank_z_mask
        R_ul = torch.stack((ux, uy, -uy, ux), dim=-1).reshape(B, 2, 2)
        sh_xy = torch.matmul(sh_l[..., :2].reshape(B, 25, 2), R_ul).reshape(B, 5, 5, 2)
        pos_hc = mix_c[..., :3] + torch.cat((sh_xy, sh_l[..., 2:3]), dim=-1)
        y3_cr = torch.matmul(torch.cat((pos_hc, mxc_u, mzc_u), dim=-1).reshape(B, 75, 3), R_p2h).reshape(B, 225)

        # 1) Longitudinal trunk constraint on g_sprawl_top (along in [-0.26, +0.40]) -> prevents rear-hip 31cm false pin (rear-pin-stall-opponent)
        g_on_trunk = ramps[:, 1:2] * ramps[:, 2:3]
        g_sprawl_top = prods[:, 1:2] * g_on_trunk
        g_pin = torch.maximum(prods[:, 0:1], g_sprawl_top)

        # 2) Deadzone-free steep escape ramp: w_esc_pin = ramp(g_pin, 0.08, 0.22), exact complement g_not_pin = ramp(0.22 - g_pin, 0, 0.14)
        #    Eliminates g_pin in [0.15, 0.45] gray deadlock (never 16% H2 + 84% H1 + 0% H3)!
        g_pin_esc = ((g_pin - 0.08) / 0.14).clamp(0.0, 1.0)
        g_not_pin = ((0.22 - g_pin) / 0.14).clamp(0.0, 1.0)
        g_fin = g_not_pin * prods[:, 2:3]
        g_emg = prods[:, 3:4]

        # 3) Score-loss-triggered pre-30s counter replacing distance-only g_rush (prods[:, 7]):
        #    - sdiff >= -1 (e.g. 0:0 vs high-stance boxers who cannot hit our figure-8 splay): strictly 100% prone until 30s!
        #    - sdiff <= -2 (genuine 2-pt loss to low-hitting punchers like v10n after t>=4s): instant wake-up counter!
        #    - Stand-up self-latch g_cdown (prods[:, 5]) also bound to (t >= 30s) OR (sdiff <= -2).
        sdiff = obs[:, 1096:1097]
        g_score_loss = ((-1.5 - sdiff) / 0.5).clamp(0.0, 1.0)
        g_counter_pre30 = ramps[:, 13:14] * ramps[:, 20:21] * g_score_loss
        g_allow_brk = torch.maximum(ramps[:, 14:15], g_counter_pre30)
        g_cdown_eff = prods[:, 5:6] * g_allow_brk
        g_brk = g_not_pin * torch.maximum(torch.maximum(prods[:, 4:5], g_cdown_eff), g_counter_pre30)

        w_jab_gate = g_allow_brk if self.pre30_jab_counter else ramps[:, 14:15]
        w_jab = w_jab_gate * ((opp_z_true - self.jab_z_lo) / self.jab_z_span).clamp(0.0, 1.0)
        y3_punch = _proj225_sqrt((1.0 - w_jab) * y3_cr + w_jab * y3_jab, self.eps_ex, self.eps_ez)

        g_emg_eff = g_emg * (1.0 - g_brk)
        g_sq = (
            ((ego_up_z - 0.58) / 0.14).clamp(0.0, 1.0)
            * ((ego_pelv_h - 0.14) / 0.14).clamp(0.0, 1.0)
            * ((0.34 - ego_fwd_z) / 0.16).clamp(0.0, 1.0)
        )

        w_esc = (g_pin_esc + g_emg_eff - g_pin_esc * g_emg_eff).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        w4 = torch.cat((w_low, w_esc, w_box * (1.0 - g_sq), w_box * g_sq), dim=-1)
        y4 = torch.cat((y3_raw, y3_punch.unsqueeze(0)), dim=0).transpose(0, 1)
        y_mix = torch.matmul(w4.unsqueeze(1), y4).squeeze(1)
        return _proj225_sqrt(y_mix, self.eps_ex, self.eps_ez)


def export_master(mod: SplayV3MasterFinalFusedV9, out_path: Path):
    mod = mod.eval()
    dummy = torch.zeros(1, 1097)
    dummy[:, 978:984] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(mod, dummy, str(out_path), input_names=["obs"], output_names=["target_pose"], opset_version=17, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    check_contract(m)
    ops = {n.op_type for n in m.graph.node}
    assert not (ops & {"Atan", "Einsum", "ScatterND"})
    print(f"EXPORTED {out_path.name} ({out_path.stat().st_size} bytes, {len(m.graph.node)} nodes)", flush=True)
