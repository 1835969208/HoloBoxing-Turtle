"""Stage 2A/2C: Exact v15j-m200 Resonance-Drive 5-Frame Curved Dual-Piston Jab Graft & Composer
with Unified Pelvis-Torso Bullseye Targeting & Safe-Floor Anti-Crawler Standoff for UnifiedV9 (v3).
"""
import os
import math
from pathlib import Path
import torch
import torch.nn as nn

from train_fast_punch_v4_residual import extract_combat_heading_features
from unified_policy import fast_proj_225, project_xz_fast

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
V15J_CKPT = BASE / "outputs/fast-punch-v1/rl-v15j-id28-phase/model_200.pt"

DEFAULT_V15J_CFG = {
    "pelvis_bias": -0.075,
    "wrist_lat_scale": 0.028,
    "ankle_lift_gain": 0.72,
    "ankle_xy_scale": 0.13,
    "piston_x_min": 0.08,
    "piston_x_max": 1.04,
    "piston_lat_center": 0.062,
    "piston_lat_half": 0.028,
    "piston_z_base": 0.245,
    "piston_z_scale": 0.035,  # Unified pelvis-torso bullseye vertical lock
    "dyaw_scale": 0.24,
    "dpitch_center": 0.28,
    "dpitch_scale": 0.09,
    "droll_scale": 0.04,
    "dz_scale": 0.055,
    "foot_stagger_bias": 0.03,
    "v_fwd_scale": 2.2,
    "v_fwd_bias": 0.68,
    "v_lat_scale": 0.8,
    "body_ref_floor": 0.0,
    "piston_r_x_offset": -0.025,
    "piston_z_min_stand": 0.175,
    "crawl_drop_thresh": 0.455,
    "crawl_pelv_floor": 0.50,
    "crawl_drop_gain": 1.15,
    "crawl_dpitch": 0.22,
    "crawl_standoff_d": 0.64,
    "crawl_z_off": -0.01,
    "clock_freqs": [2.85, 4.28, 5.7],
    "piston_snap_gain": 3.0,
    "piston_vel_lead": 0.14,
    "piston_yaw_couple": 0.4,
    "res_freq_hz": 2.85,
    "res_crawl_freq_hz": 2.45,
    "res_sharp": 3.8,
    "res_bias": 0.15,
    "res_asym": 0.3,
    "res_amp_bias": 1.4,
    "res_r_yaw_mult": 1.35,
    "res_r_x_extra": 0.092,
    "res_lead_gain": 1.25,
    "res_range_cut": 1.25,
    "res_recoil_damp": 1.0,
    "res_yaw_delay": 0.8,
    "res_x_clip_max": 1.08,
}


def graft_v15j_into_unified_v9(pol, v15j_ckpt: Path = V15J_CKPT, z_scale: float = 0.035) -> dict:
    """Copy exact v15j-m200 actor_net weights into pol.h3_punch_net and return resonance config."""
    ck = torch.load(v15j_ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    lin_layers = [m for m in pol.h3_punch_net.modules() if isinstance(m, nn.Linear)]
    assert len(lin_layers) == 4, f"Expected 4 linear layers in h3_punch_net, got {len(lin_layers)}"
    for li, src_idx in enumerate((0, 2, 4, 6)):
        w_src = sd[f"actor_net.{src_idx}.weight"]
        b_src = sd[f"actor_net.{src_idx}.bias"]
        assert lin_layers[li].weight.shape == w_src.shape
        with torch.no_grad():
            lin_layers[li].weight.copy_(w_src.to(lin_layers[li].weight.device, dtype=lin_layers[li].weight.dtype))
            lin_layers[li].bias.copy_(b_src.to(lin_layers[li].bias.device, dtype=lin_layers[li].bias.dtype))

    cfg = dict(DEFAULT_V15J_CFG)
    skip_keys = {
        "piston_z_scale", "crawl_pelv_floor", "crawl_drop_gain",
        "crawl_dpitch", "crawl_standoff_d", "crawl_z_off",
    }
    for k in list(cfg.keys()):
        if k in ck and k not in skip_keys:
            val = ck[k]
            cfg[k] = list(val) if isinstance(val, tuple) else val
    cfg["piston_z_scale"] = float(z_scale)
    pol.v15j_cfg = cfg
    return cfg


def extract_v15j_features(obs: torch.Tensor, clock_freqs=(2.85, 4.28, 5.7)) -> dict:
    info = extract_combat_heading_features(obs)
    t_rem = obs[:, 1095:1096]
    f1, f2, f3 = clock_freqs
    w1 = (2.0 * math.pi * f1) * t_rem
    w2 = (2.0 * math.pi * f2) * t_rem
    w3 = (2.0 * math.pi * f3) * t_rem
    has_t = (t_rem.abs() > 1e-4).to(obs.dtype)
    clock = torch.cat(
        (torch.sin(w1), torch.cos(w1), torch.sin(w2), torch.cos(w2), torch.sin(w3), torch.cos(w3)),
        dim=-1,
    ) * has_t
    info["feat"] = torch.cat((info["feat"], clock), dim=-1)
    info["clock"] = clock
    return info


def compose_v15j_resonance_punch(
    obs: torch.Tensor,
    y_dec3: torch.Tensor,
    raw_act: torch.Tensor,
    info: dict,
    cfg: dict,
    neutral_ref: torch.Tensor,
    eps_ex: torch.Tensor,
    eps_ez: torch.Tensor,
) -> torch.Tensor:
    """100% pure-tensor stateless v15j Resonance-Drive 5-Frame Curved Dual-Piston Composer."""
    B = obs.shape[0]
    dev, dt = obs.device, obs.dtype
    a = torch.tanh(raw_act)
    R_p2h, R_h2p = info["R_p2h"], info["R_h2p"]
    ux, uy = info["ux_h"], info["uy_h"]
    lx, ly = -uy, ux

    b_all = y_dec3.reshape(B, 5, 5, 9)
    b_pos_p = b_all[..., :3]
    b_rot_p = project_xz_fast(b_all[..., 3:].reshape(B * 25, 6), eps_ex, eps_ez).reshape(B, 5, 5, 3, 3)
    b_pos_h = torch.matmul(b_pos_p.reshape(B, 25, 3), R_h2p).reshape(B, 5, 5, 3)
    b_rot_h = torch.matmul(R_p2h[:, None, None, :, :], b_rot_p)

    dts_2d = torch.tensor([[0.02, 0.04, 0.06, 0.08, 0.10]], device=dev, dtype=dt)
    t_frac = dts_2d * 10.0
    cx_t = 1.0 + t_frac * (ux - 1.0)
    sy_t = t_frac * uy
    cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
    cos_turn, sin_turn = cx_t / cn, sy_t / cn

    opp_z = info["opp_z_est"]
    ego_h = info["ego_h"]
    ego_up_z = obs[:, 983:984]
    dxy = info["dxy"]

    is_crawl = torch.sigmoid((cfg["crawl_drop_thresh"] - opp_z) * 25.0)
    stand_ready = ((ego_h - 0.46) / 0.08).clamp(0.0, 1.0) * ((ego_up_z - 0.66) / 0.12).clamp(0.0, 1.0)
    is_crawl_eff = is_crawl * stand_ready

    we_p = torch.tensor([[1.0, 0.75, 0.50, 0.25, 0.0]], device=dev, dtype=dt)
    wl_p = 1.0 - we_p
    sg = cfg["piston_snap_gain"]
    ap_le = torch.tanh(raw_act[:, 5:6] * sg)
    ap_ll = torch.tanh(raw_act[:, 8:9] * sg)
    ap_re = torch.tanh(raw_act[:, 11:12] * sg)
    ap_rl = torch.tanh(raw_act[:, 14:15] * sg)
    u_lin_l = 0.5 * (we_p * ap_le + wl_p * ap_ll + 1.0)
    u_lin_r = 0.5 * (we_p * ap_re + wl_p * ap_rl + 1.0)

    t_rem = obs[:, 1095:1096]
    has_t = (t_rem.abs() > 1e-4).to(dt)
    t_real_fut = (60.0 - t_rem) + dts_2d
    in_rng = torch.sigmoid((cfg["res_range_cut"] - dxy) * 8.0)

    phi_s_l = (2.0 * math.pi * cfg["res_freq_hz"]) * t_real_fut
    phi_s_r = phi_s_l + math.pi
    phi_c_l = (2.0 * math.pi * cfg["res_crawl_freq_hz"]) * t_real_fut
    phi_c_r = phi_c_l + math.pi

    k_s, b_s, asym_s = cfg["res_sharp"], cfg["res_bias"], cfg["res_asym"]
    w_s_l = torch.sigmoid(k_s * (torch.sin(phi_s_l) + asym_s * torch.sin(2.0 * phi_s_l) - b_s))
    w_s_r = torch.sigmoid(k_s * (torch.sin(phi_s_r) + asym_s * torch.sin(2.0 * phi_s_r) - b_s))
    w_c_l = torch.sigmoid(k_s * (torch.sin(phi_c_l) + asym_s * torch.sin(2.0 * phi_c_l) - b_s))
    w_c_r = torch.sigmoid(k_s * (torch.sin(phi_c_r) + asym_s * torch.sin(2.0 * phi_c_r) - b_s))

    u_wave_l = (1.0 - is_crawl) * w_s_l + is_crawl * w_c_l
    u_wave_r = (1.0 - is_crawl) * w_s_r + is_crawl * w_c_r

    amp_b = cfg["res_amp_bias"]
    amp_l = torch.sigmoid(raw_act[:, 8:9] * 1.5 + amp_b) * in_rng * has_t
    amp_r = torch.sigmoid(raw_act[:, 14:15] * 1.5 + amp_b) * in_rng * has_t
    u_l = (1.0 - amp_l) * u_lin_l + amp_l * (u_wave_l + 0.14 * ap_le).clamp(0.0, 1.0)
    u_r = (1.0 - amp_r) * u_lin_r + amp_r * (u_wave_r + 0.14 * ap_re).clamp(0.0, 1.0)

    yd = cfg["res_yaw_delay"]
    ys_l = torch.sigmoid(k_s * (torch.sin(phi_s_l - yd) + asym_s * torch.sin(2.0 * (phi_s_l - yd)) - b_s))
    ys_r = torch.sigmoid(k_s * (torch.sin(phi_s_r - yd) + asym_s * torch.sin(2.0 * (phi_s_r - yd)) - b_s))
    yc_l = torch.sigmoid(k_s * (torch.sin(phi_c_l - yd) + asym_s * torch.sin(2.0 * (phi_c_l - yd)) - b_s))
    yc_r = torch.sigmoid(k_s * (torch.sin(phi_c_r - yd) + asym_s * torch.sin(2.0 * (phi_c_r - yd)) - b_s))
    uy_l = (1.0 - amp_l) * u_lin_l + amp_l * ((1.0 - is_crawl) * ys_l + is_crawl * yc_l)
    uy_r = (1.0 - amp_r) * u_lin_r + amp_r * ((1.0 - is_crawl) * ys_r + is_crawl * yc_r)

    dyaw = a[:, 3:4] * cfg["dyaw_scale"] * t_frac + cfg["piston_yaw_couple"] * (
        cfg["res_r_yaw_mult"] * uy_r - uy_l
    ) * in_rng
    dpitch = (
        cfg["dpitch_center"]
        + cfg.get("crawl_dpitch", 0.22) * is_crawl_eff
        + a[:, 4:5] * cfg["dpitch_scale"]
    ) * (0.65 + 0.35 * t_frac)
    droll = a[:, 26:27] * cfg["droll_scale"] * t_frac

    c_dy, s_dy = torch.cos(dyaw), torch.sin(dyaw)
    cz = cos_turn * c_dy - sin_turn * s_dy
    sz = sin_turn * c_dy + cos_turn * s_dy
    cp, sp = torch.cos(dpitch), torch.sin(dpitch)
    cr, sr = torch.cos(droll), torch.sin(droll)

    R_body = torch.stack(
        (cz * cp, cz * sp * sr - sz * cr, cz * sp * cr + sz * sr,
         sz * cp, sz * sp * sr + cz * cr, sz * sp * cr - cz * sr,
         -sp, cp * sr, cp * cr),
        dim=-1,
    ).reshape(B, 5, 1, 3, 3)

    n_flat = neutral_ref.reshape(1, 5, 5, 9)
    n_pos0 = n_flat[..., :3]
    n_rot0 = project_xz_fast(n_flat[..., 3:].reshape(25, 6), eps_ex, eps_ez).reshape(1, 5, 5, 3, 3)
    ref_pos = torch.matmul(n_pos0.unsqueeze(-2), R_body.transpose(-1, -2)).squeeze(-2)
    ref_rot = torch.matmul(R_body, n_rot0)

    w_pt = torch.sigmoid(a[:, 21:26] * 2.5).view(B, 1, 5, 1)
    bf = cfg["body_ref_floor"]
    b_mask = torch.tensor([bf, 1.0, 1.0, bf, bf], device=dev, dtype=dt).view(1, 1, 5, 1)
    w_pt = b_mask + (1.0 - b_mask) * w_pt
    pos_base = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos

    v_fwd_raw = a[:, 0:1] * cfg["v_fwd_scale"] + cfg["v_fwd_bias"]
    v_crawl_max = ((dxy - cfg.get("crawl_standoff_d", 0.55)) * 3.0).clamp(cfg.get("crawl_vmin", 0.05), 2.5)
    v_fwd = (1.0 - is_crawl_eff) * v_fwd_raw + is_crawl_eff * torch.minimum(v_fwd_raw, v_crawl_max)
    v_lat = a[:, 1:2] * cfg["v_lat_scale"]

    crawl_drop_dyn = (ego_h - cfg.get("crawl_pelv_floor", 0.50)).clamp(0.0, 0.20) * cfg.get("crawl_drop_gain", 1.15)
    dz_pelv = a[:, 2:3] * cfg["dz_scale"] + cfg["pelvis_bias"] - crawl_drop_dyn * is_crawl_eff

    dx_all = (v_fwd * dts_2d) * ux + (v_lat * dts_2d) * lx
    dy_all = (v_fwd * dts_2d) * uy + (v_lat * dts_2d) * ly
    p0 = pos_base[:, :, 0, :] + torch.stack((dx_all, dy_all, dz_pelv.expand(B, 5)), dim=-1)

    px_min, px_max = cfg["piston_x_min"], cfg["piston_x_max"]
    r_x_max = px_max + cfg["res_r_x_extra"]
    xl = px_min + u_l * (px_max - px_min)
    xr = (px_min + cfg["piston_r_x_offset"]) + u_r * (r_x_max - px_min)

    du_l_k = torch.cat((u_l[:, 1:2] - u_l[:, 0:1], 0.5 * (u_l[:, 2:5] - u_l[:, 0:3]), u_l[:, 4:5] - u_l[:, 3:4]), dim=1)
    du_r_k = torch.cat((u_r[:, 1:2] - u_r[:, 0:1], 0.5 * (u_r[:, 2:5] - u_r[:, 0:3]), u_r[:, 4:5] - u_r[:, 3:4]), dim=1)
    x_lo_od = max(0.04, px_min - 0.14)
    lg = cfg["res_lead_gain"]
    xl = (xl + lg * du_l_k).clamp(x_lo_od, cfg["res_x_clip_max"])
    xr = (xr + (lg * 1.15) * du_r_k).clamp(x_lo_od, cfg["res_x_clip_max"] + 0.04)

    lat_l = we_p * a[:, 6:7] + wl_p * a[:, 9:10]
    lat_r = we_p * a[:, 12:13] + wl_p * a[:, 15:16]
    yl = cfg["piston_lat_center"] + lat_l * cfg["piston_lat_half"]
    yr = -cfg["piston_lat_center"] - lat_r * cfg["piston_lat_half"]

    # Unified Pelvis-Torso Bullseye Vertical Aim (Standing & Low-Crawler)!
    za_l = we_p * a[:, 7:8] + wl_p * a[:, 10:11]
    za_r = we_p * a[:, 13:14] + wl_p * a[:, 16:17]
    z_min_st = cfg["piston_z_min_stand"]
    z_sc = cfg["piston_z_scale"]
    z_aim_stand = (cfg["piston_z_base"] + (opp_z - 0.58).clamp(-0.06, 0.10) * 0.60).clamp(0.205, 0.27)
    z_stand_l = dz_pelv + (z_aim_stand + za_l * z_sc).clamp(z_min_st, 0.30)
    z_stand_r = dz_pelv + (z_aim_stand + za_r * z_sc).clamp(z_min_st, 0.30)

    opp_dz_c = (opp_z - ego_h).clamp(-0.42, 0.10)
    z_off_cr = cfg.get("crawl_z_off", -0.01)
    z_crawl_l = (opp_dz_c + z_off_cr + za_l * 0.065).clamp(-0.30, 0.10)
    z_crawl_r = (opp_dz_c + z_off_cr + za_r * 0.065).clamp(-0.30, 0.10)
    zl = (1.0 - is_crawl_eff) * z_stand_l + is_crawl_eff * z_crawl_l
    zr = (1.0 - is_crawl_eff) * z_stand_r + is_crawl_eff * z_crawl_r

    p1 = torch.stack((dx_all + xl * ux + yl * lx, dy_all + xl * uy + yl * ly, zl), dim=-1)
    p2 = torch.stack((dx_all + xr * ux + yr * lx, dy_all + xr * uy + yr * ly, zr), dim=-1)

    la_off = a[:, 17:19] * cfg["ankle_xy_scale"]
    ra_off = a[:, 19:21] * cfg["ankle_xy_scale"]
    ankle_z_lift = ((-dz_pelv).clamp_min(0.0) * cfg["ankle_lift_gain"]).expand(B, 5)
    fsb = cfg["foot_stagger_bias"]
    la_fx = (la_off[:, 0:1] - fsb) * ux + (la_off[:, 1:2] + 0.04) * lx
    la_fy = (la_off[:, 0:1] - fsb) * uy + (la_off[:, 1:2] + 0.04) * ly
    ra_fx = (ra_off[:, 0:1] + fsb) * ux + (ra_off[:, 1:2] - 0.04) * lx
    ra_fy = (ra_off[:, 0:1] + fsb) * uy + (ra_off[:, 1:2] - 0.04) * ly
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
    rot_h = project_xz_fast(all_r6.reshape(B * 25, 6), eps_ex, eps_ez).reshape(B, 5, 5, 3, 3)

    pos_p = torch.matmul(pos_h.reshape(B, 25, 3), R_p2h).reshape(B, 5, 5, 3)
    rot_p = torch.matmul(R_h2p[:, None, None, :, :], rot_h)
    out = torch.cat((pos_p, rot_p[..., :, 0], rot_p[..., :, 2]), dim=-1).reshape(B, 225)
    return fast_proj_225(out, eps_ex, eps_ez)
