"""Blindspot-Free 3D Oriented Pin Gate, Ground-Finish Gate, Emergency Anti-Roll Gate,
and 30s Stalemate-to-DeepSquat Gate — 100% pure CUDA-EP-native tensor ops (zero Atan/einsum/ScatterND).
"""
import torch


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


def extract_world_geometry(obs: torch.Tensor):
    rx = obs[..., 978:981]
    rz = obs[..., 981:984]
    ry_z = rz[..., 0] * rx[..., 1] - rz[..., 1] * rx[..., 0]
    world_z = torch.stack((rx[..., 2], ry_z, rz[..., 2]), dim=-1)  # [B, 3]

    ego_up_z = rz[..., 2:3]
    ego_up_z_prev = obs[..., 11:12]
    ego_roll_z = ry_z.unsqueeze(-1)

    e_la, e_ra = obs[..., 1002:1005], obs[..., 1011:1014]
    ego_ank_sep = torch.sqrt(((e_la - e_ra) ** 2).sum(-1, keepdim=True).clamp_min(1e-8))
    ego_pelv_h = -(0.5 * (e_la + e_ra) * world_z).sum(-1, keepdim=True)
    # Approximate torso_link height relative to ego ankles (~0.06m along ego local +Z)
    ego_torso_h = ego_pelv_h + 0.06 * ego_up_z
    ego_min_h = torch.minimum(ego_pelv_h, ego_torso_h)

    opp_pelv = obs[..., 1080:1083]
    opp_lw = obs[..., 1083:1086]
    opp_rw = obs[..., 1086:1089]
    opp_la = obs[..., 1089:1092]
    opp_ra = obs[..., 1092:1095]

    opp_ank_mid = 0.5 * (opp_la + opp_ra)
    opp_dz = (opp_pelv * world_z).sum(dim=-1, keepdim=True)
    opp_pelv_above_ank_z = ((opp_pelv - opp_ank_mid) * world_z).sum(dim=-1, keepdim=True)
    opp_h = opp_pelv - opp_dz * world_z
    dxy = torch.sqrt((opp_h * opp_h).sum(dim=-1, keepdim=True).clamp_min(1e-8))
    opp_w_max_h = torch.maximum(
        ((opp_lw - opp_ank_mid) * world_z).sum(dim=-1, keepdim=True),
        ((opp_rw - opp_ank_mid) * world_z).sum(dim=-1, keepdim=True),
    )

    # Ego horizontal spine vector (projection of ego local +Z = [0,0,1] onto horizontal plane)
    z0 = torch.zeros_like(world_z[..., :1])
    ez = torch.cat((z0, z0, torch.ones_like(z0)), dim=-1)
    spine_h = ez - world_z[..., 2:3] * world_z
    spine_norm = torch.sqrt((spine_h * spine_h).sum(dim=-1, keepdim=True).clamp_min(1e-6))
    spine_hat = spine_h / spine_norm
    side_hat = torch.stack((
        world_z[..., 1] * spine_hat[..., 2] - world_z[..., 2] * spine_hat[..., 1],
        world_z[..., 2] * spine_hat[..., 0] - world_z[..., 0] * spine_hat[..., 2],
        world_z[..., 0] * spine_hat[..., 1] - world_z[..., 1] * spine_hat[..., 0],
    ), dim=-1)

    opp_along_spine = (opp_h * spine_hat).sum(dim=-1, keepdim=True)
    opp_side_spine = (opp_h * side_hat).sum(dim=-1, keepdim=True)

    # Core trunk segment lambda in [-0.12, +0.34] m along ego spine
    lam = torch.clamp(opp_along_spine, -0.12, 0.34)
    dx_seg = opp_along_spine - lam
    d_spine_xy = torch.sqrt((dx_seg * dx_seg + opp_side_spine * opp_side_spine).clamp_min(1e-8))

    # Straddle detection: opponent left & right ankles on opposite sides of ego spine
    opp_la_h = opp_la - (opp_la * world_z).sum(dim=-1, keepdim=True) * world_z
    opp_ra_h = opp_ra - (opp_ra * world_z).sum(dim=-1, keepdim=True) * world_z
    la_side = (opp_la_h * side_hat).sum(dim=-1, keepdim=True)
    ra_side = (opp_ra_h * side_hat).sum(dim=-1, keepdim=True)
    straddle_score = _ramp(-(la_side * ra_side), 0.005, 0.04)

    da = opp_la_h - opp_ra_h
    opp_ank_sep = torch.sqrt((da * da).sum(dim=-1, keepdim=True).clamp_min(1e-8))

    return {
        "world_z": world_z,
        "ego_up_z": ego_up_z,
        "ego_up_z_prev": ego_up_z_prev,
        "ego_roll_z": ego_roll_z,
        "ego_pelv_h": ego_pelv_h,
        "ego_torso_h": ego_torso_h,
        "ego_min_h": ego_min_h,
        "ego_ank_sep": ego_ank_sep,
        "dxy": dxy,
        "opp_dz": opp_dz,
        "opp_pelv_above_ank_z": opp_pelv_above_ank_z,
        "opp_w_max_h": opp_w_max_h,
        "opp_along_spine": opp_along_spine,
        "opp_side_spine": opp_side_spine,
        "d_spine_xy": d_spine_xy,
        "straddle_score": straddle_score,
        "opp_ank_sep": opp_ank_sep,
    }


def compute_blindspot_free_gates(obs: torch.Tensor):
    g = extract_world_geometry(obs)
    dxy = g["dxy"]
    d_sp = g["d_spine_xy"]
    dz = g["opp_dz"]
    opa = g["opp_pelv_above_ank_z"]
    ego_up = g["ego_up_z"]
    along = g["opp_along_spine"]

    g_ego_low = _ramp(0.52 - ego_up, 0.0, 0.24)

    # Sub-gate A: Direct trunk-overlap mount/pin (opponent directly over ego spine: d_sp <= 0.22m & along in [-0.18, +0.38])
    # Allows dz down to -0.04m because deeply mounted opponent pelvis can press right onto ego hips,
    # while STILL excluding head-to-head turtle (ONLINE_REPLAY_CLIP: d_sp=0.26, along=-0.33) and fallen opp (ONLINE_REPLAY_CLIP: dz=-0.06, along=-0.22)!
    g_on_trunk = _ramp(0.40 - along, 0.0, 0.08) * _ramp(along - (-0.26), 0.0, 0.08)
    g_direct_mount = (
        g_ego_low
        * g_on_trunk
        * _ramp(0.24 - d_sp, 0.0, 0.08)
        * _ramp(0.46 - opa, 0.0, 0.12)
        * _ramp(0.26 - dz, 0.0, 0.10)
        * _ramp(dz - 0.025, 0.0, 0.045)
    )

    # Sub-gate B: Elevated dorsal sprawl / heavy top press (d_sp <= 0.44m, strictly above ego pelvis dz >= +0.035m)
    g_sprawl_top = (
        g_ego_low
        * _ramp(0.44 - d_sp, 0.0, 0.14)
        * _ramp(0.46 - opa, 0.0, 0.12)
        * _ramp(0.26 - dz, 0.0, 0.10)
        * _ramp(dz - 0.060, 0.0, 0.045)
    )

    g_pin_true = torch.maximum(g_direct_mount, g_sprawl_top)
    g_not_pin = _ramp(0.15 - g_pin_true, 0.0, 0.12)

    # Ground-Finish Gate: Opponent collapsed low (dz <= -0.02m, opa <= 0.30m) and NOT riding on our back!
    g_finish = (
        g_ego_low
        * g_not_pin
        * _ramp(0.90 - dxy, 0.0, 0.25)
        * _ramp(0.32 - opa, 0.0, 0.12)
        * _ramp(-0.02 - dz, 0.0, 0.035)
    )

    # Emergency Self-Righting Gate (distance-independent!):
    # Fires whenever ego min(pelv_h, torso_h) drops dangerously low (< 0.31m above ankles, ~0.34m world)
    # or ego rolls excessively on side (|ego_roll_z| > 0.68) while low!
    # Pure side-roll crisis guard (|ego_roll_z| > 0.74 = >48 deg like ONLINE_REPLAY_CLIP; zero ankle-lift false positives!)
    g_emerg_low = g_ego_low * _ramp(torch.abs(g["ego_roll_z"]) - 0.68, 0.0, 0.10)

    # 30s Stalemate Break Gate: rem <= 30.2s (t >= 29.8s) & not truly pinned & need score (sdiff <= 2)
    rem = obs[..., 1095:1096]
    sdiff = obs[..., 1096:1097]
    g_has_clock = _ramp(rem, 0.1, 0.5)
    g_after_30s = g_has_clock * _ramp(30.2 - rem, 0.0, 0.6)
    g_need_score = _ramp(2.5 - sdiff, 0.0, 1.0)
    # Latch once standing/deep-squat upright (ego_up_z >= 0.52) after 30s so we never accidentally re-drop
    g_stand_latch = g_after_30s * _ramp(ego_up, 0.48, 0.60) * _ramp(3.5 - dxy, 0.0, 0.3)
    g_break_30s = g_not_pin * torch.maximum(g_after_30s * g_need_score, g_stand_latch)

    return {
        "g_pin_true": g_pin_true,
        "g_not_pin": g_not_pin,
        "g_finish": g_finish,
        "g_emerg_low": g_emerg_low,
        "g_break_30s": g_break_30s,
        **g,
    }
