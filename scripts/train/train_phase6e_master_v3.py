"""Phase 6E: Unified Master Polish for 4A_unified_v9_splay_v3_champ.onnx.

Combines all 4 approved v3 pillars with exact train-to-ONNX parity:
  1. 100% Frozen Phase 6A Dynamic Anti-Collision Figure-8 Head-Down Splay H1 (s_50_50.pt, KO80=7/80)
  2. 100% Frozen 3D Blindspot-Free Back-Pin Escape H2 (PINS64 = 92.2% non-loss)
  3. Exact G1 anti-backtilt g_sq + post-30s g_emg_eff = g_emg * (1 - g_brk) hijack fix
  4. v15j-m200 Resonance-Drive 5-Frame Curved Dual-Piston Jab (2.85Hz stand / 2.45Hz crawl) +
     Safe-Floor Proportional Anti-Crawler Crouch & Standoff + Unified Pelvis-Torso Bullseye Aim +
     Prone-Rise Anchored H3 + True 29.6s Settled Splay Resets across the 6-Class Opponent Pool:
       [0:24]    4A_Crawler (active 0.37m crawler)
       [24:36]   v2-stable low-splay posture (0.34m ultra-low crawler/pancake target)
       [36:52]   FastPunch v10n
       [52:76]   v14m-m180 (historical high-score resonance boxer)
       [76:92]   V2-96 (8) + Terminal-32 (8)
       [92:108]  Standing (bullseye & 2.85Hz straight-jab calibration)
       [108:128] Frozen v2-stable live post-30s self-play
"""
import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing"),
]

import fast_punch_contacts
from export_splay_v2_stable import SplayV2StableFusedV9
from gate_geometry import _ramp, compute_blindspot_free_gates
from holoboxing.data.common import write_json
from holoboxing.training.export import load_policy
from holoboxing.training.rsl_rl.modules.actor_critic import mlp
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v9_deepsquat import load_v9_policy
from train_phase3_specialist_ppo import (
    CRAWLER_4A_PT,
    T32_PT,
    V10N_PT,
    V2C_PT,
    _resolve_opp_ckpt,
    compute_roll_abs,
)
from train_phase5f_antifall_supine import inject_knockdown_crisis_states
from unified_policy import UnifiedV9Policy, fast_proj_225, load_unified_policy, make_boxing_env, save_unified_policy
from v3_piston_jab_policy import (
    V15J_CKPT,
    compose_v15j_resonance_punch,
    extract_v15j_features,
    graft_v15j_into_unified_v9,
)

V14M_PT = BASE / "outputs/fast-punch-v1/rl-v14m-od27-sledge/model_180.pt"


def compute_g_brk_exact(obs: torch.Tensor, gates: dict) -> torch.Tensor:
    """100% exact SplayChampFusedV9 / SplayV3PistonJabFusedV9 g_brk."""
    rem = obs[..., 1095:1096]
    g_rush = (
        _ramp(rem, -0.1, 0.4)
        * _ramp(56.0 - rem, 0.0, 0.5)
        * _ramp(0.54 - gates["dxy"], 0.0, 0.08)
        * _ramp(gates["opp_dz"] - 0.065, 0.0, 0.035)
        * _ramp(gates["opp_pelv_above_ank_z"] - 0.21, 0.0, 0.05)
    )
    g_cdown = (
        _ramp(rem, -0.1, 0.4)
        * _ramp(56.0 - rem, 0.0, 0.5)
        * _ramp(gates["ego_up_z"] - 0.48, 0.0, 0.12)
        * _ramp(3.5 - gates["dxy"], 0.0, 0.3)
    )
    return gates["g_not_pin"] * torch.maximum(
        torch.maximum(gates["g_break_30s"], g_cdown), g_rush
    )


class Phase6CAgent(nn.Module):
    def __init__(self, policy: UnifiedV9Policy, v15j_cfg: dict):
        super().__init__()
        self.policy = policy
        self.v15j_cfg = v15j_cfg
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in self.policy.h3_net.parameters():
            p.requires_grad_(True)
        for p in self.policy.h3_punch_net.parameters():
            p.requires_grad_(True)

        self.act_dim = 123 + 27
        init_stds = [0.042] * 32 + [0.095] * 91 + [0.068] * 27
        self.critic = mlp(1095 + 2, 1, (512, 256, 128))
        self.log_std = nn.Parameter(torch.tensor([math.log(s) for s in init_stds], dtype=torch.float32))

    def get_mean_and_val(self, obs: torch.Tensor):
        z = self.policy.normalize_obs(obs)
        info = extract_v15j_features(obs, self.v15j_cfg["clock_freqs"])
        t_norm = (obs[:, 1095:1096] / 60.0).clamp(0.0, 1.0)
        s_norm = (obs[:, 1096:1097] / 10.0).clamp(-2.0, 2.0)
        val = self.critic(torch.cat([z, t_norm, s_norm], dim=-1)).squeeze(-1)
        m3 = self.policy.h3_net(z)
        mp = self.policy.h3_punch_net(info["feat"])
        return torch.cat([m3, mp], dim=-1), val, z, info

    def compose_c225(self, obs: torch.Tensor, raw: torch.Tensor, z: torch.Tensor, info: dict):
        p = self.policy
        gates = compute_blindspot_free_gates(obs)
        with torch.no_grad():
            y1, _ = p.compose_head1_from_raw(p.h1_net(z))
            y2, _ = p.compose_head2_from_raw(p.h2_net(z))

        r3 = raw[:, :123]
        rp = raw[:, 123:]
        y_dec3 = p._decode_latent(r3[:, :32])
        a3 = torch.sigmoid(r3[:, 122:123])
        y3_raw = p._apply_ramp_residual((1.0 - a3) * y_dec3 + a3 * p.neutral_ref, r3[:, 32:122], p.h3_scale_45)
        y3_punch = compose_v15j_resonance_punch(
            obs, y_dec3, rp, info, self.v15j_cfg, p.neutral_ref, p.eps_ex, p.eps_ez
        )

        g_sq = (
            _ramp(gates["ego_up_z"], 0.58, 0.72)
            * _ramp(gates["ego_pelv_h"], 0.14, 0.28)
            * _ramp(0.34 - obs[..., 980:981], 0.0, 0.16)
        )
        y3 = fast_proj_225((1.0 - g_sq) * y3_raw + g_sq * y3_punch, p.eps_ex, p.eps_ez)

        rem = obs[..., 1095:1096]
        r14 = _ramp(30.2 - rem, 0.0, 0.6)
        post30_horz = 1.0 - r14 * _ramp(gates["opp_pelv_above_ank_z"] - 0.34, 0.0, 0.05)
        g_ego_low = _ramp(0.52 - gates["ego_up_z"], 0.0, 0.24)
        g_on_trunk = _ramp(0.40 - gates["opp_along_spine"], 0.0, 0.08) * _ramp(gates["opp_along_spine"] + 0.26, 0.0, 0.08)
        g_direct_mount = (
            g_ego_low * g_on_trunk
            * _ramp(0.24 - gates["d_spine_xy"], 0.0, 0.08)
            * _ramp(0.46 - gates["opp_pelv_above_ank_z"], 0.0, 0.12)
            * _ramp(0.26 - gates["opp_dz"], 0.0, 0.10)
            * _ramp(gates["opp_dz"] - 0.025, 0.0, 0.045)
        )
        g_sprawl_top = (
            g_ego_low
            * _ramp(0.44 - gates["d_spine_xy"], 0.0, 0.14)
            * _ramp(0.46 - gates["opp_pelv_above_ank_z"], 0.0, 0.12)
            * _ramp(0.26 - gates["opp_dz"], 0.0, 0.10)
            * _ramp(gates["opp_dz"] - 0.060, 0.0, 0.045)
        )
        g_pin = torch.maximum(g_direct_mount, g_sprawl_top * post30_horz)
        g_not_pin = _ramp(0.15 - g_pin, 0.0, 0.12)
        g_fin = g_not_pin * (
            _ramp(0.52 - gates["ego_up_z"], 0.0, 0.24)
            * _ramp(0.90 - gates["dxy"], 0.0, 0.25)
            * _ramp(0.32 - gates["opp_pelv_above_ank_z"], 0.0, 0.12)
            * _ramp(-0.02 - gates["opp_dz"], 0.0, 0.035)
        )
        g_emg = gates["g_emerg_low"]
        g_rush = (
            _ramp(rem, -0.1, 0.4) * _ramp(56.0 - rem, 0.0, 0.5)
            * _ramp(0.54 - gates["dxy"], 0.0, 0.08)
            * _ramp(gates["opp_dz"] - 0.065, 0.0, 0.035)
            * _ramp(gates["opp_pelv_above_ank_z"] - 0.21, 0.0, 0.05)
        )
        g_cdown = (
            _ramp(rem, -0.1, 0.4) * _ramp(56.0 - rem, 0.0, 0.5)
            * _ramp(gates["ego_up_z"] - 0.48, 0.0, 0.12)
            * _ramp(3.5 - gates["dxy"], 0.0, 0.3)
        )
        g_brk_30s = _ramp(rem, -0.1, 0.4) * _ramp(30.2 - rem, 0.0, 0.6) * _ramp(2.5 - obs[..., 1096:1097], 0.0, 1.0)
        g_brk = g_not_pin * torch.maximum(torch.maximum(g_brk_30s, g_cdown), g_rush)
        g_emg_eff = g_emg * (1.0 - g_brk)
        w_esc = (g_pin + g_emg_eff - g_pin * g_emg_eff).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        y = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, p.eps_ex, p.eps_ez)
        return y, gates, g_sq

    def act_and_value(self, obs: torch.Tensor):
        mean, val, z, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.018, 0.20)
        raw = mean + std * torch.randn_like(mean)
        y, gates, g_sq = self.compose_c225(obs, raw, z, info)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        return y, raw, logp, val, gates, g_sq

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        mean, val, z, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.018, 0.20)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val, mean[:, :123], mean[:, 123:], z, info


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=BASE / "outputs/unified-v9/phase6c/soups/s_03_65.pt")
    ap.add_argument("--crawl-vmin", type=float, default=0.05)
    ap.add_argument("--punch-init-ckpt", type=Path, default=None)
    ap.add_argument("--v2-opp-ckpt", type=Path, default=BASE / "outputs/unified-v9/phase5f/p5f_5/best.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr-h3", type=float, default=5.0e-5)
    ap.add_argument("--lr-punch", type=float, default=4.5e-5)
    ap.add_argument("--z-scale", type=float, default=0.035)
    ap.add_argument("--crawl-pelv-floor", type=float, default=0.50)
    ap.add_argument("--crawl-dpitch", type=float, default=0.22)
    ap.add_argument("--crawl-standoff-d", type=float, default=0.64)
    ap.add_argument("--crawl-z-off", type=float, default=-0.01)
    ap.add_argument("--bullseye-w", type=float, default=60.0)
    ap.add_argument("--cr-hit-w", type=float, default=165.0)
    ap.add_argument("--v15j-anc-stand", type=float, default=0.75)
    ap.add_argument("--v15j-anc-crawl", type=float, default=0.04)
    ap.add_argument("--rise-anc-w", type=float, default=1.8)
    ap.add_argument("--ko-loss-w", type=float, default=-1350.0)
    ap.add_argument("--seed", type=int, default=9301)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pol, ck = load_unified_policy(args.init_ckpt, device=device)
    prior_path = Path(ck["prior_path"])

    pol_v2_src, _ = load_unified_policy(args.v2_opp_ckpt, device=device)
    # Use p5f_5 h3_net as crisp prone-to-stand rise anchor (proven at dxy=0.4..2.2m!)
    h3_rise_ref = copy.deepcopy(pol_v2_src.h3_net).to(device).eval()
    for p in h3_rise_ref.parameters():
        p.requires_grad_(False)

    # Keep frozen s_03_65 h3_net & h3_punch_net as standing-boxer anchors (4W/0D/0L on v14m & v15j!)
    s03_h3_ref = copy.deepcopy(pol.h3_net).to(device).eval()
    for p in s03_h3_ref.parameters():
        p.requires_grad_(False)
    v15j_init = copy.deepcopy(pol.h3_punch_net).to(device).eval()
    for p in v15j_init.parameters():
        p.requires_grad_(False)

    v15j_cfg = dict(ck["meta"]["v15j_cfg"])
    v15j_cfg["crawl_pelv_floor"] = float(args.crawl_pelv_floor)
    v15j_cfg["crawl_dpitch"] = float(args.crawl_dpitch)
    v15j_cfg["crawl_drop_thresh"] = 0.455
    v15j_cfg["crawl_standoff_d"] = float(args.crawl_standoff_d)
    v15j_cfg["crawl_z_off"] = float(args.crawl_z_off)
    v15j_cfg["crawl_vmin"] = float(args.crawl_vmin)
    pol.v15j_cfg = v15j_cfg
    v2_self = SplayV2StableFusedV9(pol_v2_src.eval(), gate_mode="G1").to(device).eval()
    for p in v2_self.parameters():
        p.requires_grad_(False)

    agent = Phase6CAgent(pol, v15j_cfg).to(device)

    N, H = args.num_envs, args.horizon
    assert N == 128
    rt_dir = args.out_dir / f".rt_{os.getpid()}"
    env, neutral = make_boxing_env(N, 620, rt_dir, seed=args.seed, device=device)
    fh = float(env.physics.floor_height)

    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")
    i_lw = BODY_NAMES.index("left_wrist_yaw_link")
    i_rw = BODY_NAMES.index("right_wrist_yaw_link")

    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_cp_ap = load_policy(BASE / "outputs/crawl-prior-v3-antipin-v2/ap2-champ-60/model_384.pt").to(device).eval()
    opp_cp_wk = load_policy(BASE / "outputs/crawl-prior-v3-antipin-v2/ap2-whipko-60/model_384.pt").to(device).eval()
    opp_sw3 = load_policy(BASE / "outputs/sweep-v1/rl-v3-exact-vs-v2-96/model_512.pt").to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)
    opp_v14m = load_v9_policy(V14M_PT, device=device)
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    env.physics.substep = lambda: (orig_sub(), observer.observe())
    env.physics.reset = lambda ids: (orig_res(ids), observer.reset(ids))

    # Harvest authentic settled t=29.6s splay states (120 steps = 2.4s calm figure-8 splay)!
    t_harv = time.monotonic()
    obs_h = env.reset()
    with torch.no_grad():
        for st_h in range(120):
            oa_h = obs_h["robot_A"]["task_policy"].clone()
            ob_h = obs_h["robot_B"]["task_policy"].clone()
            oa_h[:, 1095] = 55.0 - st_h * DT
            ob_h[:, 1095] = 55.0 - st_h * DT
            z_a = pol.normalize_obs(oa_h)
            y1_a, _ = pol.compose_head1_from_raw(pol.h1_net(z_a))
            act_bh = neutral.expand(N, -1).clone()
            act_bh[0:12] = opp_cr(ob_h[0:12])
            act_bh[12:24] = opp_cp_ap(ob_h[12:24])
            act_bh[24:36] = opp_cp_wk(ob_h[24:36])
            act_bh[36:46] = opp_sw3(ob_h[36:46])
            act_bh[46:54] = v2_self(ob_h[46:54])
            act_bh[54:68] = opp_v10n(ob_h[54:68])
            act_bh[68:88] = opp_v14m(ob_h[68:88])
            act_bh[88:95] = opp_v2(ob_h[88:95])
            act_bh[95:102] = opp_t32(ob_h[95:102])
            act_bh[114:128] = v2_self(ob_h[114:128])
            obs_h, _, _, _ = env.step({"robot_A": y1_a, "robot_B": act_bh})
    settled_qpos = wp.to_torch(env.physics.data.qpos).clone()
    settled_qvel = wp.to_torch(env.physics.data.qvel).clone()
    # Filter out any rare pre-settled terminated env by replacing with env 92 (calm settled splay)
    bp_harv = env.scene["robot_A"].data.body_pos_w[:, i_pelv, 2] - fh
    bad_h = (bp_harv < 0.28) | (bp_harv > 0.45)
    if bad_h.any():
        settled_qpos[bad_h, : settled_qpos.shape[1] // 2] = settled_qpos[102, : settled_qpos.shape[1] // 2]
        settled_qvel[bad_h] = 0.0
    print(f"[Phase 6E] Harvested settled splay bank in {time.monotonic()-t_harv:.1f}s (bad={int(bad_h.sum().item())})", flush=True)

    ep_step = torch.zeros(N, device=device)
    clock_offset = torch.zeros(N, device=device)
    ep_score_a = torch.zeros(N, device=device)
    ep_score_b = torch.zeros(N, device=device)
    stood_up_flag = torch.zeros(N, dtype=torch.bool, device=device)
    is_sup_drill = torch.zeros(N, dtype=torch.bool, device=device)
    dwell_cnt = torch.zeros(N, device=device)
    orig_env_reset = env._reset

    def custom_reset(ids):
        orig_env_reset(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        ep_score_a[ids] = 0.0
        ep_score_b[ids] = 0.0
        stood_up_flag[ids] = False
        is_sup_drill[ids] = False
        dwell_cnt[ids] = 0.0

        u = torch.rand(len(ids), device=device)
        can_sup = (ids < 102) | (ids >= 114)
        m_sup = (u >= 0.82) & can_sup
        m_rise = (~m_sup) & (u < 0.46)

        offs = torch.where(
            m_sup,
            34.0 + 6.0 * torch.rand_like(u),
            torch.where(m_rise, 29.55 + 0.35 * torch.rand_like(u), 31.5 + 4.5 * torch.rand_like(u)),
        )
        clock_offset[ids] = offs

        qp = wp.to_torch(env.physics.data.qpos)
        qv = wp.to_torch(env.physics.data.qvel)
        qi1 = qp.shape[1] // 2
        need_fwd = False

        # 1) Inject authentic 29.6s settled splay states for immediate 30s breakout rise + combat!
        r_ids = ids[m_rise]
        if len(r_ids) > 0:
            qp[r_ids] = settled_qpos[r_ids]
            qv[r_ids] = settled_qvel[r_ids] * 0.25
            # Place opponent at realistic 30s standoff [0.75..1.75m] in front of robot_A!
            dist_r = 0.65 + 1.50 * torch.rand(len(r_ids), device=device)
            ang_r = (torch.rand(len(r_ids), device=device) - 0.5) * 0.50
            qp[r_ids, qi1 + 0] = qp[r_ids, 0] + dist_r * torch.cos(ang_r)
            qp[r_ids, qi1 + 1] = qp[r_ids, 1] + dist_r * torch.sin(ang_r)
            need_fwd = True

        # 2) Inject side/supine/backward-tip knockdown recovery drills
        sup_ids = ids[m_sup]
        if len(sup_ids) > 0:
            inject_knockdown_crisis_states(env, sup_ids, device)
            is_sup_drill[sup_ids] = True

        # 3) Place Standing calibration targets [92:108] in prime jab range (0.70..1.30m)
        st_ids = ids[(ids >= 102) & (ids < 114) & (~m_rise)]
        if len(st_ids) > 0:
            qp[st_ids, qi1 + 0] = qp[st_ids, 0] + 0.70 + 0.60 * torch.rand(len(st_ids), device=device)
            qp[st_ids, qi1 + 1] = qp[st_ids, 1] + (torch.rand(len(st_ids), device=device) - 0.5) * 0.20
            qv[st_ids] = 0.0
            need_fwd = True

        # 3b) Place active 4A_Crawler [0:24 & ~m_rise & ~m_sup] at 0.80..1.50m for dense low-crawler jab drills
        cr_ids = ids[(ids < 46) & (~m_rise) & (~m_sup)]
        if len(cr_ids) > 0:
            qp[cr_ids, qi1 + 0] = qp[cr_ids, 0] + 0.80 + 0.70 * torch.rand(len(cr_ids), device=device)
            qp[cr_ids, qi1 + 1] = qp[cr_ids, 1] + (torch.rand(len(cr_ids), device=device) - 0.5) * 0.30
            need_fwd = True

        # 4) For upright low-splay crawler drills [24:36 & ~m_rise & ~m_sup], initialize B in settled splay!
        low_b_ids = ids[(ids >= 46) & (ids < 54) & (~m_rise) & (~m_sup)]
        if len(low_b_ids) > 0:
            qp[low_b_ids, qi1:] = settled_qpos[low_b_ids, qi1:]
            qp[low_b_ids, qi1 + 0] = qp[low_b_ids, 0] + 0.72 + 0.65 * torch.rand(len(low_b_ids), device=device)
            qp[low_b_ids, qi1 + 1] = qp[low_b_ids, 1] + (torch.rand(len(low_b_ids), device=device) - 0.5) * 0.25
            qv[low_b_ids, settled_qvel.shape[1] // 2 :] = 0.0
            need_fwd = True

        if need_fwd:
            env.physics.targets[ids] = qp[ids][:, env.physics.qi]
            env.physics.forward()
            env._state()

    env._reset = custom_reset

    opt = torch.optim.Adam([
        {"params": agent.critic.parameters(), "lr": args.lr_h3 * 3.0},
        {"params": [agent.log_std], "lr": args.lr_h3},
        {"params": pol.h3_net.parameters(), "lr": args.lr_h3},
        {"params": pol.h3_punch_net.parameters(), "lr": args.lr_punch},
    ])
    base_lrs = [pg["lr"] for pg in opt.param_groups]

    obs_dict = env.reset()
    obs_buf = torch.zeros((H, N, 1097), device=device)
    act_buf = torch.zeros((H, N, agent.act_dim), device=device)
    logp_buf = torch.zeros((H, N), device=device)
    val_buf = torch.zeros((H, N), device=device)
    rew_buf = torch.zeros((H, N), device=device)
    done_buf = torch.zeros((H, N), device=device)
    opp_ph_buf = torch.zeros((H, N), device=device)
    prev_ph = torch.full((N,), 0.72, device=device)
    prev_upz = torch.full((N,), 0.95, device=device)
    prev_fwdz = torch.zeros(N, device=device)
    prev_roll = torch.zeros(N, device=device)
    prev_eph = torch.full((N,), 0.45, device=device)
    prev_dxy = torch.full((N,), 2.0, device=device)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    for it in range(1, args.updates + 1):
        frac = 1.0 - (it - 1) / max(args.updates, 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * (0.20 + 0.80 * frac)

        it_rew = 0.0
        it_ha = it_ha_bull = it_ha_cr = it_hb = it_kow = it_kol = it_kol_n = 0
        it_rose = 0
        glat_l, upz_l = [], []

        with torch.no_grad():
            for st in range(H):
                observer.begin_control_step()
                t_el = clock_offset + ep_step * DT
                t_rem = (60.0 - t_el).clamp(0.0, 60.0)
                oa = obs_dict["robot_A"]["task_policy"].clone()
                ob = obs_dict["robot_B"]["task_policy"].clone()
                oa[:, 1095] = t_rem
                oa[:, 1096] = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
                ob[:, 1095] = t_rem
                ob[:, 1096] = (ep_score_b - ep_score_a).clamp(-15.0, 15.0)

                c225_a, raw_a, lp_a, val_a, gates_a, _ = agent.act_and_value(oa)

                act_b = neutral.expand(N, -1).clone()
                act_b[0:12] = opp_cr(ob[0:12])
                act_b[12:24] = opp_cp_ap(ob[12:24])
                act_b[24:36] = opp_cp_wk(ob[24:36])
                act_b[36:46] = opp_sw3(ob[36:46])
                ob_low = ob[46:54].clone()
                ob_low[:, 1095] = 45.0
                act_b[46:54] = v2_self(ob_low)
                act_b[54:68] = opp_v10n(ob[54:68])
                act_b[68:88] = opp_v14m(ob[68:88])
                act_b[88:95] = opp_v2(ob[88:95])
                act_b[95:102] = opp_t32(ob[95:102])
                # [102:114] Standing target (neutral)
                act_b[114:128] = v2_self(ob[114:128])

                next_obs, _, done_env, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                ep_step.add_(1.0)
                max_f, imp = observer.finish_control_step()
                invalid = infos["invalid_envs"]
                valid = ~invalid
                counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                counts[invalid] = 0.0
                ha, hb = counts[:, 0], counts[:, 1]
                ep_score_a += ha
                ep_score_b += hb
                ko_a = (infos["robot_A"]["terminated"] & valid).float()
                ko_b = (infos["robot_B"]["terminated"] & valid).float()

                bp_a = env.scene["robot_A"].data.body_pos_w
                bp_b = env.scene["robot_B"].data.body_pos_w
                ph_a = bp_a[:, i_pelv, 2] - fh
                th_a = bp_a[:, i_torso, 2] - fh
                min_h = torch.minimum(ph_a, th_a)
                ph_b = bp_b[:, i_pelv, 2] - fh
                diff_xy = bp_b[:, i_pelv, :2] - bp_a[:, i_pelv, :2]
                dxy = diff_xy.norm(dim=-1).clamp_min(1e-5)

                p_core_b = 0.5 * (bp_b[:, i_pelv, :] + bp_b[:, i_torso, :])
                d_lw_core = (bp_a[:, i_lw, :] - p_core_b).norm(dim=-1)
                d_rw_core = (bp_a[:, i_rw, :] - p_core_b).norm(dim=-1)
                d_core = torch.minimum(d_lw_core, d_rw_core)
                bull_gate = ((0.32 - d_core) / 0.14).clamp(0.0, 1.0)

                u_opp = diff_xy / dxy.unsqueeze(-1)
                t_lat = torch.stack((-u_opp[:, 1], u_opp[:, 0]), dim=-1)
                lw_lat = ((bp_a[:, i_lw, :2] - bp_a[:, i_pelv, :2]) * t_lat).sum(dim=-1).abs()
                rw_lat = ((bp_a[:, i_rw, :2] - bp_a[:, i_pelv, :2]) * t_lat).sum(dim=-1).abs()
                glove_lat = 0.5 * (lw_lat + rw_lat)

                oa_next = next_obs["robot_A"]["task_policy"]
                upz = oa_next[:, 983]
                fwdz = oa_next[:, 980]
                roll_abs = compute_roll_abs(oa_next)
                e_ph = gates_a["ego_pelv_h"].squeeze(-1)

                hand_imp_a = imp[:, :6].sum(dim=-1)
                hand_f_a = max_f[:, :6].max(dim=-1).values
                in_contact = hand_f_a > 25.0
                dwell_cnt = torch.where(in_contact, dwell_cnt + 1.0, torch.zeros_like(dwell_cnt))
                dwell_pen = (dwell_cnt >= 2.0).float()

                opp_is_low = (ph_b < 0.45).float()
                pre30 = (t_rem > 30.0).float()
                post30 = 1.0 - pre30
                sup_f = is_sup_drill.float()
                norm_f = 1.0 - sup_f

                now_up = (post30 > 0.5) & (upz >= 0.72) & (ph_a >= 0.46) & (e_ph >= 0.18) & (fwdz < 0.22)
                first_rose = now_up & (~stood_up_flag)
                stood_up_flag = stood_up_flag | now_up
                it_rose += int(first_rose.sum().item())

                dph = (ph_a - prev_ph).clamp(-0.08, 0.08)
                dup = (upz - prev_upz).clamp(-0.12, 0.12)
                dfwd_fix = (prev_fwdz - fwdz).clamp(-0.12, 0.12)
                droll_fix = (prev_roll - roll_abs).clamp(-0.12, 0.12)
                deph = (e_ph - prev_eph).clamp(-0.10, 0.10)
                ddxy = (prev_dxy - dxy).clamp(-0.08, 0.08)
                upright_box = ((upz >= 0.68) & (e_ph >= 0.16) & (ph_a >= 0.46) & (fwdz < 0.24)).float()

                rew = torch.zeros(N, device=device)
                # 1) Universal Anti-Fall, Anti-Ankle-Trip, Anti-Backtilt & Straight-Jab Guard
                rew += post30 * (
                    -32.0 * (0.36 - min_h).clamp_min(0.0)
                    - 28.0 * (-upz).clamp_min(0.0)
                    - 22.0 * (fwdz - 0.15).clamp_min(0.0)
                    - 9.0 * (roll_abs - 0.42).clamp_min(0.0) * norm_f
                    - 10.0 * (glove_lat - 0.13).clamp_min(0.0) * upright_box
                    - 5.0 * dwell_pen * upright_box
                    - 16.0 * opp_is_low * upright_box * (0.55 - dxy).clamp_min(0.0)  # Never walk shins onto crawler!
                )

                # 2) Breakout Stand-Up + Side/Supine Recovery Shaping
                on_ground = ((upz < 0.68) | (ph_a < 0.45) | (fwdz > 0.28)).float()
                rew += post30 * on_ground * (
                    42.0 * dfwd_fix * (fwdz > 0.10).float()
                    + 35.0 * droll_fix * (roll_abs > 0.55).float()
                    + 45.0 * dup * (upz < 0.72).float()
                    + 42.0 * dph * (ph_a < 0.48).float()
                    + 22.0 * deph * (e_ph < 0.28).float()
                )
                rew += post30 * (180.0 * sup_f + 135.0 * norm_f) * first_rose.float()

                # 3) High-Frequency Straight Piston Jab + Pelvis-Torso Unified Bullseye Reward!
                bull_bonus = args.bullseye_w * ha * bull_gate
                stand_jab_rew = (1.0 - opp_is_low) * (
                    upright_box * (6.0 * ddxy * (dxy > 0.62).float() + 1.8 * ((dxy >= 0.48) & (dxy <= 0.74)).float())
                    + 55.0 * ha
                    + bull_bonus
                    + 1.2 * (hand_imp_a - 1.2).clamp(0.0, 7.0)
                    + 260.0 * ko_b
                )
                crawl_jab_rew = opp_is_low * (
                    upright_box * (
                        14.0 * ddxy * (dxy > 0.74).float()
                        + 3.2 * ((dxy >= 0.58) & (dxy <= 0.84)).float()  # Optimal sniper standoff zone!
                        + 4.5 * bull_gate
                    )
                    + args.cr_hit_w * ha
                    + bull_bonus
                    + 2.6 * (hand_imp_a - 0.6).clamp(0.0, 8.0)
                    + 0.018 * (hand_f_a - 35.0).clamp(0.0, 220.0)
                    + 300.0 * ko_b
                )

                rew += post30 * (
                    -12.0 * (0.47 - ph_a).clamp_min(0.0)
                    - 6.5 * (0.72 - upz).clamp_min(0.0)
                    + 3.0 * upright_box * ((ph_a >= 0.49) & (ph_a <= 0.65)).float()
                    + stand_jab_rew
                    + crawl_jab_rew
                    - 36.0 * hb
                    + args.ko_loss_w * ko_a
                )
                rew = torch.where(invalid, torch.zeros_like(rew), rew)

                obs_buf[st] = oa
                act_buf[st] = raw_a
                logp_buf[st] = lp_a
                val_buf[st] = val_a
                rew_buf[st] = rew
                done_buf[st] = done_env.float()
                opp_ph_buf[st] = ph_b

                it_rew += float(rew.mean().item())
                it_ha += int(ha.sum().item())
                it_ha_bull += int((ha * (d_core <= 0.28).float()).sum().item())
                it_ha_cr += int((ha * opp_is_low).sum().item())
                it_hb += int(hb.sum().item())
                it_kow += int(ko_b.sum().item())
                it_kol += int(ko_a.sum().item())
                it_kol_n += int((ko_a * norm_f).sum().item())

                m_box = (post30 > 0.5) & valid & (upright_box > 0.5)
                if m_box.any():
                    glat_l.append(float(glove_lat[m_box].mean().item()))
                if ((post30 > 0.5) & valid).any():
                    upz_l.append(float(upz[(post30 > 0.5) & valid].mean().item()))

                prev_ph = torch.where(done_env, torch.full_like(ph_a, 0.72), ph_a)
                prev_upz = torch.where(done_env, torch.full_like(upz, 0.95), upz)
                prev_fwdz = torch.where(done_env, torch.zeros_like(fwdz), fwdz)
                prev_roll = torch.where(done_env, torch.zeros_like(roll_abs), roll_abs)
                prev_eph = torch.where(done_env, torch.full_like(e_ph, 0.45), e_ph)
                prev_dxy = torch.where(done_env, torch.full_like(dxy, 2.0), dxy)
                dwell_cnt = torch.where(done_env, torch.zeros_like(dwell_cnt), dwell_cnt)
                obs_dict = next_obs

            oa_last = obs_dict["robot_A"]["task_policy"].clone()
            oa_last[:, 1095] = (60.0 - (clock_offset + ep_step * DT)).clamp(0.0, 60.0)
            oa_last[:, 1096] = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
            _, next_val, _, _ = agent.get_mean_and_val(oa_last)
            adv_buf = torch.zeros_like(rew_buf)
            gae = torch.zeros(N, device=device)
            for st in reversed(range(H)):
                nxt = next_val if st == H - 1 else val_buf[st + 1]
                mask = 1.0 - done_buf[st]
                delta = rew_buf[st] + 0.99 * nxt * mask - val_buf[st]
                gae = delta + 0.99 * 0.95 * mask * gae
                adv_buf[st] = gae
            ret_buf = adv_buf + val_buf

        B = H * N
        obs_f, act_f = obs_buf.reshape(B, -1), act_buf.reshape(B, -1)
        lp_old = logp_buf.reshape(B)
        opp_ph_f = opp_ph_buf.reshape(B)
        adv_f = (adv_buf.reshape(B) - adv_buf.mean()) / adv_buf.std().clamp_min(1e-6)
        ret_f = ret_buf.reshape(B)

        with torch.no_grad():
            z_all = pol.normalize_obs(obs_f)
            h3_rise_all = h3_rise_ref(z_all)
            s03_h3_all = s03_h3_ref(z_all)
            v2c_ref_all = opp_v2(obs_f)
            info_all = extract_v15j_features(obs_f, v15j_cfg["clock_freqs"])
            v15j_ref_all = v15j_init(info_all["feat"])

        mb = B // 4
        kl_s, cnt = 0.0, 0
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                ob_b = obs_f[idx]
                nlp, ent, val, m3, mp, _, _ = agent.evaluate_actions(ob_b, act_f[idx])
                ratio = (nlp - lp_old[idx]).clamp(-3.0, 3.0).exp()
                pl = -torch.minimum(ratio * adv_f[idx], ratio.clamp(0.84, 1.16) * adv_f[idx]).mean()
                vl = 0.5 * ((val - ret_f[idx]) ** 2).mean()

                # Anchor 1: Preserve rock-solid 30s prone-to-stand rise (s_50_50 h3_net)!
                rise_m = ((ob_b[:, 983] < 0.64) & (ob_b[:, 980] < -0.18)).float().unsqueeze(-1)
                if rise_m.sum() > 4.0:
                    l_anc_rise = (((m3 - h3_rise_all[idx]) ** 2) * rise_m).sum() / (rise_m.sum() * 123.0)
                else:
                    l_anc_rise = torch.tensor(0.0, device=device)

                # Anchor 2: Lock standing-boxer h3_net to s_03_65 (opp_ph >= 0.455m), and keep balanced V2-96 footwork on crawlers!
                st_m = ((ob_b[:, 983] >= 0.68) & (opp_ph_f[idx] >= 0.455)).float().unsqueeze(-1)
                cr_up_m = ((ob_b[:, 983] >= 0.72) & (opp_ph_f[idx] < 0.455) & (ob_b[:, 980] < 0.20)).float().unsqueeze(-1)
                l_anc_dec = torch.tensor(0.0, device=device)
                if st_m.sum() > 4.0:
                    l_anc_dec = l_anc_dec + 2.2 * (((m3 - s03_h3_all[idx]) ** 2) * st_m).sum() / (st_m.sum() * 123.0)
                if cr_up_m.sum() > 4.0:
                    y_dec3 = pol._decode_latent(m3[:, :32])
                    l_anc_dec = l_anc_dec + 0.8 * (((y_dec3 - v2c_ref_all[idx]) ** 2) * cr_up_m).sum() / (cr_up_m.sum() * 225.0)

                # Anchor 3: v15j straight-piston jab & coordinated sway on standers, free downward sniper on crawlers!
                w_v15 = torch.where(opp_ph_f[idx] >= 0.46, args.v15j_anc_stand, args.v15j_anc_crawl).unsqueeze(-1)
                l_anc_v15j = (((mp - v15j_ref_all[idx]) ** 2) * w_v15).mean()

                loss = (
                    pl
                    + 0.5 * vl
                    - 0.0006 * ent.mean()
                    + args.rise_anc_w * l_anc_rise
                    + 1.0 * l_anc_dec
                    + l_anc_v15j
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in agent.parameters() if p.requires_grad], 0.80)
                opt.step()
                with torch.no_grad():
                    kl_s += float((lp_old[idx] - nlp).mean().abs().item())
                    cnt += 1

        glat_m = round(sum(glat_l) / max(len(glat_l), 1), 3)
        upz_m = round(sum(upz_l) / max(len(upz_l), 1), 3)
        rec = {
            "it": it,
            "rew": round(it_rew / H, 3),
            "rose": it_rose,
            "ha": it_ha,
            "ha_bull": it_ha_bull,
            "ha_cr": it_ha_cr,
            "hb": it_hb,
            "kow": it_kow,
            "kol": it_kol,
            "kol_n": it_kol_n,
            "glat": glat_m,
            "upz": upz_m,
            "kl": round(kl_s / max(cnt, 1), 4),
            "t": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        score = (
            (it_rew / H)
            + 0.35 * (it_ha - it_hb)
            + 0.40 * it_ha_bull
            + 0.90 * it_ha_cr
            + 3.5 * it_kow
            - 15.0 * it_kol_n
            - 5.0 * (it_kol - it_kol_n)
            + 8.0 * upz_m
        )
        if it >= 20 and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": "phase6e_v3_master", "v15j_cfg": v15j_cfg, "rec": rec})
        if it % 20 == 0 or it == 1 or it == args.updates:
            print(f"[P6E it={it:03d}/{args.updates}] {json.dumps(rec)}", flush=True)
        if it % 40 == 0 or it == args.updates:
            save_unified_policy(args.out_dir / f"model_{it}.pt", pol, prior_path, meta={"stage": "phase6e_v3_master", "v15j_cfg": v15j_cfg, "rec": rec})

    cfg_clean = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out_dir / "train_history.json", {"args": cfg_clean, "v15j_cfg": v15j_cfg, "best_score": best_score, "history": history})
    shutil.rmtree(rt_dir, ignore_errors=True)
    print(f"[Phase 6E] DONE in {time.monotonic()-t0:.1f}s -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
