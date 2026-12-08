"""Phase 5F: Anti-Fall + Supine/Side-Knockdown Recovery + Anti-Crawler Master Polish.

Directly targets the #1 root cause of losses in the 296-model official gauntlet (69/88 post-30s KOs,
63/69 zero-hit self-falls & paralyzed-on-back deaths):
  1. h1_net (pre-30s head-down splayed opening) & h2_net (3D back-pin escape) are 100% FROZEN.
  2. Post-30s g_emerg_low hijack fixed: g_emg_eff = g_emg * (1 - g_brk), so H2_esc NEVER blocks
     H3_raw from rolling over and standing up post-30s unless truly back-pinned (g_pin > 0)!
  3. Anti-backtilt g_sq gate (G0 or G1) eliminates violent g_sq <-> H3_raw chattering during
     30s rise handoff and Dorsal Hammer deep-squat swings.
  4. Dedicated Supine / Side-Fall / Mid-Backward-Tip recovery drills train H3_raw to whip off
     its back and pop upright in < 1.5s (vs 0/16 previously!) while co-training h3_punch_net
     to hammer low crawlers without tipping backward.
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
from gate_geometry import compute_blindspot_free_gates, _ramp
from holoboxing.data.common import write_json
from holoboxing.training.export import load_policy
from holoboxing.training.rsl_rl.modules.actor_critic import mlp
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v5_alternating import extract_v5_features
from train_fast_punch_v9_deepsquat import load_v9_policy
from train_phase3_specialist_ppo import (
    CRAWLER_4A_PT,
    T32_PT,
    V10N_PT,
    V2C_PT,
    _resolve_opp_ckpt,
    compute_roll_abs,
)
from unified_policy import UnifiedV9Policy, fast_proj_225, load_unified_policy, make_boxing_env, save_unified_policy


def compute_g_sq_v2(obs: torch.Tensor, gates: dict, gate_mode: str) -> torch.Tensor:
    ego_up = gates["ego_up_z"]
    ego_ph = gates["ego_pelv_h"]
    ego_fwd_z = obs[..., 980:981]  # rx[2]: >0 = tilting backward toward supine (+1 flat on back)
    if gate_mode == "G0":
        return (
            _ramp(ego_up, 0.62, 0.76)
            * _ramp(ego_ph, 0.16, 0.28)
            * _ramp(0.28 - ego_fwd_z, 0.0, 0.16)
        )
    elif gate_mode == "G1":
        return (
            _ramp(ego_up, 0.58, 0.72)
            * _ramp(ego_ph, 0.14, 0.28)
            * _ramp(0.34 - ego_fwd_z, 0.0, 0.16)
        )
    else:
        raise ValueError(gate_mode)


def inject_knockdown_crisis_states(env, ids: torch.Tensor, device: str):
    """Inject realistic supine, side-fallen, and mid-backward-tip recovery drills for Robot A."""
    if len(ids) == 0:
        return
    qp = wp.to_torch(env.physics.data.qpos)
    qv = wp.to_torch(env.physics.data.qvel)
    qi1 = qp.shape[1] // 2
    n = len(ids)
    u = torch.rand(n, device=device)

    # 3 crisis regimes:
    #   50% flat-on-back supine (pitch -72..-96 deg, roll +-50 deg, z=0.17..0.28m)
    #   25% rolled on side / 3/4 supine (pitch -35..-70 deg, roll +-(62..95) deg, z=0.20..0.32m)
    #   25% mid-backward-tip stumble (pitch -30..-58 deg, roll +-30 deg, z=0.38..0.54m, vx=-0.5..-1.2)
    is_sup = u < 0.50
    is_side = (u >= 0.50) & (u < 0.75)

    pitch_deg = torch.where(
        is_sup,
        -72.0 - 24.0 * torch.rand(n, device=device),
        torch.where(
            is_side,
            -35.0 - 35.0 * torch.rand(n, device=device),
            -30.0 - 28.0 * torch.rand(n, device=device),
        ),
    )
    sign = torch.where(torch.rand(n, device=device) < 0.5, 1.0, -1.0)
    roll_deg = torch.where(
        is_sup,
        (torch.rand(n, device=device) * 2.0 - 1.0) * 50.0,
        torch.where(
            is_side,
            sign * (62.0 + 33.0 * torch.rand(n, device=device)),
            (torch.rand(n, device=device) * 2.0 - 1.0) * 30.0,
        ),
    )
    z_val = torch.where(
        is_sup,
        0.17 + 0.11 * torch.rand(n, device=device),
        torch.where(
            is_side,
            0.20 + 0.12 * torch.rand(n, device=device),
            0.38 + 0.16 * torch.rand(n, device=device),
        ),
    )
    vx_val = torch.where(
        is_sup | is_side,
        (torch.rand(n, device=device) * 2.0 - 1.0) * 0.25,
        -0.50 - 0.75 * torch.rand(n, device=device),
    )

    pitch = pitch_deg * (math.pi / 180.0)
    roll = roll_deg * (math.pi / 180.0)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)

    qp[ids, 2] = z_val
    qp[ids, 3] = cp * cr
    qp[ids, 4] = cp * sr
    qp[ids, 5] = sp * cr
    qp[ids, 6] = -sp * sr

    # Place opponent at realistic combat distance 0.65..1.55m
    dist = 0.65 + 0.90 * torch.rand(n, device=device)
    qp[ids, qi1 + 0] = qp[ids, 0] + dist
    qp[ids, qi1 + 1] = qp[ids, 1] + (torch.rand(n, device=device) - 0.5) * 0.40

    qv[ids] = 0.0
    qv[ids, 0] = vx_val
    env.physics.targets[ids] = qp[ids][:, env.physics.qi]
    env.physics.forward()
    env._state()


class Phase5FAgent(nn.Module):
    def __init__(self, policy: UnifiedV9Policy, gate_mode: str):
        super().__init__()
        self.policy = policy
        self.gate_mode = gate_mode
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in self.policy.h3_net.parameters():
            p.requires_grad_(True)
        for p in self.policy.h3_punch_net.parameters():
            p.requires_grad_(True)

        self.act_dim = 123 + 27
        init_stds = [0.055] * 32 + [0.12] * 91 + [0.08] * 27
        self.critic = mlp(1095 + 2, 1, (512, 256, 128))
        self.log_std = nn.Parameter(torch.tensor([math.log(s) for s in init_stds], dtype=torch.float32))

    def get_mean_and_val(self, obs: torch.Tensor):
        z = self.policy.normalize_obs(obs)
        info = extract_v5_features(obs)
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
        alpha_rise = torch.sigmoid(r3[:, 122:123])
        y_rise_base = (1.0 - alpha_rise) * y_dec3 + alpha_rise * p.neutral_ref
        y3_raw = p._apply_ramp_residual(y_rise_base, r3[:, 32:122], p.h3_scale_45)
        y3_punch = p._compose_v10n_punch(obs, y_dec3, rp, info)

        g_sq = compute_g_sq_v2(obs, gates, self.gate_mode)
        y3 = fast_proj_225((1.0 - g_sq) * y3_raw + g_sq * y3_punch, p.eps_ex, p.eps_ez)

        g_pin, g_emg, g_fin, g_brk = gates["g_pin_true"], gates["g_emerg_low"], gates["g_finish"], gates["g_break_30s"]
        # CRITICAL FIX: disable g_emg hijack post-30s (when g_brk > 0) so H3_raw has 100% authority to roll & rise!
        g_emg_eff = g_emg * (1.0 - g_brk)
        w_esc = (g_pin + g_emg_eff - g_pin * g_emg_eff).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        y = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, p.eps_ex, p.eps_ez)
        return y, gates, g_sq

    def act_and_value(self, obs: torch.Tensor):
        mean, val, z, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.020, 0.24)
        raw = mean + std * torch.randn_like(mean)
        y, gates, g_sq = self.compose_c225(obs, raw, z, info)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        return y, raw, logp, val, gates, g_sq

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        mean, val, z, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.020, 0.24)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val, mean[:, :123], mean[:, 123:], z, info


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gate-mode", type=str, default="G0", choices=["G0", "G1"])
    ap.add_argument("--updates", type=int, default=220)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--supine-envs", type=int, default=36)
    ap.add_argument("--lr-h3", type=float, default=9e-5)
    ap.add_argument("--lr-punch", type=float, default=4.5e-5)
    ap.add_argument("--ko-loss-w", type=float, default=-1150.0)
    ap.add_argument("--backtilt-w", type=float, default=24.0)
    ap.add_argument("--cr-hit-w", type=float, default=120.0)
    ap.add_argument("--stand-anc-w", type=float, default=0.38)
    ap.add_argument("--seed", type=int, default=7101)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pol, ck = load_unified_policy(args.init_ckpt, device=device)
    prior_path = Path(ck["prior_path"])

    punch_init = copy.deepcopy(pol.h3_punch_net).to(device).eval()
    for p in punch_init.parameters():
        p.requires_grad_(False)
    self_opp = copy.deepcopy(pol).to(device).eval()
    for p in self_opp.parameters():
        p.requires_grad_(False)

    agent = Phase5FAgent(pol, gate_mode=args.gate_mode).to(device)

    N, H = args.num_envs, args.horizon
    n_sup = args.supine_envs
    rt_dir = args.out_dir / f".rt_{os.getpid()}"
    env, neutral = make_boxing_env(N, 700, rt_dir, seed=args.seed, device=device)
    floor_h = float(env.physics.floor_height)
    i_pelv, i_torso = BODY_NAMES.index("pelvis"), BODY_NAMES.index("torso_link")

    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    env.physics.substep = lambda: (orig_sub(), observer.observe())
    env.physics.reset = lambda ids: (orig_res(ids), observer.reset(ids))

    ep_step = torch.zeros(N, device=device)
    clock_offset = torch.zeros(N, device=device)
    ep_score_a = torch.zeros(N, device=device)
    ep_score_b = torch.zeros(N, device=device)
    stood_up_flag = torch.zeros(N, dtype=torch.bool, device=device)
    is_sup_drill = torch.zeros(N, dtype=torch.bool, device=device)
    orig_env_reset = env._reset

    # Env layout (N=128):
    #   [0 : 32]           : Live 30s rise from splayed prone (t=26.8..27.4s) vs 4A_Crawler(20) + SelfPlay(6) + V10N(6)
    #   [32 : 32+n_sup]    : Supine / Side-Fall / Mid-Backtip recovery drills (t=34..40s) vs 4A_Crawler + V10N + V2C
    #   [32+n_sup : 100]   : Dense upright low-crawler Dorsal Hammer (t=31..34s) vs 4A_Crawler + SelfPlay
    #   [100 : 128]        : Standing & Deep-Squat strikers (t=27..34s) vs V10N(14) + V2C(7) + T32(7)
    sup_end = 32 + n_sup

    def custom_reset(ids):
        orig_env_reset(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        ep_score_a[ids] = 0.0
        ep_score_b[ids] = 0.0
        stood_up_flag[ids] = False
        is_sup_drill[ids] = False

        rise_ids = ids[ids < 32]
        if len(rise_ids) > 0:
            clock_offset[rise_ids] = 26.8 + 0.6 * torch.rand(len(rise_ids), device=device)

        sup_ids = ids[(ids >= 32) & (ids < sup_end)]
        if len(sup_ids) > 0:
            inject_knockdown_crisis_states(env, sup_ids, device)
            clock_offset[sup_ids] = 34.0 + 6.0 * torch.rand(len(sup_ids), device=device)
            is_sup_drill[sup_ids] = True

        dh_ids = ids[(ids >= sup_end) & (ids < 100)]
        if len(dh_ids) > 0:
            clock_offset[dh_ids] = 31.0 + 3.0 * torch.rand(len(dh_ids), device=device)

        st_ids = ids[ids >= 100]
        if len(st_ids) > 0:
            u = torch.rand(len(st_ids), device=device)
            clock_offset[st_ids] = torch.where(u < 0.5, 27.0 + 0.5 * torch.rand_like(u), 31.5 + 3.0 * torch.rand_like(u))

    env._reset = custom_reset

    param_groups = [
        {"params": agent.critic.parameters(), "lr": args.lr_h3 * 3.0},
        {"params": [agent.log_std], "lr": args.lr_h3},
        {"params": pol.h3_net.parameters(), "lr": args.lr_h3},
        {"params": pol.h3_punch_net.parameters(), "lr": args.lr_punch},
    ]
    opt = torch.optim.Adam(param_groups)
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
    prev_fwdz = torch.full((N,), 0.0, device=device)
    prev_eph = torch.full((N,), 0.45, device=device)
    prev_dxy = torch.full((N,), 2.0, device=device)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    for it in range(1, args.updates + 1):
        frac = 1.0 - (it - 1) / max(args.updates, 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * (0.18 + 0.82 * frac)

        it_rew = 0.0
        it_ha = it_ha_cr = it_hb = it_kow = it_kol = it_kol_sup = it_kol_norm = 0
        it_rose_sup = it_rose_norm = 0
        it_ph_post = it_upz_post = 0.0
        n_post = 0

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

                c225_a, raw_a, lp_a, val_a, gates_a, g_sq_a = agent.act_and_value(oa)

                act_b = torch.empty_like(c225_a)
                # [0:32] live 30s rise
                act_b[0:20] = opp_cr(ob[0:20])
                act_b[20:26] = self_opp(ob[20:26])
                act_b[26:32] = opp_v10n(ob[26:32])
                # [32:sup_end] supine/backtip drills
                s_mid1 = 32 + n_sup // 2
                s_mid2 = 32 + (3 * n_sup) // 4
                act_b[32:s_mid1] = opp_cr(ob[32:s_mid1])
                act_b[s_mid1:s_mid2] = opp_v10n(ob[s_mid1:s_mid2])
                act_b[s_mid2:sup_end] = opp_v2(ob[s_mid2:sup_end])
                # [sup_end:100] dense dorsal hammer vs crawlers
                dh_mid = sup_end + (100 - sup_end) // 3
                act_b[sup_end:dh_mid] = self_opp(ob[sup_end:dh_mid])
                act_b[dh_mid:100] = opp_cr(ob[dh_mid:100])
                # [100:128] standing & deep squat
                act_b[100:114] = opp_v10n(ob[100:114])
                act_b[114:121] = opp_v2(ob[114:121])
                act_b[121:128] = opp_t32(ob[121:128])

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
                ph_a = bp_a[:, i_pelv, 2] - floor_h
                th_a = bp_a[:, i_torso, 2] - floor_h
                min_h = torch.minimum(ph_a, th_a)
                ph_b = bp_b[:, i_pelv, 2] - floor_h
                dxy = (bp_b[:, i_pelv, :2] - bp_a[:, i_pelv, :2]).norm(dim=-1)
                oa_next = next_obs["robot_A"]["task_policy"]
                upz = oa_next[:, 983]
                fwdz = oa_next[:, 980]
                roll_abs = compute_roll_abs(oa_next)
                e_ph = gates_a["ego_pelv_h"].squeeze(-1)

                hand_imp_a = imp[:, :6].sum(dim=-1)
                hand_f_a = max_f[:, :6].max(dim=-1).values
                opp_is_low = (ph_b < 0.45).float()

                pre30 = (t_rem > 30.0).float()
                post30 = 1.0 - pre30
                sup_f = is_sup_drill.float()
                norm_f = 1.0 - sup_f

                now_up = (post30 > 0.5) & (upz >= 0.72) & (ph_a >= 0.44) & (e_ph >= 0.18) & (fwdz < 0.22)
                first_rose = now_up & (~stood_up_flag)
                stood_up_flag = stood_up_flag | now_up
                it_rose_sup += int((first_rose & is_sup_drill).sum().item())
                it_rose_norm += int((first_rose & (~is_sup_drill)).sum().item())

                dph = (ph_a - prev_ph).clamp(-0.08, 0.08)
                dup = (upz - prev_upz).clamp(-0.12, 0.12)
                dfwd_fix = (prev_fwdz - fwdz).clamp(-0.12, 0.12)  # positive when rolling OFF back (fwdz decreasing)!
                deph = (e_ph - prev_eph).clamp(-0.10, 0.10)
                ddxy = (prev_dxy - dxy).clamp(-0.08, 0.08)
                upright_box = ((upz >= 0.66) & (e_ph >= 0.16) & (fwdz < 0.25)).float()

                rew = torch.zeros(N, device=device)
                # 1) Universal Anti-Fall & Anti-Supine Safety Guard (post-30s only since H1 is frozen)
                rew += post30 * (
                    -28.0 * (0.342 - min_h).clamp_min(0.0)
                    - 28.0 * (-upz).clamp_min(0.0)
                    - args.backtilt_w * (fwdz - 0.15).clamp_min(0.0)
                    - 7.5 * (roll_abs - 0.46).clamp_min(0.0) * norm_f
                )

                # 2) Supine / Side-Knockdown Recovery Shaping (explosive roll-off-back & pop-up!)
                on_back_or_low = ((upz < 0.68) | (ph_a < 0.44) | (fwdz > 0.28)).float()
                rew += post30 * on_back_or_low * (
                    42.0 * dfwd_fix * (fwdz > 0.10).float()
                    + 42.0 * dup * (upz < 0.72).float()
                    + 38.0 * dph * (ph_a < 0.46).float()
                    + 20.0 * deph * (e_ph < 0.28).float()
                )
                rew += post30 * (180.0 * sup_f + 120.0 * norm_f) * first_rose.float()

                # 3) Upright Low-Crawler Dorsal Hammer + Standing Counter-Punching
                crawler_strike_rew = opp_is_low * (
                    upright_box * (14.0 * ddxy + 1.2 * (dxy < 0.72).float())
                    + args.cr_hit_w * ha
                    + 2.2 * (hand_imp_a - 0.8).clamp(0.0, 8.0)
                    + 0.015 * (hand_f_a - 40.0).clamp(0.0, 220.0)
                    + 300.0 * ko_b
                )
                stand_strike_rew = (1.0 - opp_is_low) * (
                    55.0 * ha
                    + 0.4 * (hand_imp_a - 1.5).clamp(0.0, 6.0)
                    + 260.0 * ko_b
                )

                rew += post30 * (
                    -10.0 * (0.44 - ph_a).clamp_min(0.0)
                    - 6.0 * (0.68 - upz).clamp_min(0.0)
                    + 2.4 * upright_box * ((ph_a >= 0.42) & (ph_a <= 0.58)).float()
                    + crawler_strike_rew
                    + stand_strike_rew
                    - 38.0 * hb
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
                it_ha_cr += int((ha * opp_is_low).sum().item())
                it_hb += int(hb.sum().item())
                it_kow += int(ko_b.sum().item())
                it_kol += int(ko_a.sum().item())
                it_kol_sup += int((ko_a * sup_f).sum().item())
                it_kol_norm += int((ko_a * norm_f).sum().item())
                m_post = (post30 > 0.5) & valid
                if m_post.any():
                    it_ph_post += float(ph_a[m_post].mean().item())
                    it_upz_post += float(upz[m_post].mean().item())
                    n_post += 1

                prev_ph = torch.where(done_env, torch.full_like(ph_a, 0.72), ph_a)
                prev_upz = torch.where(done_env, torch.full_like(upz, 0.95), upz)
                prev_fwdz = torch.where(done_env, torch.zeros_like(fwdz), fwdz)
                prev_eph = torch.where(done_env, torch.full_like(e_ph, 0.45), e_ph)
                prev_dxy = torch.where(done_env, torch.full_like(dxy, 2.0), dxy)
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
            v2c_ref_all = opp_v2(obs_f)
            info_all = extract_v5_features(obs_f)
            punch_ref_all = punch_init(info_all["feat"])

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

                # Anchor decoder(z3) -> v2c ONLY when already upright & balanced (free during supine/rise!)
                up_m = ((ob_b[:, 983] >= 0.72) & (ob_b[:, 980] < 0.20)).float().unsqueeze(-1)
                if up_m.sum() > 8.0:
                    y_dec3 = pol._decode_latent(m3[:, :32])
                    l_anc_dec = (((y_dec3 - v2c_ref_all[idx]) ** 2) * up_m).sum() / (up_m.sum() * 225.0)
                else:
                    l_anc_dec = torch.tensor(0.0, device=device)

                # Anchor h3_punch_net ONLY on standing/squat opps (opp_ph >= 0.48m), free on low crawlers!
                stand_m = (opp_ph_f[idx] >= 0.48).float().unsqueeze(-1)
                if stand_m.sum() > 8.0:
                    l_anc_punch = (((mp - punch_ref_all[idx]) ** 2) * stand_m).sum() / (stand_m.sum() * 27.0)
                else:
                    l_anc_punch = torch.tensor(0.0, device=device)

                loss = pl + 0.5 * vl - 0.0008 * ent.mean() + 1.0 * l_anc_dec + args.stand_anc_w * l_anc_punch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in agent.parameters() if p.requires_grad], 0.85)
                opt.step()
                with torch.no_grad():
                    kl_s += float((lp_old[idx] - nlp).mean().abs().item())
                    cnt += 1

        rec = {
            "it": it,
            "rew": round(it_rew / H, 3),
            "rose_s": it_rose_sup,
            "rose_n": it_rose_norm,
            "ha": it_ha,
            "ha_cr": it_ha_cr,
            "hb": it_hb,
            "kow": it_kow,
            "kol": it_kol,
            "kol_s": it_kol_sup,
            "kol_n": it_kol_norm,
            "upz": round(it_upz_post / max(n_post, 1), 3),
            "kl": round(kl_s / max(cnt, 1), 4),
            "t": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        score = (
            (it_rew / H)
            + 0.45 * (it_ha - it_hb)
            + 0.70 * it_ha_cr
            + 3.5 * it_kow
            - 12.0 * it_kol_norm
            - 6.0 * it_kol_sup
            + 1.5 * it_rose_sup
            + 6.0 * (it_upz_post / max(n_post, 1))
        )
        if it >= 30 and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": "phase5f_antifall_supine", "gate_mode": args.gate_mode, "rec": rec})
        if it % 20 == 0 or it == 1 or it == args.updates:
            print(f"[P5F {args.gate_mode} it={it:03d}/{args.updates}] {json.dumps(rec)}", flush=True)
        if it % 60 == 0 or it == args.updates:
            save_unified_policy(args.out_dir / f"model_{it}.pt", pol, prior_path, meta={"stage": "phase5f_antifall_supine", "gate_mode": args.gate_mode, "rec": rec})

    write_json(args.out_dir / "train_history.json", {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "best_score": best_score, "history": history})
    shutil.rmtree(rt_dir, ignore_errors=True)
    print(f"[Phase 5F] DONE in {time.monotonic()-t0:.1f}s -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
