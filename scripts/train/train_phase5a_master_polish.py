"""Phase 5A: Joint Stand-Up Anti-Fall + Anti-Crawler Dorsal Hammer + ONLINE_REPLAY_CLIP/ONLINE_REPLAY_CLIP Master Polish.

Fixes ALL remaining behavioral gaps from Phase 4D:
  1. Backward self-falls at dxy=1.8-2.9m during rise handoff:
     - Paired with planted-foot g_squat_ready (upz 0.58->0.72 AND ego_pelv_h 0.14->0.28).
     - Heavy anti-supine (-22*(-upz)+), low-torso (-22*(0.338-min_h)+), and KO loss (-750..-900).
  2. 0-0 draws vs agg84 / 4A_Crawler / Sweep_v3 / ONLINE_REPLAY_CLIP:
     - UNFREEZES h3_punch_net jointly with h3_net!
     - Soft L2 anchor on h3_punch_net ONLY against standing/squat opponents (ph_b >= 0.48m),
       preserving pristine 47-2 V2/T32/Standing knockout power while giving 100% freedom on
       low crawlers (ph_b < 0.45m) with massive Dorsal Hammer Jackpot (+110*ha + hand impulse shaping)!
  3. Anti-v10n survival & counter-punching (20/128 envs vs v10n-m160).
  4. Optional gentle h1_net co-tuning (--tune-h1) on ONLINE_REPLAY_CLIP collapsed-opp ground-finish +
     ONLINE_REPLAY_CLIP side-roll recovery, while h2_net stays 100% FROZEN (locking 85.9%-87.5% PINS64!).
"""
import argparse
import copy
import json
import math
import os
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
from gate_geometry import compute_blindspot_free_gates
from holoboxing.data.common import write_json
from holoboxing.training.export import load_policy
from holoboxing.training.rsl_rl.modules.actor_critic import mlp
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v5_alternating import extract_v5_features
from train_fast_punch_v9_deepsquat import load_v9_policy
from train_phase3_specialist_ppo import (
    CRAWLER_4A_PT,
    SWEEP_V3_PT,
    T32_PT,
    V10N_PT,
    V2C_PT,
    _resolve_opp_ckpt,
    compute_roll_abs,
    inject_collapsed_opp_states,
)
from unified_policy import UnifiedV9Policy, fast_proj_225, load_unified_policy, make_boxing_env, save_unified_policy


def inject_side_roll_crisis_states(env, ids: torch.Tensor, device: str):
    """Synthesize ONLINE_REPLAY_CLIP-style 35-50 deg side-rolled prone crisis next to active opp."""
    if len(ids) == 0:
        return
    qp = wp.to_torch(env.physics.data.qpos)
    qv = wp.to_torch(env.physics.data.qvel)
    qi1 = qp.shape[1] // 2
    n = len(ids)
    # Robot A: low prone at z=0.38..0.41m tilted sideways 35-50 deg roll
    qp[ids, 2] = 0.385 + 0.025 * torch.rand(n, device=device)
    pitch = (72.0 + 10.0 * torch.rand(n, device=device)) * (math.pi / 180.0)
    sign = torch.where(torch.rand(n, device=device) < 0.5, 1.0, -1.0)
    roll = sign * (36.0 + 14.0 * torch.rand(n, device=device)) * (math.pi / 180.0)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    # q = q_pitch * q_roll (w, x, y, z)
    qp[ids, 3] = cp * cr
    qp[ids, 4] = cp * sr
    qp[ids, 5] = sp * cr
    qp[ids, 6] = -sp * sr
    # Place opp close (0.55..0.95m)
    dist = 0.55 + 0.40 * torch.rand(n, device=device)
    qp[ids, qi1 + 0] = qp[ids, 0] + dist
    qp[ids, qi1 + 1] = qp[ids, 1] + (torch.rand(n, device=device) - 0.5) * 0.25
    qv[ids] = 0.0
    env.physics.targets[ids] = qp[ids][:, env.physics.qi]
    env.physics.forward()
    env._state()


class MasterPolishAgent(nn.Module):
    def __init__(self, policy: UnifiedV9Policy, tune_h1: bool = False):
        super().__init__()
        self.policy = policy
        self.tune_h1 = tune_h1
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in self.policy.h3_net.parameters():
            p.requires_grad_(True)
        for p in self.policy.h3_punch_net.parameters():
            p.requires_grad_(True)
        if tune_h1:
            for p in self.policy.h1_net.parameters():
                p.requires_grad_(True)
            self.act_dim = 122 + 123 + 27
            init_stds = [0.08] * 122 + [0.11] * 123 + [0.09] * 27
        else:
            self.act_dim = 123 + 27
            init_stds = [0.11] * 123 + [0.09] * 27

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
        if self.tune_h1:
            m1 = self.policy.h1_net(z)
            return torch.cat([m1, m3, mp], dim=-1), val, z, info
        return torch.cat([m3, mp], dim=-1), val, z, info

    def compose_c225(self, obs: torch.Tensor, raw: torch.Tensor, z: torch.Tensor, info: dict):
        p = self.policy
        gates = compute_blindspot_free_gates(obs)
        with torch.no_grad():
            y2, _ = p.compose_head2_from_raw(p.h2_net(z))
            if not self.tune_h1:
                y1, _ = p.compose_head1_from_raw(p.h1_net(z))
        if self.tune_h1:
            y1, _ = p.compose_head1_from_raw(raw[:, :122])
            r3 = raw[:, 122:245]
            rp = raw[:, 245:]
        else:
            r3 = raw[:, :123]
            rp = raw[:, 123:]
        y3, _, g_sq = p.compose_head3_from_raw(obs, r3, rp, gates, info)
        g_pin, g_emg, g_fin, g_brk = gates["g_pin_true"], gates["g_emerg_low"], gates["g_finish"], gates["g_break_30s"]
        w_esc = (g_pin + g_emg - g_pin * g_emg).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        y = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, p.eps_ex, p.eps_ez)
        return y, gates, g_sq

    def act_and_value(self, obs: torch.Tensor):
        mean, val, z, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.035, 0.25)
        raw = mean + std * torch.randn_like(mean)
        y, gates, g_sq = self.compose_c225(obs, raw, z, info)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        return y, raw, logp, val, gates, g_sq

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        mean, val, z, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.035, 0.25)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        if self.tune_h1:
            m1, m3, mp = mean[:, :122], mean[:, 122:245], mean[:, 245:]
        else:
            m1, m3, mp = None, mean[:, :123], mean[:, 123:]
        return logp, ent, val, m1, m3, mp, z, info


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--graft-h2-ckpt", type=Path, default=None)
    ap.add_argument("--tune-h1", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=160)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr-h3", type=float, default=6e-5)
    ap.add_argument("--lr-punch", type=float, default=4.5e-5)
    ap.add_argument("--lr-h1", type=float, default=2e-5)
    ap.add_argument("--ko-loss-w", type=float, default=-800.0)
    ap.add_argument("--seed", type=int, default=6101)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pol, ck = load_unified_policy(args.init_ckpt, device=device)
    prior_path = Path(ck["prior_path"])
    if args.graft_h2_ckpt is not None:
        h2_pol, _ = load_unified_policy(args.graft_h2_ckpt, device=device)
        pol.h2_net.load_state_dict(h2_pol.h2_net.state_dict())
        del h2_pol
        print(f"[Phase 5A] Grafted h2_net from {args.graft_h2_ckpt}", flush=True)

    # Frozen reference snapshots for selective behavior anchoring
    punch_init = copy.deepcopy(pol.h3_punch_net).to(device).eval()
    for p in punch_init.parameters():
        p.requires_grad_(False)
    h1_init = copy.deepcopy(pol.h1_net).to(device).eval() if args.tune_h1 else None
    if h1_init is not None:
        for p in h1_init.parameters():
            p.requires_grad_(False)

    agent = MasterPolishAgent(pol, tune_h1=args.tune_h1).to(device)

    N, H = args.num_envs, args.horizon
    rt_dir = args.out_dir / f".rt_{os.getpid()}"
    env, neutral = make_boxing_env(N, 700, rt_dir, seed=args.seed, device=device)
    floor_h = float(env.physics.floor_height)
    i_pelv, i_torso = BODY_NAMES.index("pelvis"), BODY_NAMES.index("torso_link")

    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()
    opp_sw3 = load_policy(_resolve_opp_ckpt(SWEEP_V3_PT, CRAWLER_4A_PT)).to(device).eval()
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
    orig_env_reset = env._reset

    def custom_reset(ids):
        orig_env_reset(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        ep_score_a[ids] = 0.0
        ep_score_b[ids] = 0.0
        stood_up_flag[ids] = False
        # 75% start at t=26.8..27.4s (real H1 low-plank -> live t=30s standup -> 11s boxing!)
        # 25% start at t=31.0..34.0s (dense upright boxing / anti-crawler dorsal hammer!)
        u = torch.rand(len(ids), device=device)
        offs = torch.where(u < 0.75, 26.8 + 0.6 * torch.rand_like(u), 31.0 + 3.0 * torch.rand_like(u))
        clock_offset[ids] = offs
        if args.tune_h1:
            fin_ids = ids[(ids >= 112) & (ids < 120)]
            if len(fin_ids) > 0:
                inject_collapsed_opp_states(env, fin_ids, device)
                clock_offset[fin_ids] = 5.0  # pre-30s collapsed-opp ground-finish (ONLINE_REPLAY_CLIP)
            roll_ids = ids[ids >= 120]
            if len(roll_ids) > 0:
                inject_side_roll_crisis_states(env, roll_ids, device)
                clock_offset[roll_ids] = 8.0  # pre-30s side-roll crisis (ONLINE_REPLAY_CLIP)
        else:
            # Extra pure upright dorsal-hammer envs against 4A_Crawler!
            dh_ids = ids[ids >= 112]
            if len(dh_ids) > 0:
                clock_offset[dh_ids] = 31.5

    env._reset = custom_reset

    param_groups = [
        {"params": agent.critic.parameters(), "lr": args.lr_h3 * 3.0},
        {"params": [agent.log_std], "lr": args.lr_h3},
        {"params": pol.h3_net.parameters(), "lr": args.lr_h3},
        {"params": pol.h3_punch_net.parameters(), "lr": args.lr_punch},
    ]
    if args.tune_h1:
        param_groups.append({"params": pol.h1_net.parameters(), "lr": args.lr_h1})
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
    prev_eph = torch.full((N,), 0.45, device=device)
    prev_dxy = torch.full((N,), 2.0, device=device)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    for it in range(1, args.updates + 1):
        frac = 1.0 - (it - 1) / max(args.updates, 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * (0.25 + 0.75 * frac)

        it_rew, it_ha, it_hb, it_ha_cr, it_kow, it_kol, it_rose = 0.0, 0, 0, 0, 0, 0, 0
        it_ph_post, it_upz_post, n_post = 0.0, 0.0, 0

        with torch.no_grad():
            for st in range(H):
                observer.begin_control_step()
                oa = obs_dict["robot_A"]["task_policy"].clone()
                ob = obs_dict["robot_B"]["task_policy"].clone()
                t_rem = (60.0 - clock_offset - ep_step * DT).clamp(0.0, 60.0)
                sdiff = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
                oa[:, 1095] = t_rem
                oa[:, 1096] = sdiff
                ob[:, 1095] = t_rem
                ob[:, 1096] = -sdiff

                c225_a, raw_a, logp_a, val_a, gates_a, g_sq = agent.act_and_value(oa)

                # Diverse 128-env opponent roster:
                # 0..15 Neutral | 16..31 V2c | 32..43 T32 | 44..67 4A_Crawler | 68..91 Sweep_v3 | 92..111 v10n | 112..127 Special
                act_b = neutral.expand(N, -1).clone()
                act_b[16:32] = opp_v2(ob[16:32])
                act_b[32:44] = opp_t32(ob[32:44])
                act_b[44:68] = opp_cr(ob[44:68])
                act_b[68:92] = opp_sw3(ob[68:92])
                act_b[92:112] = opp_v10n(ob[92:112])
                if args.tune_h1:
                    # 112..119 collapsed opp (weak movement); 120..127 side-roll pressure (T32 & v10n)
                    act_b[112:120] = opp_cr(ob[112:120]) * 0.15 + neutral.expand(8, -1) * 0.85
                    act_b[120:124] = opp_t32(ob[120:124])
                    act_b[124:128] = opp_v10n(ob[124:128])
                else:
                    act_b[112:128] = opp_cr(ob[112:128])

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
                roll_abs = compute_roll_abs(oa_next)
                e_ph = gates_a["ego_pelv_h"].squeeze(-1)

                hand_imp_a = imp[:, :6].sum(dim=-1)
                hand_f_a = max_f[:, :6].max(dim=-1).values
                opp_is_low = (ph_b < 0.45).float()

                pre30 = (t_rem > 30.0).float()
                post30 = 1.0 - pre30
                now_up = (post30 > 0.5) & (upz >= 0.68) & (ph_a >= 0.43) & (e_ph >= 0.18)
                first_rose = now_up & (~stood_up_flag)
                stood_up_flag = stood_up_flag | now_up
                it_rose += int(first_rose.sum().item())

                rew = torch.zeros(N, device=device)
                # 1) Universal Anti-Fall & Anti-Supine Safety Guard
                rew -= 22.0 * (0.338 - min_h).clamp_min(0.0)
                rew -= 22.0 * (-upz).clamp_min(0.0)
                rew -= 5.0 * (roll_abs - 0.50).clamp_min(0.0)

                # 2) Post-30s Planted-Foot Deep-Squat Rise + Anti-Crawler Dorsal Hammer + Boxing!
                dph = (ph_a - prev_ph).clamp(-0.08, 0.08)
                dup = (upz - prev_upz).clamp(-0.12, 0.12)
                deph = (e_ph - prev_eph).clamp(-0.10, 0.10)
                ddxy = (prev_dxy - dxy).clamp(-0.08, 0.08)
                upright_box = ((upz >= 0.62) & (e_ph >= 0.16)).float()

                crawler_strike_rew = opp_is_low * (
                    upright_box * (14.0 * ddxy + 1.2 * (dxy < 0.72).float())
                    + 110.0 * ha
                    + 2.2 * (hand_imp_a - 0.8).clamp(0.0, 8.0)
                    + 0.015 * (hand_f_a - 40.0).clamp(0.0, 220.0)
                    + 280.0 * ko_b
                )
                stand_strike_rew = (1.0 - opp_is_low) * (
                    45.0 * ha
                    + 0.4 * (hand_imp_a - 1.5).clamp(0.0, 6.0)
                    + 240.0 * ko_b
                )

                rew += post30 * (
                    -10.0 * (0.44 - ph_a).clamp_min(0.0)
                    - 6.0 * (0.66 - upz).clamp_min(0.0)
                    + 2.2 * upright_box * ((ph_a >= 0.42) & (ph_a <= 0.56)).float()
                    + 28.0 * dph * (ph_a < 0.46).float()
                    + 24.0 * dup * (upz < 0.70).float()
                    + 18.0 * deph * (e_ph < 0.28).float()
                    + 120.0 * first_rose.float()
                    + crawler_strike_rew
                    + stand_strike_rew
                    - 30.0 * hb
                    + args.ko_loss_w * ko_a
                )

                # 3) Pre-30s H1 co-tuning (ONLINE_REPLAY_CLIP ground-finish + ONLINE_REPLAY_CLIP anti-roll survival)
                if args.tune_h1:
                    is_fin = (pre30 > 0.5) & (ph_b < 0.365)
                    rew += is_fin.float() * (
                        26.0 * ddxy
                        + 2.2 * (dxy < 0.52).float()
                        + 60.0 * ha
                        + 2.0 * (hand_imp_a - 0.6).clamp(0.0, 6.0)
                        + 280.0 * ko_b
                    )
                    rew += (pre30 > 0.5).float() * (
                        0.6 * ((ph_a >= 0.345) & (ph_a <= 0.425)).float()
                        - 35.0 * hb
                        + (args.ko_loss_w * 0.85) * ko_a
                    )
                else:
                    rew = torch.where(pre30 > 0.5, torch.zeros_like(rew), rew)
                rew = torch.where(invalid, torch.zeros_like(rew), rew)

                done_f = (done_env | invalid).float()
                rst = done_env | invalid
                prev_ph = torch.where(rst, torch.full_like(ph_a, 0.72), ph_a)
                prev_upz = torch.where(rst, torch.full_like(upz, 0.95), upz)
                prev_eph = torch.where(rst, torch.full_like(e_ph, 0.45), e_ph)
                prev_dxy = torch.where(rst, torch.full_like(dxy, 2.0), dxy)

                obs_buf[st], act_buf[st], logp_buf[st], val_buf[st], rew_buf[st], done_buf[st] = (
                    oa, raw_a, logp_a, val_a, rew, done_f
                )
                opp_ph_buf[st] = ph_b
                it_rew += float(rew.mean().item())
                it_ha += int(ha.sum().item())
                it_ha_cr += int((ha * opp_is_low).sum().item())
                it_hb += int(hb.sum().item())
                it_kow += int(ko_b.sum().item())
                it_kol += int(ko_a.sum().item())
                if (post30 > 0.5).any():
                    it_ph_post += float(ph_a[post30 > 0.5].mean().item())
                    it_upz_post += float(upz[post30 > 0.5].mean().item())
                    n_post += 1
                obs_dict = next_obs

            oa_last = obs_dict["robot_A"]["task_policy"].clone()
            oa_last[:, 1095] = (60.0 - clock_offset - ep_step * DT).clamp(0.0, 60.0)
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

        # PPO update with selective behavior anchors!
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
            h1_ref_all = h1_init(pol.normalize_obs(obs_f)) if h1_init is not None else None

        mb = B // 4
        kl_s, cnt = 0.0, 0
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                ob_b = obs_f[idx]
                nlp, ent, val, m1, m3, mp, _, _ = agent.evaluate_actions(ob_b, act_f[idx])
                ratio = (nlp - lp_old[idx]).clamp(-3.0, 3.0).exp()
                pl = -torch.minimum(ratio * adv_f[idx], ratio.clamp(0.84, 1.16) * adv_f[idx]).mean()
                vl = 0.5 * ((val - ret_f[idx]) ** 2).mean()

                # Anchor 1: decoder(z3) -> v2c(obs) on upright states (up_z >= 0.62)
                up_m = (ob_b[:, 983] >= 0.62).float().unsqueeze(-1)
                if up_m.sum() > 8.0:
                    y_dec3 = pol._decode_latent(m3[:, :32])
                    l_anc_dec = (((y_dec3 - v2c_ref_all[idx]) ** 2) * up_m).sum() / (up_m.sum() * 225.0)
                else:
                    l_anc_dec = torch.tensor(0.0, device=device)

                # Anchor 2: Preserve pristine v10n punch ONLY on standing/squat opps (opp_ph >= 0.48m),
                # leaving h3_punch_net 100% FREE to adapt its Dorsal Hammer on low crawlers (opp_ph < 0.45m)!
                stand_m = (opp_ph_f[idx] >= 0.48).float().unsqueeze(-1)
                if stand_m.sum() > 8.0:
                    l_anc_punch = (((mp - punch_ref_all[idx]) ** 2) * stand_m).sum() / (stand_m.sum() * 27.0)
                else:
                    l_anc_punch = torch.tensor(0.0, device=device)

                # Anchor 3: Gentle H1 stability anchor on normal pre-30s states (when tune_h1)
                if h1_ref_all is not None and m1 is not None:
                    norm_h1_m = (opp_ph_f[idx] >= 0.37).float().unsqueeze(-1)
                    if norm_h1_m.sum() > 8.0:
                        l_anc_h1 = (((m1 - h1_ref_all[idx]) ** 2) * norm_h1_m).sum() / (norm_h1_m.sum() * 122.0)
                    else:
                        l_anc_h1 = torch.tensor(0.0, device=device)
                else:
                    l_anc_h1 = torch.tensor(0.0, device=device)

                loss = pl + 0.5 * vl - 0.0008 * ent.mean() + 1.2 * l_anc_dec + 0.35 * l_anc_punch + 0.40 * l_anc_h1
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
            "rose": it_rose,
            "hits_a": it_ha,
            "hits_cr": it_ha_cr,
            "hits_b": it_hb,
            "ko_win": it_kow,
            "ko_loss": it_kol,
            "ph_post": round(it_ph_post / max(n_post, 1), 3),
            "upz_post": round(it_upz_post / max(n_post, 1), 3),
            "kl": round(kl_s / max(cnt, 1), 4),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        # Composite prioritizes ZERO KO loss + crawler hits + total hit margin + clean rise!
        score = (
            (it_rew / H)
            + 0.45 * (it_ha - it_hb)
            + 0.70 * it_ha_cr
            + 3.5 * it_kow
            - 9.0 * it_kol
            + 6.0 * (it_upz_post / max(n_post, 1))
        )
        if it >= 20 and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": "phase5a_master_polish", "rec": rec})
        if it % 20 == 0 or it == 1 or it == args.updates:
            print(f"[P5A it={it:03d}/{args.updates}] {json.dumps(rec)}", flush=True)
        if it % 40 == 0 or it == args.updates:
            save_unified_policy(args.out_dir / f"model_{it}.pt", pol, prior_path, meta={"stage": "phase5a_master_polish", "rec": rec})

    write_json(
        args.out_dir / "train_history.json",
        {"seed": args.seed, "tune_h1": args.tune_h1, "best_score": best_score, "history": history},
    )
    print(f"[Phase 5A] DONE in {time.monotonic()-t0:.1f}s -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
