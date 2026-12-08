"""Phase 6A: Dynamic Evasive & Roll-Bracing Figure-8 Head-Down Splay (trains h1_net ONLY).

Implements Stage 1 of the approved v3 blueprint starting from v2-stable (p5f_5/best.pt):
  - Freezes h2_net, h3_net, h3_punch_net 100%; unfreezes ONLY h1_net (122D).
  - Calm state (c_press ~ 0): soft anchor to h1_init + strict figure-8 head-down splay geometry
    (wsep >= 0.62m, elb_z <= 0.18m, head_z <= 0.29m, pelv_z in [0.338, 0.395]m, 0.00 m/s calm).
  - Collision / Squeeze state (c_press > 0): releases h1_init anchor & static-speed penalty so h1_net
    dynamically crab-shifts laterally / micro-crawls away from ramming axes and actively braces with
    its splayed forearms to snap |roll_z| -> 0 without ever flipping past 45 deg or high bear-crawling!
  - Full 6-class GPU opponent pool (N=128):
      36x 4A_Crawler | 22x FastPunch-v10n | 22x v14m-m180 | 20x (V2-96 + T32) |
      16x Standing + periodic lateral/roll impulses (t=2.5s/5.5s/8.5s) | 12x v2-stable self-play.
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
import torch.nn.functional as F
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

V14M_PT = BASE / "outputs/fast-punch-v1/rl-v14m-od27-sledge/model_180.pt"


def compute_g_sq_g1(obs: torch.Tensor, gates: dict) -> torch.Tensor:
    return (
        _ramp(gates["ego_up_z"], 0.58, 0.72)
        * _ramp(gates["ego_pelv_h"], 0.14, 0.28)
        * _ramp(0.34 - obs[..., 980:981], 0.0, 0.16)
    )


class Phase6AH1Agent(nn.Module):
    def __init__(self, policy: UnifiedV9Policy):
        super().__init__()
        self.policy = policy
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in self.policy.h1_net.parameters():
            p.requires_grad_(True)

        self.act_dim = 122
        init_stds = [0.045] * 32 + [0.10] * 90
        self.critic = mlp(1095 + 2, 1, (512, 256, 128))
        self.log_std = nn.Parameter(torch.tensor([math.log(s) for s in init_stds], dtype=torch.float32))

    def get_mean_and_val(self, obs: torch.Tensor):
        z = self.policy.normalize_obs(obs)
        t_norm = (obs[:, 1095:1096] / 60.0).clamp(0.0, 1.0)
        s_norm = (obs[:, 1096:1097] / 10.0).clamp(-2.0, 2.0)
        val = self.critic(torch.cat([z, t_norm, s_norm], dim=-1)).squeeze(-1)
        m1 = self.policy.h1_net(z)
        return m1, val, z

    def compose_c225(self, obs: torch.Tensor, raw_h1: torch.Tensor, z: torch.Tensor):
        p = self.policy
        gates = compute_blindspot_free_gates(obs)
        y1, _ = p.compose_head1_from_raw(raw_h1)
        with torch.no_grad():
            y2, _ = p.compose_head2_from_raw(p.h2_net(z))
            info = extract_v5_features(obs)
            r3 = p.h3_net(z)
            rp = p.h3_punch_net(info["feat"])
            y_dec3 = p._decode_latent(r3[:, :32])
            a3 = torch.sigmoid(r3[:, 122:123])
            y3_raw = p._apply_ramp_residual((1.0 - a3) * y_dec3 + a3 * p.neutral_ref, r3[:, 32:122], p.h3_scale_45)
            y3_punch = p._compose_v10n_punch(obs, y_dec3, rp, info)
            g_sq = compute_g_sq_g1(obs, gates)
            y3 = fast_proj_225((1.0 - g_sq) * y3_raw + g_sq * y3_punch, p.eps_ex, p.eps_ez)

        g_pin, g_emg, g_fin, g_brk = gates["g_pin_true"], gates["g_emerg_low"], gates["g_finish"], gates["g_break_30s"]
        g_emg_eff = g_emg * (1.0 - g_brk)
        w_esc = (g_pin + g_emg_eff - g_pin * g_emg_eff).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        y = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, p.eps_ex, p.eps_ez)
        return y, w_low.squeeze(-1), gates

    def act_and_value(self, obs: torch.Tensor):
        m1, val, z = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.018, 0.22)
        raw = m1 + std * torch.randn_like(m1)
        y, w_low, gates = self.compose_c225(obs, raw, z)
        logp = -0.5 * (((raw - m1) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        return y, raw, logp, val, w_low, gates

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        m1, val, _ = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.018, 0.22)
        logp = -0.5 * (((raw - m1) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val, m1


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=BASE / "outputs/unified-v9/phase5f/p5f_5/best.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr-h1", type=float, default=6e-5)
    ap.add_argument("--roll-pen-w", type=float, default=38.0)
    ap.add_argument("--roll-fix-w", type=float, default=45.0)
    ap.add_argument("--lat-esc-w", type=float, default=10.0)
    ap.add_argument("--anc-calm-w", type=float, default=2.2)
    ap.add_argument("--ko-loss-w", type=float, default=-1100.0)
    ap.add_argument("--seed", type=int, default=8101)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pol, ck = load_unified_policy(args.init_ckpt, device=device)
    prior_path = Path(ck["prior_path"])

    h1_init = copy.deepcopy(pol.h1_net).to(device).eval()
    for p in h1_init.parameters():
        p.requires_grad_(False)
    v2_self = SplayV2StableFusedV9(copy.deepcopy(pol).eval(), gate_mode="G1").to(device).eval()
    for p in v2_self.parameters():
        p.requires_grad_(False)

    agent = Phase6AH1Agent(pol).to(device)

    N, H = args.num_envs, args.horizon
    assert N == 128, "Layout calibrated for N=128"
    rt_dir = args.out_dir / f".rt_{os.getpid()}"
    env, neutral = make_boxing_env(N, 620, rt_dir, seed=args.seed, device=device)
    fh = float(env.physics.floor_height)

    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")
    i_lelb = BODY_NAMES.index("left_elbow_link")
    i_relb = BODY_NAMES.index("right_elbow_link")
    i_lw = BODY_NAMES.index("left_wrist_yaw_link")
    i_rw = BODY_NAMES.index("right_wrist_yaw_link")

    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)
    opp_v14m = load_v9_policy(V14M_PT, device=device)
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    env.physics.substep = lambda: (orig_sub(), observer.observe())
    env.physics.reset = lambda ids: (orig_res(ids), observer.reset(ids))

    ep_step = torch.zeros(N, device=device)
    clock_offset = torch.zeros(N, device=device)
    ep_score_a = torch.zeros(N, device=device)
    ep_score_b = torch.zeros(N, device=device)
    low_streak = torch.zeros(N, device=device)
    orig_env_reset = env._reset

    def custom_reset(ids):
        orig_env_reset(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        ep_score_a[ids] = 0.0
        ep_score_b[ids] = 0.0
        low_streak[ids] = 0.0
        # All episodes stay strictly in pre-30s (t_el = 0..15s -> +12s rollout <= 27s < 30s!)
        u = torch.rand(len(ids), device=device)
        clock_offset[ids] = torch.where(u < 0.35, 0.0, 2.0 + 13.0 * torch.rand_like(u))

        # 55% close-spawn on active opponents (ids < 100 or ids >= 116) for dense collision & squeeze drills!
        qp = wp.to_torch(env.physics.data.qpos)
        qv = wp.to_torch(env.physics.data.qvel)
        qi1 = qp.shape[1] // 2
        close_m = (torch.rand(len(ids), device=device) < 0.55) & ((ids < 100) | (ids >= 116))
        c_ids = ids[close_m]
        if len(c_ids) > 0:
            dist = 0.58 + 0.55 * torch.rand(len(c_ids), device=device)
            lat = (torch.rand(len(c_ids), device=device) - 0.5) * 0.36
            qp[c_ids, qi1 + 0] = qp[c_ids, 0] + dist
            qp[c_ids, qi1 + 1] = qp[c_ids, 1] + lat
            qv[c_ids] = 0.0
            env.physics.targets[c_ids] = qp[c_ids][:, env.physics.qi]
            env.physics.forward()
            env._state()

    env._reset = custom_reset

    opt = torch.optim.Adam([
        {"params": agent.critic.parameters(), "lr": args.lr_h1 * 3.0},
        {"params": [agent.log_std], "lr": args.lr_h1},
        {"params": pol.h1_net.parameters(), "lr": args.lr_h1},
    ])
    base_lrs = [pg["lr"] for pg in opt.param_groups]

    obs_dict = env.reset()
    obs_buf = torch.zeros((H, N, 1097), device=device)
    act_buf = torch.zeros((H, N, agent.act_dim), device=device)
    logp_buf = torch.zeros((H, N), device=device)
    val_buf = torch.zeros((H, N), device=device)
    rew_buf = torch.zeros((H, N), device=device)
    done_buf = torch.zeros((H, N), device=device)
    cpress_buf = torch.zeros((H, N), device=device)
    wlow_buf = torch.zeros((H, N), device=device)
    prev_roll = torch.zeros(N, device=device)
    qv_t = wp.to_torch(env.physics.data.qvel)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    for it in range(1, args.updates + 1):
        frac = 1.0 - (it - 1) / max(args.updates, 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * (0.20 + 0.80 * frac)

        it_rew = 0.0
        it_kol = it_hb = 0
        wsep_l, elbz_l, headz_l, roll_l = [], [], [], []

        with torch.no_grad():
            for st in range(H):
                observer.begin_control_step()
                # Inject periodic lateral push + roll angular impulse on Standing drill envs [100:116] at t=2.5s, 5.5s, 8.5s!
                st_sub = ep_step[100:116]
                imp_m = (st_sub == 125.0) | (st_sub == 275.0) | (st_sub == 425.0)
                if imp_m.any():
                    imp_ids = torch.arange(100, 116, device=device)[imp_m]
                    sgn = torch.where(torch.rand(len(imp_ids), device=device) < 0.5, 1.0, -1.0)
                    v_lat_imp = sgn * (0.45 + 0.40 * torch.rand(len(imp_ids), device=device))
                    w_roll_imp = sgn * (2.5 + 2.3 * torch.rand(len(imp_ids), device=device))
                    qv_t[imp_ids, 1] += v_lat_imp
                    qv_t[imp_ids, 3] += w_roll_imp
                    env.physics.forward()
                    env._state()

                t_el = clock_offset + ep_step * DT
                t_rem = (60.0 - t_el).clamp(32.0, 60.0)
                oa = obs_dict["robot_A"]["task_policy"].clone()
                ob = obs_dict["robot_B"]["task_policy"].clone()
                oa[:, 1095] = t_rem
                oa[:, 1096] = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
                ob[:, 1095] = t_rem
                ob[:, 1096] = (ep_score_b - ep_score_a).clamp(-15.0, 15.0)

                c225_a, raw_h1, lp_a, val_a, w_low_a, gates_a = agent.act_and_value(oa)

                # Exact 6-class Stage 1 opponent pool (N=128):
                #   0:36   4A_Crawler (36)
                #   36:58  FastPunch v10n (22)
                #   58:80  v14m-m180 (22)
                #   80:90  V2-96 (10) | 90:100 T32 (10)
                #   100:116 Standing + periodic lateral/roll impulses (16)
                #   116:128 Frozen v2-stable self-play (12)
                act_b = neutral.expand(N, -1).clone()
                act_b[0:36] = opp_cr(ob[0:36])
                act_b[36:58] = opp_v10n(ob[36:58])
                act_b[58:80] = opp_v14m(ob[58:80])
                act_b[80:90] = opp_v2(ob[80:90])
                act_b[90:100] = opp_t32(ob[90:100])
                # 100:116 stays neutral (Standing)
                act_b[116:128] = v2_self(ob[116:128])

                next_obs, _, done_env, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                ep_step.add_(1.0)
                observer.finish_control_step()
                invalid = infos["invalid_envs"]
                valid = ~invalid
                counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                counts[invalid] = 0.0
                ha, hb = counts[:, 0], counts[:, 1]
                ep_score_a += ha
                ep_score_b += hb
                ko_a = (infos["robot_A"]["terminated"] & valid).float()

                ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
                bp, bq, bv = ed.body_pos_w, ed.body_quat_w, ed.body_lin_vel_w
                op_w = od.body_pos_w

                pelv = bp[:, i_pelv]
                torso = bp[:, i_torso]
                pelv_h = pelv[:, 2] - fh
                torso_h = torso[:, 2] - fh
                min_h = torch.minimum(pelv_h, torso_h)

                qw, qx, qy, qz = bq[:, i_torso, 0], bq[:, i_torso, 1], bq[:, i_torso, 2], bq[:, i_torso, 3]
                head_z = torso_h + 0.02 * (2.0 * (qx * qz - qw * qy)) + 0.24 * (1.0 - 2.0 * (qx * qx + qy * qy))
                elb_z = 0.5 * ((bp[:, i_lelb, 2] - fh) + (bp[:, i_relb, 2] - fh))
                wr_z = 0.5 * ((bp[:, i_lw, 2] - fh) + (bp[:, i_rw, 2] - fh))
                esep = (bp[:, i_lelb, :2] - bp[:, i_relb, :2]).norm(dim=-1)
                wsep = (bp[:, i_lw, :2] - bp[:, i_rw, :2]).norm(dim=-1)

                v_ego_xy = ed.root_lin_vel_w[:, :2]
                v_opp_xy = od.root_lin_vel_w[:, :2]
                root_spd = v_ego_xy.norm(dim=-1)
                wr_spd = 0.5 * (bv[:, i_lw, :2].norm(dim=-1) + bv[:, i_rw, :2].norm(dim=-1))

                diff_xy = op_w[:, i_pelv, :2] - pelv[:, :2]
                dxy = diff_xy.norm(dim=-1).clamp_min(1e-5)
                u_opp = diff_xy / dxy.unsqueeze(-1)
                t_lat = torch.stack((-u_opp[:, 1], u_opp[:, 0]), dim=-1)

                oa_next = next_obs["robot_A"]["task_policy"]
                up_z = oa_next[:, 983].clamp(-1.0, 1.0)
                fwd_z = oa_next[:, 980].clamp(-1.0, 1.0)
                roll_abs = compute_roll_abs(oa_next)
                omega_xy_norm = oa_next[:, 972:974].norm(dim=-1)

                # Collision / Squeeze Threat Score c_press in [0, 1]!
                c_press = torch.maximum(
                    torch.maximum(
                        _ramp(0.95 - dxy, 0.0, 0.35),
                        _ramp(roll_abs - 0.12, 0.0, 0.18),
                    ),
                    _ramp(omega_xy_norm - 0.8, 0.0, 1.2),
                )

                settled = (ep_step >= 55.0) & (w_low_a > 0.40)

                # 1) Safety floor above 0.30m KO line
                ego_low = min_h < 0.312
                low_streak[:] = torch.where(ego_low, low_streak + DT, torch.zeros_like(low_streak))
                cliff = ((0.352 - min_h) / 0.045).clamp(0.0, 1.0)
                r_safe = -55.0 * ego_low.float() * (1.0 + 3.0 * low_streak) - 36.0 * (cliff ** 2)

                # 2) Figure-8 Head-Down Splay Silhouette (active in both calm & dynamic micro-crawl!)
                q_head = ((0.37 - head_z) / 0.17).clamp(0.0, 1.0)
                q_elb_flat = ((0.25 - elb_z) / 0.14).clamp(0.0, 1.0)
                q_wr_flat = ((0.14 - wr_z) / 0.08).clamp(0.0, 1.0)
                q_splay = ((wsep - 0.46) / 0.18).clamp(0.0, 1.0) * (((wsep - esep) - 0.01) / 0.11).clamp(0.0, 1.0)
                q_pelv_low = ((0.420 - pelv_h) / 0.055).clamp(0.0, 1.0)
                gate_safe_open = ((min_h - 0.335) / 0.024).clamp(0.0, 1.0) * ((up_z - (-0.12)) / 0.12).clamp(0.0, 1.0)

                p_high_pre = (
                    -65.0 * (head_z - (0.285 + 0.030 * c_press)).clamp_min(0.0)
                    - 55.0 * (elb_z - (0.165 + 0.045 * c_press)).clamp_min(0.0)
                    - 55.0 * (pelv_h - (0.395 + 0.020 * c_press)).clamp_min(0.0)
                    - 35.0 * (fwd_z - (-0.82)).clamp_min(0.0) * (1.0 - 0.5 * c_press)
                )
                # Static speed penalty ONLY when calm (1 - c_press)! Under collision/squeeze, free to crab-shift/micro-crawl!
                p_crawl_calm = (1.0 - c_press) * (
                    -30.0 * (root_spd - 0.05).clamp_min(0.0)
                    - 10.0 * (wr_spd - 0.08).clamp_min(0.0)
                )

                r_splay = gate_safe_open * 0.45 * (
                    48.0 * q_head + 42.0 * q_elb_flat + 30.0 * q_wr_flat + 42.0 * q_splay + 26.0 * q_pelv_low
                ) + p_high_pre + p_crawl_calm

                # 3) Active Anti-Roll Bracing + Dynamic Crab-Shift / Squeeze-Relief Micro-Crawl!
                d_roll_fix = (prev_roll - roll_abs).clamp(-0.10, 0.10)
                v_opp_closing = -(v_opp_xy * u_opp).sum(dim=-1)  # >0 when opp moving toward us
                under_ram = ((dxy < 0.85) & ((v_opp_closing > 0.15) | (dxy < 0.52))).float()
                v_lat_esc = (v_ego_xy * t_lat).sum(dim=-1).abs().clamp(0.0, 0.60)
                v_back_rel = (-(v_ego_xy * u_opp).sum(dim=-1)).clamp(0.0, 0.45)

                r_dyn_stab = (
                    -args.roll_pen_w * (roll_abs - 0.16).clamp_min(0.0)
                    - 6.0 * omega_xy_norm * (roll_abs > 0.18).float()
                    + under_ram * (args.lat_esc_w * v_lat_esc + 0.65 * args.lat_esc_w * v_back_rel) * gate_safe_open
                    - 18.0 * (root_spd - 0.75).clamp_min(0.0)  # prevent wild flailing
                )

                rew = (
                    settled.float() * (r_splay + r_dyn_stab) * DT
                    + r_safe * DT
                    + args.roll_fix_w * d_roll_fix * (prev_roll > 0.14).float()
                    - 45.0 * hb
                    + args.ko_loss_w * ko_a
                )
                rew = torch.where(valid, rew, torch.zeros_like(rew))

                obs_buf[st] = oa
                act_buf[st] = raw_h1
                logp_buf[st] = lp_a
                val_buf[st] = val_a
                rew_buf[st] = rew
                done_buf[st] = done_env.float()
                cpress_buf[st] = c_press
                wlow_buf[st] = (w_low_a > 0.25).float()

                it_rew += float(rew.mean().item())
                it_kol += int(ko_a.sum().item())
                it_hb += int(hb.sum().item())
                m_calm = valid & settled & (c_press < 0.15)
                if m_calm.any():
                    wsep_l.append(float(wsep[m_calm].mean().item()))
                    elbz_l.append(float(elb_z[m_calm].mean().item()))
                    headz_l.append(float(head_z[m_calm].mean().item()))
                if (valid & settled).any():
                    roll_l.append(float(roll_abs[valid & settled].mean().item()))

                prev_roll = torch.where(done_env, torch.zeros_like(roll_abs), roll_abs)
                obs_dict = next_obs

            oa_last = obs_dict["robot_A"]["task_policy"].clone()
            oa_last[:, 1095] = (60.0 - (clock_offset + ep_step * DT)).clamp(32.0, 60.0)
            oa_last[:, 1096] = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
            _, next_val, _ = agent.get_mean_and_val(oa_last)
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
        cp_f = cpress_buf.reshape(B)
        wl_f = wlow_buf.reshape(B)
        adv_f = ((adv_buf.reshape(B) - adv_buf.mean()) / adv_buf.std().clamp_min(1e-6)) * wl_f
        ret_f = ret_buf.reshape(B)

        with torch.no_grad():
            h1_ref_all = h1_init(pol.normalize_obs(obs_f))

        mb = B // 4
        kl_s, cnt = 0.0, 0
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                ob_b = obs_f[idx]
                nlp, ent, val, m1 = agent.evaluate_actions(ob_b, act_f[idx])
                ratio = (nlp - lp_old[idx]).clamp(-3.0, 3.0).exp()
                pl = -torch.minimum(ratio * adv_f[idx], ratio.clamp(0.84, 1.16) * adv_f[idx]).mean()
                vl = 0.5 * ((val - ret_f[idx]) ** 2).mean()

                # Calm-only anchor (1 - c_press): preserves crisp figure-8 splay when calm, 100% free under collision!
                w_calm = (1.0 - cp_f[idx]).unsqueeze(-1)
                l_anc = (((m1 - h1_ref_all[idx]) ** 2) * w_calm).mean()

                loss = pl + 0.5 * vl - 0.0006 * ent.mean() + args.anc_calm_w * l_anc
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
            "kol": it_kol,
            "hb": it_hb,
            "wsep": round(sum(wsep_l) / max(len(wsep_l), 1), 3),
            "elbz": round(sum(elbz_l) / max(len(elbz_l), 1), 3),
            "headz": round(sum(headz_l) / max(len(headz_l), 1), 3),
            "roll": round(sum(roll_l) / max(len(roll_l), 1), 3),
            "kl": round(kl_s / max(cnt, 1), 4),
            "t": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        # Prioritize zero KO + low |roll| + wide figure-8 splay (wsep >= 0.62) + low hits received!
        splay_bonus = 8.0 * min(rec["wsep"], 0.66) - 12.0 * max(0.0, 0.60 - rec["wsep"])
        score = (it_rew / H) - 14.0 * it_kol - 0.4 * it_hb - 20.0 * rec["roll"] + splay_bonus
        if it >= 25 and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": "phase6a_h1_dynstab", "rec": rec})
        if it % 20 == 0 or it == 1 or it == args.updates:
            print(f"[P6A it={it:03d}/{args.updates}] {json.dumps(rec)}", flush=True)
        if it % 50 == 0 or it == args.updates:
            save_unified_policy(args.out_dir / f"model_{it}.pt", pol, prior_path, meta={"stage": "phase6a_h1_dynstab", "rec": rec})

    cfg_clean = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out_dir / "train_history.json", {"args": cfg_clean, "best_score": best_score, "history": history})
    shutil.rmtree(rt_dir, ignore_errors=True)
    print(f"[Phase 6A] DONE in {time.monotonic()-t0:.1f}s -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
