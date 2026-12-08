"""Phase 5D v3 (Game-Theoretically Watertight Co-Training):
  - 100% Frozen Head 2 (89.06% PINS64) & 100% Frozen h3_punch_net (8W/2D/0L v10n Deep-Squat Straight Punch + Dorsal Hammer).
  - Eliminates early-standing reward hacking via:
      1) Mandatory was_splayed_low prerequisite on coupled envs: post-30s stand-up & combat rewards are ONLY unlocked
         if the agent genuinely held head-low + flat non-supporting elbows/wrists + wide splay before 30s!
      2) Explicit high-posture & bear-crawl bleed during settled pre-30s (ep_step >= 65) + additive dense ramps for
         head_z <= 0.20m, elb_z <= 0.105m, wr_z <= 0.055m, wsep >= 0.64m > esep, pelv_h ~ 0.365m, spd < 0.05.
      3) Multiplicative gate_safe_open (min_h >= 0.335m & up_z >= upz_floor) preventing 0.30m floor KOs and
         holomotion-v2 -0.15 irreversible lock zone!
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from holoboxing.training.motion_prior import load_prior
from holoboxing.training.rsl_rl.modules.actor_critic import mlp
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS
from train_fast_punch_v5_alternating import extract_v5_features
from train_fast_punch_v9_deepsquat import load_v9_policy
from train_phase3_specialist_ppo import (
    CRAWLER_4A_PT,
    SWEEP_V3_PT,
    T32_PT,
    V10N_PT,
    V2C_PT,
    _resolve_opp_ckpt,
)
from unified_policy import UnifiedV9Policy, fast_proj_225, make_boxing_env, save_unified_policy


def load_and_widen_v9(ckpt_path: Path, h1_pos: float, h1_rot: float, h3_pos: float, h3_rot: float, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    prior_path = Path(ck["prior_path"])
    prior, _ = load_prior(prior_path, device=device, frozen=True)
    cfg = dict(ck["config"])
    old_h1_p, old_h1_r = float(cfg["h1_pos_scale"]), float(cfg["h1_rot_scale"])
    old_h3_p, old_h3_r = float(cfg["h3_pos_scale"]), float(cfg["h3_rot_scale"])
    cfg["h1_pos_scale"] = float(h1_pos)
    cfg["h1_rot_scale"] = float(h1_rot)
    cfg["h3_pos_scale"] = float(h3_pos)
    cfg["h3_rot_scale"] = float(h3_rot)

    pol = UnifiedV9Policy(decoder=prior.decoder, neutral_ref=ck["neutral_ref"].to(device), **cfg).to(device)
    pol.load_state_dict(ck["state_dict"], strict=True)

    with torch.no_grad():
        for net in (pol.h1_net, pol.h3_net):
            w_lat = net[-1].weight[:32]
            b_lat = net[-1].bias[:32]
            avg_norm = (w_lat.norm(dim=1).mean() * 2.5 + b_lat.norm() / 5.6).clamp_min(0.25)
            w_lat.div_(avg_norm)
            b_lat.div_(avg_norm)

        r1_90 = torch.tensor([old_h1_p / h1_pos] * 3 + [old_h1_r / h1_rot] * 6, device=device, dtype=torch.float32).repeat(10)
        pol.h1_net[-1].weight[32:122].mul_(r1_90.unsqueeze(1))
        pol.h1_net[-1].bias[32:122].mul_(r1_90)

        r3_90 = torch.tensor([old_h3_p / h3_pos] * 3 + [old_h3_r / h3_rot] * 6, device=device, dtype=torch.float32).repeat(10)
        pol.h3_net[-1].weight[32:122].mul_(r3_90.unsqueeze(1))
        pol.h3_net[-1].bias[32:122].mul_(r3_90)

    return pol, prior_path


def _split_mean(raw: torch.Tensor) -> torch.Tensor:
    z_u = F.normalize(raw[:, :32], dim=-1, eps=1e-6)
    return torch.cat([z_u, raw[:, 32:]], dim=-1)


def _gauss_logp(u: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return -0.5 * (((u - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--h1-pos-scale", type=float, default=0.58)
    ap.add_argument("--h1-rot-scale", type=float, default=1.10)
    ap.add_argument("--h3-pos-scale", type=float, default=0.64)
    ap.add_argument("--h3-rot-scale", type=float, default=1.12)
    ap.add_argument("--splay-w", type=float, default=1.25)
    ap.add_argument("--stand-w", type=float, default=1.15)
    ap.add_argument("--wsep-target", type=float, default=0.64)
    ap.add_argument("--upz-floor", type=float, default=-0.03)
    ap.add_argument("--ko-loss-w", type=float, default=620.0)
    ap.add_argument("--lr", type=float, default=9.0e-5)
    ap.add_argument("--target-kl", type=float, default=1.35)
    ap.add_argument("--seed", type=int, default=9301)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pol, prior_path = load_and_widen_v9(
        args.init_ckpt, args.h1_pos_scale, args.h1_rot_scale, args.h3_pos_scale, args.h3_rot_scale, device=device
    )

    for p in pol.parameters():
        p.requires_grad_(False)
    for p in pol.h1_net.parameters():
        p.requires_grad_(True)
    for p in pol.h3_net.parameters():
        p.requires_grad_(True)

    N, T = args.num_envs, args.horizon
    ep_max_steps = 360
    rt_dir = args.out_dir / ("rt_" + str(os.getpid()))
    env, neutral = make_boxing_env(N, ep_max_steps, rt_dir, seed=args.seed, device=device)
    fh = float(env.physics.floor_height)

    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()
    opp_sw3 = load_policy(_resolve_opp_ckpt(SWEEP_V3_PT, CRAWLER_4A_PT)).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device).eval()

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    env.physics.substep = lambda: (orig_sub(), observer.observe())

    idx_all = torch.arange(N, device=device)
    is_pure_open = idx_all >= 104

    ep_step = torch.zeros(N, device=device)
    clock_offset = torch.zeros(N, device=device)
    ep_score_a = torch.zeros(N, device=device)
    ep_score_b = torch.zeros(N, device=device)
    low_streak = torch.zeros(N, device=device)
    was_splayed_low = torch.zeros(N, dtype=torch.bool, device=device)
    was_upright = torch.zeros(N, dtype=torch.bool, device=device)

    def c_rst(ids=None):
        orig_res(ids)
        observer.reset(ids)
        idx = torch.arange(N, device=device) if ids is None else (ids if torch.is_tensor(ids) else torch.as_tensor(ids, device=device, dtype=torch.long))
        if len(idx) == 0:
            return
        ep_step[idx] = 0.0
        ep_score_a[idx] = 0.0
        ep_score_b[idx] = 0.0
        low_streak[idx] = 0.0
        was_splayed_low[idx] = False
        was_upright[idx] = False

        m_open = is_pure_open[idx]
        m_coup = ~m_open
        if bool(m_coup.any()):
            c_ids = idx[m_coup]
            clock_offset[c_ids] = 25.6 + 0.8 * torch.rand(len(c_ids), device=device)
        if bool(m_open.any()):
            o_ids = idx[m_open]
            clock_offset[o_ids] = 3.0 + 4.0 * torch.rand(len(o_ids), device=device)

    env.physics.reset = c_rst

    pid = [BODY_NAMES.index(n) for n in POINTS]
    i_pelv = pid[0]
    i_torso = BODY_NAMES.index("torso_link")
    i_lelb = BODY_NAMES.index("left_elbow_link")
    i_relb = BODY_NAMES.index("right_elbow_link")
    i_lw = BODY_NAMES.index("left_wrist_yaw_link")
    i_rw = BODY_NAMES.index("right_wrist_yaw_link")
    i_la, i_ra = pid[3], pid[4]

    obs = env.reset()
    with torch.no_grad():
        clock_offset[52:104] = 27.6 + 0.5 * torch.rand(52, device=device)

    critic_dim = obs["robot_A"]["critic"].shape[-1]
    critic = mlp(critic_dim + 4, 1, (512, 256, 128)).to(device)

    init_s1 = [math.log(0.05)] * 32 + [math.log(0.14)] * 90
    init_s3 = [math.log(0.035)] * 32 + [math.log(0.10)] * 91
    log_std_h1 = nn.Parameter(torch.tensor(init_s1, device=device, dtype=torch.float32))
    log_std_h3 = nn.Parameter(torch.tensor(init_s3, device=device, dtype=torch.float32))

    act_dim = 122 + 123
    optimizer = torch.optim.Adam(
        [
            {"params": critic.parameters(), "lr": 3.5e-4},
            {"params": pol.h1_net.parameters(), "lr": args.lr},
            {"params": pol.h3_net.parameters(), "lr": args.lr * 0.80},
            {"params": [log_std_h1, log_std_h3], "lr": args.lr * 0.5},
        ],
        eps=1e-5,
    )
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    buf_obs = torch.zeros((T, N, 1097), device=device)
    buf_crit = torch.zeros((T, N, critic_dim + 4), device=device)
    buf_act = torch.zeros((T, N, act_dim), device=device)
    buf_logp = torch.zeros((T, N), device=device)
    buf_m1 = torch.zeros((T, N), device=device)
    buf_m3 = torch.zeros((T, N), device=device)
    buf_rew = torch.zeros((T, N), device=device)
    buf_done = torch.zeros((T, N), device=device)
    buf_val = torch.zeros((T, N), device=device)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    for it in range(1, args.updates + 1):
        frac = 1.0 - (it - 1) / max(args.updates, 1)
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * (0.20 + 0.80 * frac)

        pol.eval()
        op_ph_l, op_hz_l, op_elbz_l, op_wrz_l, op_wsep_l, op_upz_l, op_spd_l = [], [], [], [], [], [], []
        po_ph_l, po_upz_l = [], []
        it_splay_ok, it_stood, it_ha, it_ha_cr, it_hb_pre, it_hb_post, it_kow, it_kol = 0, 0, 0, 0, 0, 0, 0, 0

        with torch.no_grad():
            s1 = torch.cat([log_std_h1[:32].clamp(-3.8, -2.1), log_std_h1[32:].clamp(-3.0, -1.1)]).exp()
            s3 = torch.cat([log_std_h3[:32].clamp(-3.8, -2.4), log_std_h3[32:].clamp(-3.2, -1.3)]).exp()

            for t in range(T):
                observer.begin_control_step()
                oa = obs["robot_A"]["task_policy"].clone()
                ob = obs["robot_B"]["task_policy"].clone()
                t_rem = (60.0 - clock_offset - ep_step * DT).clamp(0.0, 60.0)
                sdiff = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
                oa[:, 1095] = t_rem
                oa[:, 1096] = sdiff
                ob[:, 1095] = t_rem
                ob[:, 1096] = -sdiff

                post_flag = (t_rem <= 30.1).float()
                ca = torch.cat(
                    [
                        obs["robot_A"]["critic"],
                        (t_rem / 60.0).unsqueeze(-1),
                        post_flag.unsqueeze(-1),
                        was_splayed_low.float().unsqueeze(-1),
                        (sdiff / 10.0).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                val = critic(ca).squeeze(-1)

                z_obs = pol.normalize_obs(oa)
                gates = compute_blindspot_free_gates(oa)
                info = extract_v5_features(oa)

                m_h1 = _split_mean(pol.h1_net(z_obs))
                m_h3 = _split_mean(pol.h3_net(z_obs))
                m_p = pol.h3_punch_net(info["feat"])

                u_h1 = m_h1 + s1 * torch.randn_like(m_h1)
                u_h3 = m_h3 + s3 * torch.randn_like(m_h3)

                y1, _ = pol.compose_head1_from_raw(u_h1)
                y2, _ = pol.compose_head2_from_raw(pol.h2_net(z_obs))
                y3, _, g_sq = pol.compose_head3_from_raw(oa, u_h3, m_p, gates, info)

                w_esc = (gates["g_pin_true"] + gates["g_emerg_low"] - gates["g_pin_true"] * gates["g_emerg_low"]).clamp(0.0, 1.0)
                w_box = (1.0 - w_esc) * gates["g_break_30s"] * (1.0 - 0.50 * gates["g_finish"] * (1.0 - g_sq))
                w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)

                m1_f = (w_low.squeeze(-1) > 0.02).float()
                m3_f = (w_box.squeeze(-1) > 0.02).float()
                logp = m1_f * _gauss_logp(u_h1, m_h1, s1) + m3_f * _gauss_logp(u_h3, m_h3, s3)
                u_cat = torch.cat([u_h1, u_h3], dim=-1)

                act_a = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, pol.eps_ex, pol.eps_ez)

                act_b = neutral.expand(N, -1).clone()
                act_b[2::8] = opp_v2(ob[2::8])
                act_b[3::8] = opp_t32(ob[3::8])
                act_b[4::8] = opp_cr(ob[4::8])
                act_b[5::8] = opp_sw3(ob[5::8])
                act_b[6::8] = opp_v10n(ob[6::8])
                act_b[7::8] = opp_v10n(ob[7::8])

                next_obs, _, done_env, infos = env.step({"robot_A": act_a, "robot_B": act_b})
                ep_step.add_(1.0)
                max_f, imp = observer.finish_control_step()

                invalid = infos["invalid_envs"]
                valid = ~invalid
                counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                counts[invalid] = 0.0
                ha, hb = counts[:, 0], counts[:, 1]
                ep_score_a += ha
                ep_score_b += hb
                ta = infos["robot_A"]["terminated"] & valid
                tb = infos["robot_B"]["terminated"] & valid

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
                root_spd = ed.root_lin_vel_w[:, :2].norm(dim=-1)
                wr_spd = 0.5 * (bv[:, i_lw, :2].norm(dim=-1) + bv[:, i_rw, :2].norm(dim=-1))

                la, ra = bp[:, i_la], bp[:, i_ra]
                ank_d_xy = (0.5 * (la[:, :2] + ra[:, :2]) - pelv[:, :2]).norm(dim=-1)
                oa_next = next_obs["robot_A"]["task_policy"]
                up_z = oa_next[:, 983].clamp(-1.0, 1.0)
                opp_pelv_h = op_w[:, i_pelv, 2] - fh
                opp_is_low = (opp_pelv_h < 0.45).float()

                ego_low = min_h < 0.310
                low_streak[:] = torch.where(ego_low, low_streak + DT, torch.zeros_like(low_streak))
                cliff = ((0.350 - min_h) / 0.045).clamp(0.0, 1.0)
                r_safe = -60.0 * ego_low.float() * (1.0 + 3.0 * low_streak) - 38.0 * (cliff ** 2)

                in_pre = (t_rem > 30.25) & (w_esc.squeeze(-1) < 0.25)
                settled = in_pre & (ep_step >= 65.0)
                gate_safe_open = ((min_h - 0.335) / 0.024).clamp(0.0, 1.0) * ((up_z - args.upz_floor) / 0.12).clamp(0.0, 1.0)

                q_head = ((0.37 - head_z) / 0.17).clamp(0.0, 1.0)
                q_elb_flat = ((0.24 - elb_z) / 0.135).clamp(0.0, 1.0)
                q_wr_flat = ((0.13 - wr_z) / 0.075).clamp(0.0, 1.0)
                q_splay = ((wsep - (args.wsep_target - 0.18)) / 0.18).clamp(0.0, 1.0) * (((wsep - esep) - 0.01) / 0.11).clamp(0.0, 1.0)
                q_pelv_low = ((0.415 - pelv_h) / 0.050).clamp(0.0, 1.0)

                p_high_pre = (
                    -65.0 * (head_z - 0.28).clamp_min(0.0)
                    - 60.0 * (elb_z - 0.155).clamp_min(0.0)
                    - 50.0 * (wr_z - 0.085).clamp_min(0.0)
                    - 55.0 * (pelv_h - 0.390).clamp_min(0.0)
                )
                p_crawl = -32.0 * (root_spd - 0.05).clamp_min(0.0) - 11.0 * (wr_spd - 0.08).clamp_min(0.0)
                p_over_invert = -42.0 * (args.upz_floor + 0.04 - up_z).clamp_min(0.0)

                r_open = gate_safe_open * args.splay_w * (
                    48.0 * q_head
                    + 42.0 * q_elb_flat
                    + 32.0 * q_wr_flat
                    + 40.0 * q_splay
                    + 26.0 * q_pelv_low
                ) + p_high_pre + p_crawl + p_over_invert

                now_splay_ok = settled & (min_h >= 0.340) & (head_z <= 0.295) & (elb_z <= 0.175) & (wr_z <= 0.090) & (wsep >= 0.54)
                first_splay = now_splay_ok & (~was_splayed_low)
                was_splayed_low[:] = was_splayed_low | now_splay_ok
                it_splay_ok += int(first_splay.sum().item())

                in_post = (t_rem <= 30.05) & (w_esc.squeeze(-1) < 0.25)
                splay_cert = was_splayed_low.float()

                now_ready = in_post & was_splayed_low & (pelv_h >= 0.44) & (up_z >= 0.68)
                first_ready = now_ready & (~was_upright)
                was_upright[:] = was_upright | now_ready
                it_stood += int(first_ready.sum().item())

                feet_under = ((0.64 - ank_d_xy) / 0.46).clamp(0.0, 1.0)
                up_prog = ((up_z - (-0.15)) / 0.95).clamp(0.0, 1.0)
                pelv_stand = ((pelv_h - 0.34) / 0.15).clamp(0.0, 1.0) * ((0.72 - pelv_h) / 0.14).clamp(0.0, 1.0)
                r_rise = args.stand_w * (
                    splay_cert * (38.0 * feet_under + 52.0 * up_prog + 44.0 * pelv_stand + 36.0 * now_ready.float())
                    - 42.0 * (0.45 - pelv_h).clamp_min(0.0)
                    - 34.0 * (0.68 - up_z).clamp_min(0.0)
                )

                up_gate = was_upright.float()
                hand_imp_a = imp[:, :6].sum(dim=-1)
                r_combat_ev = (
                    35.0 * first_splay.float()
                    + 135.0 * first_ready.float()
                    + in_post.float() * up_gate * (1.0 - opp_is_low) * (42.0 * ha)
                    + in_post.float() * up_gate * opp_is_low * (95.0 * ha + 1.6 * (hand_imp_a - 0.8).clamp(0.0, 8.0))
                    - in_pre.float() * (75.0 * hb)
                    - in_post.float() * (26.0 * hb)
                    + in_post.float() * up_gate * 360.0 * (tb & (~ta)).float()
                    - args.ko_loss_w * ta.float()
                )

                r_cont = settled.float() * r_open + in_post.float() * r_rise + r_safe
                rew = r_cont * DT + r_combat_ev
                rew = torch.where(valid, rew, torch.zeros_like(rew))

                m_op_stat = valid & settled
                if bool(m_op_stat.any()):
                    op_ph_l.append(float(pelv_h[m_op_stat].mean().item()))
                    op_hz_l.append(float(head_z[m_op_stat].mean().item()))
                    op_elbz_l.append(float(elb_z[m_op_stat].mean().item()))
                    op_wrz_l.append(float(wr_z[m_op_stat].mean().item()))
                    op_wsep_l.append(float(wsep[m_op_stat].mean().item()))
                    op_upz_l.append(float(up_z[m_op_stat].mean().item()))
                    op_spd_l.append(float(root_spd[m_op_stat].mean().item()))

                m_po_stat = valid & in_post & (t_rem <= 28.8)
                if bool(m_po_stat.any()):
                    po_ph_l.append(float(pelv_h[m_po_stat].mean().item()))
                    po_upz_l.append(float(up_z[m_po_stat].mean().item()))

                it_ha += int((ha * in_post.float() * up_gate).sum().item())
                it_ha_cr += int((ha * in_post.float() * up_gate * opp_is_low).sum().item())
                it_hb_pre += int((hb * in_pre.float()).sum().item())
                it_hb_post += int((hb * in_post.float()).sum().item())
                it_kow += int((tb & (~ta) & in_post & was_upright).sum().item())
                it_kol += int(ta.sum().item())

                buf_obs[t] = oa
                buf_crit[t] = ca
                buf_act[t] = u_cat
                buf_logp[t] = logp
                buf_m1[t] = m1_f
                buf_m3[t] = m3_f
                buf_rew[t] = rew
                buf_done[t] = (done_env | invalid).float()
                buf_val[t] = val
                obs = next_obs

            t_rem_l = (60.0 - clock_offset - ep_step * DT).clamp(0.0, 60.0)
            sdiff_l = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)
            ca_last = torch.cat(
                [
                    obs["robot_A"]["critic"],
                    (t_rem_l / 60.0).unsqueeze(-1),
                    (t_rem_l <= 30.1).float().unsqueeze(-1),
                    was_splayed_low.float().unsqueeze(-1),
                    (sdiff_l / 10.0).unsqueeze(-1),
                ],
                dim=-1,
            )
            last_val = critic(ca_last).squeeze(-1)
            adv = torch.zeros_like(buf_rew)
            gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nt = 1.0 - buf_done[t]
                nv = last_val if t == T - 1 else buf_val[t + 1]
                gae = (buf_rew[t] + 0.99 * nv * nt - buf_val[t]) + 0.99 * 0.95 * nt * gae
                adv[t] = gae
            ret = adv + buf_val

        B = T * N
        b_obs = buf_obs.reshape(B, -1)
        b_crit = buf_crit.reshape(B, -1)
        b_act = buf_act.reshape(B, -1)
        b_logp = buf_logp.reshape(B)
        b_m1 = buf_m1.reshape(B)
        b_m3 = buf_m3.reshape(B)
        b_adv = adv.reshape(B)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(B)

        mb = B // 4
        pol.train()
        kl_acc, n_mb = 0.0, 0
        stop_kl = False
        for ep_i in range(4):
            if stop_kl:
                break
            perm = torch.randperm(B, device=device)
            for st in range(0, B, mb):
                idx = perm[st : st + mb]
                z_mb = pol.normalize_obs(b_obs[idx])
                raw1 = pol.h1_net(z_mb)
                raw3 = pol.h3_net(z_mb)
                m_h1 = _split_mean(raw1)
                m_h3 = _split_mean(raw3)
                s1 = torch.cat([log_std_h1[:32].clamp(-3.8, -2.1), log_std_h1[32:].clamp(-3.0, -1.1)]).exp()
                s3 = torch.cat([log_std_h3[:32].clamp(-3.8, -2.4), log_std_h3[32:].clamp(-3.2, -1.3)]).exp()

                u1_mb = b_act[idx, :122]
                u3_mb = b_act[idx, 122:245]
                nlp = b_m1[idx] * _gauss_logp(u1_mb, m_h1, s1) + b_m3[idx] * _gauss_logp(u3_mb, m_h3, s3)
                ent = (
                    b_m1[idx].mean() * (0.5 + 0.5 * math.log(2.0 * math.pi) + s1.log()).sum()
                    + b_m3[idx].mean() * (0.5 + 0.5 * math.log(2.0 * math.pi) + s3.log()).sum()
                )

                active_m = ((b_m1[idx] + b_m3[idx]) > 0.0).float()
                with torch.no_grad():
                    cur_kl = float(((b_logp[idx] - nlp) * active_m).abs().sum().item() / (active_m.sum().item() + 1e-5))
                if ep_i > 0 and cur_kl > args.target_kl:
                    stop_kl = True
                    break

                l_reg = 0.02 * ((raw1[:, :32].norm(dim=-1) - 1.0) ** 2 + (raw3[:, :32].norm(dim=-1) - 1.0) ** 2).mean()
                ratio = ((nlp - b_logp[idx]) * active_m).clamp(-2.5, 2.5).exp()
                surr = torch.minimum(ratio * b_adv[idx], ratio.clamp(0.82, 1.18) * b_adv[idx])
                pl = -(surr * active_m).sum() / (active_m.sum() + 1e-5)
                val = critic(b_crit[idx]).squeeze(-1)
                vl = 0.5 * ((val - b_ret[idx]) ** 2).mean()

                loss = pl + 0.8 * vl - 0.0015 * ent + l_reg
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in list(pol.parameters()) + list(critic.parameters()) + [log_std_h1, log_std_h3] if p.requires_grad],
                    0.8,
                )
                optimizer.step()
                kl_acc += cur_kl
                n_mb += 1

        rec = {
            "it": it,
            "op_ph": round(float(np.mean(op_ph_l)), 3) if op_ph_l else 0.39,
            "op_hz": round(float(np.mean(op_hz_l)), 3) if op_hz_l else 0.34,
            "op_elbz": round(float(np.mean(op_elbz_l)), 3) if op_elbz_l else 0.20,
            "op_wrz": round(float(np.mean(op_wrz_l)), 3) if op_wrz_l else 0.07,
            "op_wsep": round(float(np.mean(op_wsep_l)), 3) if op_wsep_l else 0.61,
            "op_upz": round(float(np.mean(op_upz_l)), 3) if op_upz_l else 0.30,
            "op_spd": round(float(np.mean(op_spd_l)), 3) if op_spd_l else 0.12,
            "splay_ok": it_splay_ok,
            "stood": it_stood,
            "po_ph": round(float(np.mean(po_ph_l)), 3) if po_ph_l else 0.48,
            "po_upz": round(float(np.mean(po_upz_l)), 3) if po_upz_l else 0.80,
            "ha": it_ha,
            "ha_cr": it_ha_cr,
            "hb_pre": it_hb_pre,
            "hb_po": it_hb_post,
            "kow": it_kow,
            "kol": it_kol,
            "kl": round(kl_acc / max(n_mb, 1), 4),
            "t_s": round(time.monotonic() - t0, 1),
        }
        history.append(rec)

        splay_qual = (
            55.0 * max(0.0, 0.34 - rec["op_hz"])
            + 55.0 * max(0.0, 0.205 - rec["op_elbz"])
            + 30.0 * max(0.0, 0.08 - rec["op_wrz"])
            + 25.0 * min(0.20, max(0.0, rec["op_wsep"] - 0.52))
            - 25.0 * max(0.0, rec["op_spd"] - 0.05)
        )
        score = (
            splay_qual
            + 30.0 * rec["po_upz"]
            + 0.8 * it_stood
            + 0.35 * (it_ha - it_hb_post)
            - 1.5 * it_hb_pre
            + 3.0 * it_kow
            - 10.0 * it_kol
        )
        qualifies = (
            it >= 35
            and rec["op_hz"] <= 0.275
            and rec["op_elbz"] <= 0.155
            and rec["op_wrz"] <= 0.075
            and rec["op_wsep"] >= 0.56
            and rec["op_ph"] >= 0.345
            and rec["po_upz"] >= 0.65
            and rec["kol"] <= 5
        )
        if qualifies and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": "phase5d_v3_splay", "rec": rec})

        if it % 15 == 0 or it in (1, 5) or it == args.updates:
            print("[P5D-v3 it=%03d/%d] %s" % (it, args.updates, json.dumps(rec)), flush=True)
        if it in (80, 140, args.updates):
            save_unified_policy(args.out_dir / ("model_%d.pt" % it), pol, prior_path, meta={"stage": "phase5d_v3_splay", "rec": rec})

    if not best_ckpt.exists():
        save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": "phase5d_v3_splay_final", "rec": history[-1]})
    write_json(args.out_dir / "train_history.json", {"seed": args.seed, "best_score": best_score, "history": history})
    print("[Phase 5D-v3] DONE in %.1fs -> %s" % (time.monotonic() - t0, best_ckpt), flush=True)


if __name__ == "__main__":
    main()
