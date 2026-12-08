"""Phase 4: Full 60-Second End-to-End Blindspot-Free Gated Closed-Loop Polish.

Supports 3 precision training modes:
  --train-mode h3_only : Freezes H1 (steady 0.38m low-plank) & H2 (81.25% PINS64!), focuses 100% of 150D PPO
                         on making 30s prone->deepsquat stand-up 100% zero-fall + v10n iron-straight & dorsal hammer!
  --train-mode h1_h3   : Freezes H2 (locks 81.25% PINS64!), co-adapts H1 (low-plank + 0.301m ground-finish) & H3!
  --train-mode full    : Co-adapts all 3 heads with 0.25x LR on H1/H2 and 1.0x LR on H3!
"""
import argparse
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
    TRAIN_PINS_PT,
    V10N_PT,
    V2C_PT,
    _resolve_opp_ckpt,
    compute_roll_abs,
    inject_collapsed_opp_states,
    inject_pin_states,
)
from unified_policy import UnifiedV9Policy, fast_proj_225, load_unified_policy, make_boxing_env, save_unified_policy


class Phase4GatedAgent(nn.Module):
    """End-to-end gated PPO wrapper supporting h3_only (150D), h1_h3 (272D), or full (395D) modes."""

    def __init__(self, policy: UnifiedV9Policy, train_mode: str = "h3_only", init_std: float = 0.12):
        super().__init__()
        self.policy = policy
        self.train_mode = train_mode
        for p in self.policy.parameters():
            p.requires_grad_(False)

        if train_mode == "h3_only":
            for mod in (self.policy.h3_net, self.policy.h3_punch_net):
                for p in mod.parameters():
                    p.requires_grad_(True)
            self.act_dim = 123 + 27  # 150
        elif train_mode == "h1_h3":
            for mod in (self.policy.h1_net, self.policy.h3_net, self.policy.h3_punch_net):
                for p in mod.parameters():
                    p.requires_grad_(True)
            self.act_dim = 122 + 123 + 27  # 272
        elif train_mode == "full":
            for mod in (self.policy.h1_net, self.policy.h2_net, self.policy.h3_net, self.policy.h3_punch_net):
                for p in mod.parameters():
                    p.requires_grad_(True)
            self.act_dim = 122 + 123 + 123 + 27  # 395
        else:
            raise ValueError(train_mode)

        self.critic = mlp(1095 + policy.FEAT_V5_DIM + 2, 1, (512, 256, 128))
        self.log_std = nn.Parameter(torch.full((self.act_dim,), math.log(init_std), dtype=torch.float32))
        # Keep tighter std on v10n punch head (last 27 dims) so v10n straight-punch mastery is preserved!
        with torch.no_grad():
            self.log_std[-27:].fill_(math.log(min(init_std, 0.11)))

    def get_mean_and_val(self, obs: torch.Tensor):
        z = self.policy.normalize_obs(obs)
        info = extract_v5_features(obs)
        t_norm = (obs[:, 1095:1096] / 60.0).clamp(0.0, 1.0)
        s_norm = (obs[:, 1096:1097] / 10.0).clamp(-2.0, 2.0)
        val = self.critic(torch.cat([z, info["feat"], t_norm, s_norm], dim=-1)).squeeze(-1)

        m3 = self.policy.h3_net(z)
        mp = self.policy.h3_punch_net(info["feat"])
        if self.train_mode == "h3_only":
            return torch.cat([m3, mp], dim=-1), val, info, z
        elif self.train_mode == "h1_h3":
            m1 = self.policy.h1_net(z)
            return torch.cat([m1, m3, mp], dim=-1), val, info, z
        else:
            m1 = self.policy.h1_net(z)
            m2 = self.policy.h2_net(z)
            return torch.cat([m1, m2, m3, mp], dim=-1), val, info, z

    def compose_c225(self, obs: torch.Tensor, raw: torch.Tensor, info, z):
        p = self.policy
        gates = compute_blindspot_free_gates(obs)
        if self.train_mode == "h3_only":
            with torch.no_grad():
                y1, _ = p.compose_head1_from_raw(p.h1_net(z))
                y2, _ = p.compose_head2_from_raw(p.h2_net(z))
            r3, rp = raw[:, :123], raw[:, 123:]
        elif self.train_mode == "h1_h3":
            y1, _ = p.compose_head1_from_raw(raw[:, :122])
            with torch.no_grad():
                y2, _ = p.compose_head2_from_raw(p.h2_net(z))
            r3, rp = raw[:, 122:245], raw[:, 245:]
        else:
            y1, _ = p.compose_head1_from_raw(raw[:, :122])
            y2, _ = p.compose_head2_from_raw(raw[:, 122:245])
            r3, rp = raw[:, 245:368], raw[:, 368:]

        y3, _, g_sq = p.compose_head3_from_raw(obs, r3, rp, gates, info)
        g_pin, g_emg, g_fin, g_brk = gates["g_pin_true"], gates["g_emerg_low"], gates["g_finish"], gates["g_break_30s"]
        w_esc = (g_pin + g_emg - g_pin * g_emg).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        y = fast_proj_225(w_low * y1 + w_esc * y2 + w_box * y3, p.eps_ex, p.eps_ez)
        return y, w_low, w_esc, w_box, g_sq, gates

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        mean, val, info, z = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.03, 0.30)
        raw = mean if deterministic else (mean + std * torch.randn_like(mean))
        y, w_low, w_esc, w_box, g_sq, gates = self.compose_c225(obs, raw, info, z)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        return y, raw, logp, val, w_box, g_sq, gates

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        mean, val, _, _ = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.03, 0.30)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--train-mode", choices=["h3_only", "h1_h3", "full"], default="h3_only")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=220)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--init-std", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=4001)
    ap.add_argument("--save-every", type=int, default=55)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pol, ck = load_unified_policy(args.init_ckpt, device=device)
    prior_path = Path(ck["prior_path"])
    agent = Phase4GatedAgent(pol, train_mode=args.train_mode, init_std=args.init_std).to(device)

    N, H = args.num_envs, args.horizon
    env, neutral = make_boxing_env(N, 750, args.out_dir / ".rt", seed=args.seed, device=device)
    floor_h = float(env.physics.floor_height)
    i_pelv, i_torso = BODY_NAMES.index("pelvis"), BODY_NAMES.index("torso_link")

    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()
    opp_sw3 = load_policy(_resolve_opp_ckpt(SWEEP_V3_PT, CRAWLER_4A_PT)).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)
    pins = torch.load(TRAIN_PINS_PT, map_location=device, weights_only=False)
    pin_qpos, pin_qvel = pins["qpos"].to(device).float(), pins["qvel"].to(device).float()

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    env.physics.substep = lambda: (orig_sub(), observer.observe())
    env.physics.reset = lambda ids: (orig_res(ids), observer.reset(ids))

    ep_step = torch.zeros(N, device=device)
    clock_offset = torch.zeros(N, device=device)
    ep_score_a = torch.zeros(N, device=device)
    ep_score_b = torch.zeros(N, device=device)
    last_hit_hand = torch.full((N,), -1, dtype=torch.long, device=device)
    time_since_hit = torch.full((N,), 10.0, device=device)
    orig_env_reset = env._reset

    def custom_reset(ids):
        orig_env_reset(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        ep_score_a[ids] = 0.0
        ep_score_b[ids] = 0.0
        last_hit_hand[ids] = -1
        time_since_hit[ids] = 10.0
        # Curriculum:
        #   In h3_only: 70% start at t=26.2..27.0s (3.0-3.8s authentic H1 low-plank -> crosses t=30s LIVE!), 30% start at t=31s!
        #   In h1_h3/full: 25% t=0s (pre-30s defense+finish), 55% t=26.2..27.0s (live t=30s stand-up!), 20% t=31s!
        u = torch.rand(len(ids), device=device)
        if args.train_mode == "h3_only":
            offs = torch.where(u < 0.70, 26.2 + 0.8 * torch.rand_like(u), 31.0 + 8.0 * torch.rand_like(u))
        else:
            offs = torch.where(u < 0.25, torch.zeros_like(u), torch.where(u < 0.80, 26.2 + 0.8 * torch.rand_like(u), 31.0 + 8.0 * torch.rand_like(u)))
        clock_offset[ids] = offs

        if args.train_mode != "h3_only":
            fin_ids = ids[ids >= N - 8]
            inject_collapsed_opp_states(env, fin_ids, device)
            if args.train_mode == "full":
                pin_ids = ids[(ids >= N - 16) & (ids < N - 8)]
                inject_pin_states(env, pin_ids, pin_qpos, pin_qvel, device)

    env._reset = custom_reset

    # Parameter groups: gentle LR on H1/H2/punch, full LR on H3 rise + critic!
    param_groups = [
        {"params": agent.critic.parameters(), "lr": args.lr * 2.5},
        {"params": [agent.log_std], "lr": args.lr},
        {"params": pol.h3_net.parameters(), "lr": args.lr},
        {"params": pol.h3_punch_net.parameters(), "lr": args.lr * 0.45},
    ]
    if args.train_mode in ("h1_h3", "full"):
        param_groups.append({"params": pol.h1_net.parameters(), "lr": args.lr * 0.35})
    if args.train_mode == "full":
        param_groups.append({"params": pol.h2_net.parameters(), "lr": args.lr * 0.20})
    opt = torch.optim.Adam(param_groups)
    base_lrs = [pg["lr"] for pg in opt.param_groups]

    obs_dict = env.reset()
    obs_buf = torch.zeros((H, N, 1097), device=device)
    act_buf = torch.zeros((H, N, agent.act_dim), device=device)
    logp_buf = torch.zeros((H, N), device=device)
    val_buf = torch.zeros((H, N), device=device)
    rew_buf = torch.zeros((H, N), device=device)
    done_buf = torch.zeros((H, N), device=device)
    prev_dxy = torch.full((N,), 2.0, device=device)
    prev_ph = torch.full((N,), 0.72, device=device)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    for it in range(1, args.updates + 1):
        frac = (it - 1) / max(args.updates - 1, 1)
        scale_lr = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * scale_lr

        it_rew = 0.0
        it_ha = it_hb = it_cr_h = it_kow = it_kol = 0
        it_ph_pre = it_ph_post = 0.0
        n_pre = n_post = 0

        with torch.no_grad():
            for st in range(H):
                observer.begin_control_step()
                for b in env.continuous_time_buffers.values():
                    b.zero_()

                oa = obs_dict["robot_A"]["task_policy"].clone()
                ob = obs_dict["robot_B"]["task_policy"]
                t_rem = (60.0 - clock_offset - ep_step * DT).clamp(0.0, 60.0)
                oa[:, 1095] = t_rem
                oa[:, 1096] = (ep_score_a - ep_score_b).clamp(-15.0, 15.0)

                c225_a, raw_a, logp_a, val_a, w_box, g_sq, gates = agent.act_and_value(oa)

                # Diverse 7-archetype opponent pool across 128 envs
                act_b = neutral.expand(N, -1).clone()
                # 0..23 Standing/Neutral, 24..43 V2c, 44..63 T32, 64..79 Sweep_v3, 80..103 4A_Crawler, 104..119 v10n, 120..127 Collapsed/Pin
                act_b[24:44] = opp_v2(ob[24:44])
                act_b[44:64] = opp_t32(ob[44:64])
                act_b[64:80] = opp_sw3(ob[64:80])
                act_b[80:104] = opp_cr(ob[80:104])
                act_b[104:120] = opp_v10n(ob[104:120])
                act_b[120:] = opp_cr(ob[120:]) * 0.25 + neutral.expand(N - 120, -1) * 0.75

                next_obs, _, done_env, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                ep_step.add_(1.0)
                max_f, imp = observer.finish_control_step()
                invalid = infos["invalid_envs"]
                valid = ~invalid

                counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                hand_h = torch.as_tensor(observer.official.hand_hits.copy(), device=device)
                counts[invalid] = 0.0
                hand_h[invalid] = 0.0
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
                roll_abs = compute_roll_abs(next_obs["robot_A"]["task_policy"])

                pre30 = (t_rem > 30.0).float()
                post30 = 1.0 - pre30
                is_rising = post30 * (ph_a < 0.435).float()
                is_squat = post30 * ((ph_a >= 0.415) & (ph_a <= 0.54)).float()
                is_opp_low = (ph_b < 0.45).float()
                pt_imp = imp[:, 0] + imp[:, 1] + imp[:, 2] + imp[:, 3]
                pt_hit = (ha > 0) & (pt_imp > 1.5)
                l_hit, r_hit = hand_h[:, 0, 0] > 0.5, hand_h[:, 0, 1] > 0.5
                alt = ((l_hit & (last_hit_hand == 1)) | (r_hit & (last_hit_hand == 0))) & (time_since_hit <= 0.65)
                cr_hit = (ha > 0) & (is_opp_low > 0.5)

                rew = torch.zeros(N, device=device)
                # Iron safety wall everywhere (pelvis OR torso < 0.335m, excessive roll)
                rew -= 20.0 * (0.338 - min_h).clamp_min(0.0)
                rew -= 4.0 * (roll_abs - 0.55).clamp_min(0.0)
                # Pre-30s steady low-plank + ground-finish
                rew += pre30 * (0.8 * ((ph_a >= 0.345) & (ph_a <= 0.42)).float())
                rew += pre30 * (ph_b < 0.365).float() * (18.0 * (prev_dxy - dxy).clamp(-0.1, 0.1) + 1.5 * (dxy < 0.55).float())
                # Post-30s Phase A: Smooth zero-fall rise from 0.37m low-plank -> 0.46m deep squat!
                dph = (ph_a - prev_ph).clamp(-0.08, 0.08)
                rew += is_rising * (34.0 * dph + 2.4 * (gates["ego_up_z"].squeeze(-1) - 0.35))
                rew += is_rising * (dxy < 0.55).float() * (10.0 * (dxy - prev_dxy).clamp(-0.1, 0.1))
                # Post-30s Phase B: Deep-squat posture + aggressive pursuit into pocket + v10n straight-punch + dorsal crawler smash!
                rew += is_squat * (2.2 - 3.0 * (ph_a - 0.47).abs())
                rew += post30 * (1.0 - is_rising) * (1.8 * ((dxy >= 0.48) & (dxy <= 0.90)).float() - 1.2 * (dxy - 0.72).clamp_min(0.0))
                rew -= post30 * 3.0 * (max_f[:, 6] > 10.0).float()
                # Exact scoring + alternating + anti-crawler dorsal hammer + heavy -560 KO guard!
                rew += 32.0 * ha + 36.0 * ha * is_squat + 45.0 * pt_hit.float() + 75.0 * alt.float()
                rew += 75.0 * cr_hit.float() + 35.0 * (pt_imp - 4.8).clamp_min(0.0) * (ha > 0).float()
                rew -= 28.0 * hb
                rew += 220.0 * ko_b - 560.0 * ko_a

                # In h3_only mode, zero out reward during pre-30s H1 warmup so H3 gradients are 100% pure!
                if args.train_mode == "h3_only":
                    rew = torch.where(pre30 > 0.5, torch.zeros_like(rew), rew)
                rew = torch.where(invalid, torch.zeros_like(rew), rew)

                time_since_hit = time_since_hit + DT
                time_since_hit = torch.where(ha > 0.5, torch.zeros_like(time_since_hit), time_since_hit)
                last_hit_hand = torch.where(l_hit, torch.zeros_like(last_hit_hand), last_hit_hand)
                last_hit_hand = torch.where(r_hit, torch.ones_like(last_hit_hand), last_hit_hand)

                done_f = (done_env | invalid).float()
                rst = done_env | invalid
                prev_dxy = torch.where(rst, torch.full_like(dxy, 2.0), dxy)
                prev_ph = torch.where(rst, torch.full_like(ph_a, 0.72), ph_a)

                obs_buf[st], act_buf[st], logp_buf[st], val_buf[st], rew_buf[st], done_buf[st] = (
                    oa, raw_a, logp_a, val_a, rew, done_f
                )
                it_rew += float(rew.mean().item())
                it_ha += int(ha.sum().item())
                it_hb += int(hb.sum().item())
                it_cr_h += int(cr_hit.sum().item())
                it_kow += int(ko_b.sum().item())
                it_kol += int(ko_a.sum().item())
                if (pre30 > 0.5).any():
                    it_ph_pre += float(ph_a[pre30 > 0.5].mean().item())
                    n_pre += 1
                if (post30 > 0.5).any():
                    it_ph_post += float(ph_a[post30 > 0.5].mean().item())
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

        B = H * N
        obs_f, act_f = obs_buf.reshape(B, -1), act_buf.reshape(B, -1)
        lp_old = logp_buf.reshape(B)
        adv_f = (adv_buf.reshape(B) - adv_buf.mean()) / adv_buf.std().clamp_min(1e-6)
        ret_f = ret_buf.reshape(B)
        mb = B // 4
        kl_s, cnt = 0.0, 0
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                nlp, ent, val = agent.evaluate_actions(obs_f[idx], act_f[idx])
                ratio = (nlp - lp_old[idx]).clamp(-3.0, 3.0).exp()
                pl = -torch.minimum(ratio * adv_f[idx], ratio.clamp(0.84, 1.16) * adv_f[idx]).mean()
                vl = 0.5 * ((val - ret_f[idx]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.001 * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in agent.parameters() if p.requires_grad], 0.9)
                opt.step()
                with torch.no_grad():
                    kl_s += float((lp_old[idx] - nlp).mean().abs().item())
                    cnt += 1

        rec = {
            "it": it,
            "rew": round(it_rew / H, 3),
            "hits_a": it_ha,
            "hits_b": it_hb,
            "cr_hits": it_cr_h,
            "ko_win": it_kow,
            "ko_loss": it_kol,
            "ph_pre30": round(it_ph_pre / max(n_pre, 1), 3),
            "ph_post30": round(it_ph_post / max(n_post, 1), 3),
            "kl": round(kl_s / max(cnt, 1), 4),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        # Reward high post-30s deep squat + big hit margin + low KO loss!
        score = (it_rew / H) + 0.35 * (it_ha - it_hb) + 0.6 * it_cr_h + 2.5 * it_kow - 6.0 * it_kol
        if it >= 25 and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": f"phase4_{args.train_mode}", "rec": rec})
        if it % 20 == 0 or it == 1 or it == args.updates:
            print(f"[P4-{args.train_mode} it={it:03d}/{args.updates}] {json.dumps(rec)}", flush=True)
        if it % args.save_every == 0 or it == args.updates:
            save_unified_policy(args.out_dir / f"model_{it}.pt", pol, prior_path, meta={"stage": f"phase4_{args.train_mode}", "rec": rec})

    write_json(args.out_dir / "train_history.json", {"train_mode": args.train_mode, "seed": args.seed, "best_score": best_score, "history": history})
    print(f"[Phase 4 {args.train_mode}] DONE in {time.monotonic()-t0:.1f}s -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
