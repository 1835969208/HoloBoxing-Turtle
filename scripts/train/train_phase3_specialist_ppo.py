"""Phase 3: Independent Specialist PPO Training for All 3 Unified-V9 Heads (Frozen 32D Decoder).

Supports:
  --head 1 : Low-Guard + Ground-Finish specialist (zero leg-sweeps, 0.36m iron defense, 0.301m collapsed-opp finish)
  --head 2 : Dual Anti-Pin Escape + Emergency Anti-Roll specialist (704 train pins + synthetic side-roll pressure)
  --head 3 : 30s Prone->DeepSquat Stand-Up + v10n Iron-Straight & Anti-Crawler Dorsal Hammer specialist

Each head runs clean GAE-PPO on GPU (128 envs) with exact untouched 200 Hz OfficialContactScorer.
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
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "contacts"),
    str(BASE / "scripts/crawl_prior_v3"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing"),
]

import crawl_contacts
import fast_punch_contacts
from gate_geometry import compute_blindspot_free_gates
from holoboxing.data.common import write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.modules.actor_critic import mlp
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v5_alternating import extract_v5_features
from train_fast_punch_v9_deepsquat import load_v9_policy
from unified_policy import UnifiedV9Policy, load_unified_policy, make_boxing_env, save_unified_policy

V10N_PT = BASE / "outputs/fast-punch-v1/rl-v10n-iron-straight-v10a/model_160.pt"
CRAWLER_4A_PT = BASE / "outputs/sweep-v1/rl-stage4a-mixed/model_512.pt"
V2C_PT = BASE / "outputs/fast-punch-v1/rl-v2c-full-roster/model_512.pt"
T32_PT = BASE / "HoloMotion/results/anchored32-counter-v1/score-repair-v2/terminal-train/model_32.pt"
SWEEP_V3_PT = BASE / "HoloMotion/results/sweep-v1/stage3-mixed/model_192.pt"
TRAIN_PINS_PT = BASE / "data/4a-antipin/combined_4a_train_pins_r2.pt"


def _resolve_opp_ckpt(preferred: Path, fallback: Path) -> Path:
    return preferred if preferred.is_file() else fallback


class HeadPPOAgent(nn.Module):
    """Wraps a single specialist head of UnifiedV9Policy with Gaussian exploration + Critic."""

    def __init__(self, policy: UnifiedV9Policy, head_id: int, init_std: float = 0.22):
        super().__init__()
        self.policy = policy
        self.head_id = head_id
        for p in self.policy.parameters():
            p.requires_grad_(False)

        if head_id == 1:
            self.act_dim = policy.H1_OUT  # 122
            for p in self.policy.h1_net.parameters():
                p.requires_grad_(True)
            self.critic = mlp(1095, 1, (512, 256, 128))
        elif head_id == 2:
            self.act_dim = policy.H2_OUT  # 123
            for p in self.policy.h2_net.parameters():
                p.requires_grad_(True)
            self.critic = mlp(1095, 1, (512, 256, 128))
        elif head_id == 3:
            self.act_dim = policy.H3_OUT + policy.PUNCH_ACT_DIM  # 123 + 27 = 150
            for p in self.policy.h3_net.parameters():
                p.requires_grad_(True)
            for p in self.policy.h3_punch_net.parameters():
                p.requires_grad_(True)
            self.critic = mlp(1095 + policy.FEAT_V5_DIM, 1, (512, 256, 128))
        else:
            raise ValueError(head_id)

        self.log_std = nn.Parameter(torch.full((self.act_dim,), math.log(init_std), dtype=torch.float32))
        if head_id == 3:
            # Tighter initial std on v10n punch dims (123..150) so we preserve v10n straight-punch mastery!
            with torch.no_grad():
                self.log_std[123:].fill_(math.log(min(init_std, 0.14)))

    def get_mean_and_val(self, obs: torch.Tensor):
        z = self.policy.normalize_obs(obs)
        if self.head_id == 1:
            return self.policy.h1_net(z), self.critic(z).squeeze(-1), None
        elif self.head_id == 2:
            return self.policy.h2_net(z), self.critic(z).squeeze(-1), None
        else:
            info = extract_v5_features(obs)
            m3 = self.policy.h3_net(z)
            mp = self.policy.h3_punch_net(info["feat"])
            val = self.critic(torch.cat([z, info["feat"]], dim=-1)).squeeze(-1)
            return torch.cat([m3, mp], dim=-1), val, info

    def compose_c225(self, obs: torch.Tensor, raw_act: torch.Tensor, info=None) -> torch.Tensor:
        if self.head_id == 1:
            y, _ = self.policy.compose_head1_from_raw(raw_act)
            return y
        elif self.head_id == 2:
            y, _ = self.policy.compose_head2_from_raw(raw_act)
            return y
        else:
            gates = compute_blindspot_free_gates(obs)
            y, _, _ = self.policy.compose_head3_from_raw(obs, raw_act[:, :123], raw_act[:, 123:], gates, info)
            return y

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        mean, val, info = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.04, 0.55)
        raw = mean if deterministic else (mean + std * torch.randn_like(mean))
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        c225 = self.compose_c225(obs, raw, info)
        return c225, raw, logp, val

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        mean, val, _ = self.get_mean_and_val(obs)
        std = self.log_std.exp().clamp(0.04, 0.55)
        logp = -0.5 * (((raw - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val


def compute_roll_abs(obs: torch.Tensor) -> torch.Tensor:
    """|roll_z| = |ry_z| proxy for lateral torso tilt (0 = flat upright/prone, >0.60 = dangerous side-roll!)."""
    rx = obs[:, 978:981]
    rz = obs[:, 981:984]
    ry_z = rz[:, 0] * rx[:, 1] - rz[:, 1] * rx[:, 0]
    return ry_z.abs()


def inject_pin_states(env, ids: torch.Tensor, pool_qpos: torch.Tensor, pool_qvel: torch.Tensor, device: str):
    if len(ids) == 0:
        return
    idx = torch.randint(0, len(pool_qpos), (len(ids),), device=device)
    qp = pool_qpos[idx].clone()
    qv = pool_qvel[idx].clone()
    # Mild yaw-agnostic xy jitter (+-0.08m) for robustness
    qp[:, :2] += (torch.rand((len(ids), 2), device=device) - 0.5) * 0.10
    qp_all = wp.to_torch(env.physics.data.qpos)
    qv_all = wp.to_torch(env.physics.data.qvel)
    qp_all[ids] = qp
    qv_all[ids] = qv
    env.physics.targets[ids] = qp[:, env.physics.qi]
    env.physics.forward()
    env._state()


def inject_side_roll_pressure(env, ids: torch.Tensor, device: str):
    """Synthesize ONLINE_REPLAY_CLIP-style side-roll emergency states: robot_A low & rolled 35-58 deg, opp close!"""
    if len(ids) == 0:
        return
    qp = wp.to_torch(env.physics.data.qpos)
    qv = wp.to_torch(env.physics.data.qvel)
    # Find robot_B base qpos start
    qi1 = qp.shape[1] // 2
    n = len(ids)
    # Place robot_A low at z ~ 0.34..0.38m, pitched forward + rolled +-35..55 deg
    qp[ids, 2] = 0.34 + 0.04 * torch.rand(n, device=device)
    # Build quat for pitch~55deg + roll~+-45deg (w, x, y, z)
    pitch = torch.full((n,), 0.95, device=device) + 0.25 * (torch.rand(n, device=device) - 0.5)
    roll = (0.65 + 0.35 * torch.rand(n, device=device)) * torch.where(torch.rand(n, device=device) > 0.5, 1.0, -1.0)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    qp[ids, 3] = cp * cr
    qp[ids, 4] = cp * sr
    qp[ids, 5] = sp * cr
    qp[ids, 6] = -sp * sr
    # Place robot_B close (0.45..0.80m away)
    ang = torch.rand(n, device=device) * 2.0 * math.pi
    dist = 0.45 + 0.35 * torch.rand(n, device=device)
    qp[ids, qi1 + 0] = qp[ids, 0] + dist * torch.cos(ang)
    qp[ids, qi1 + 1] = qp[ids, 1] + dist * torch.sin(ang)
    qv[ids] = 0.0
    env.physics.targets[ids] = qp[ids][:, env.physics.qi]
    env.physics.forward()
    env._state()


def inject_collapsed_opp_states(env, ids: torch.Tensor, device: str):
    """Synthesize ONLINE_REPLAY_CLIP-style collapsed opponent (0.31-0.34m) right next to robot_A for ground-finish training!"""
    if len(ids) == 0:
        return
    qp = wp.to_torch(env.physics.data.qpos)
    qv = wp.to_torch(env.physics.data.qvel)
    qi1 = qp.shape[1] // 2
    n = len(ids)
    # Place robot_B collapsed prone at z ~ 0.31..0.34m at distance 0.45..0.95m in front of A
    dist = 0.45 + 0.50 * torch.rand(n, device=device)
    qp[ids, qi1 + 0] = qp[ids, 0] + dist
    qp[ids, qi1 + 1] = qp[ids, 1] + (torch.rand(n, device=device) - 0.5) * 0.30
    qp[ids, qi1 + 2] = 0.315 + 0.025 * torch.rand(n, device=device)
    # Prone quat (pitch ~80 deg)
    qp[ids, qi1 + 3] = 0.76
    qp[ids, qi1 + 4] = 0.0
    qp[ids, qi1 + 5] = 0.65
    qp[ids, qi1 + 6] = 0.0
    qv[ids] = 0.0
    env.physics.targets[ids] = qp[ids][:, env.physics.qi]
    env.physics.forward()
    env._state()


def ppo_update(agent, opt, obs_buf, act_buf, logp_buf, adv_buf, ret_buf, epochs=4, mini_batches=4, clip_eps=0.18, ent_coef=0.002):
    H, N = act_buf.shape[0], act_buf.shape[1]
    B = H * N
    obs_f = obs_buf.reshape(B, -1)
    act_f = act_buf.reshape(B, -1)
    logp_old = logp_buf.reshape(B)
    adv_f = adv_buf.reshape(B)
    adv_f = (adv_f - adv_f.mean()) / adv_f.std().clamp_min(1e-6)
    ret_f = ret_buf.reshape(B)

    mb = max(1, B // mini_batches)
    kl_sum, cnt = 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(B, device=obs_f.device)
        for start in range(0, B, mb):
            idx = perm[start : start + mb]
            new_lp, ent, val = agent.evaluate_actions(obs_f[idx], act_f[idx])
            ratio = (new_lp - logp_old[idx]).clamp(-4.0, 4.0).exp()
            s1 = ratio * adv_f[idx]
            s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_f[idx]
            p_loss = -torch.minimum(s1, s2).mean()
            v_loss = 0.5 * ((val - ret_f[idx]) ** 2).mean()
            loss = p_loss + 0.5 * v_loss - ent_coef * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in agent.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            with torch.no_grad():
                kl_sum += float((logp_old[idx] - new_lp).mean().abs().item())
                cnt += 1
    return kl_sum / max(cnt, 1)


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--init-ckpt", type=Path, default=BASE / "outputs/unified-v9/phase2_sl/unified_sl_merged.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=260)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--init-std", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--save-every", type=int, default=65)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pol, ck = load_unified_policy(args.init_ckpt, device=device)
    prior_path = Path(ck["prior_path"])
    agent = HeadPPOAgent(pol, args.head, init_std=args.init_std).to(device)



    # Opponents
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()
    opp_sw3 = load_policy(_resolve_opp_ckpt(SWEEP_V3_PT, CRAWLER_4A_PT)).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)

    N = args.num_envs
    H = args.horizon
    ep_steps = 450 if args.head == 2 else (600 if args.head == 1 else 650)
    env, neutral = make_boxing_env(N, ep_steps, args.out_dir / ".rt", seed=args.seed, device=device)
    floor_h = float(env.physics.floor_height)
    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")
    i_lw = BODY_NAMES.index("left_wrist_yaw_link")
    i_rw = BODY_NAMES.index("right_wrist_yaw_link")
    i_la = BODY_NAMES.index("left_ankle_roll_link")
    i_ra = BODY_NAMES.index("right_ankle_roll_link")

    # Contact observer: CrawlContactObserver for head 1 & 2, FastPunchContactObserver for head 3
    if args.head in (1, 2):
        observer = crawl_contacts.CrawlContactObserver(env.physics)
    else:
        observer = fast_punch_contacts.FastPunchContactObserver(env.physics)

    orig_sub, orig_res = env.physics.substep, env.physics.reset

    def obs_sub():
        orig_sub()
        observer.observe()

    def obs_res(ids):
        orig_res(ids)
        observer.reset(ids)

    env.physics.substep = obs_sub
    env.physics.reset = obs_res

    # Head-specific reset curricula
    pin_qpos = pin_qvel = None
    if args.head == 2:
        pins = torch.load(TRAIN_PINS_PT, map_location=device, weights_only=False)
        pin_qpos = pins["qpos"].to(device).float()
        pin_qvel = pins["qvel"].to(device).float()
        print(f"[Head 2 PPO] Loaded {len(pin_qpos)} train pin states from {TRAIN_PINS_PT}", flush=True)

    orig_env_reset = env._reset
    ep_step = torch.zeros(N, device=device)
    head3_drop_steps = torch.zeros(N, dtype=torch.long, device=device)
    # Env cohort assignments
    # Head 1: 0..23 Standing, 24..47 V2, 48..71 T32, 72..95 v10n, 96..127 Collapsed-Opp Finish!
    # Head 2: 0..95 PinPool (opp=V2/T32/v10n/4A), 96..127 SideRoll Emergency (opp=V2/v10n)
    # Head 3: 0..23 Standing, 24..47 V2, 48..71 T32, 72..87 Sweep_v3, 88..111 4A_Crawler, 112..127 v10n
    #         Envs with idx % 2 == 0 start from prone low-plank (70-step pre-drop with Head 1)!

    def custom_reset(ids):
        orig_env_reset(ids)
        if len(ids) == 0:
            return
        ep_step[ids] = 0.0
        if args.head == 1:
            c_ids = ids[ids >= (N * 3) // 4]
            inject_collapsed_opp_states(env, c_ids, device)
        elif args.head == 2:
            p_ids = ids[ids < (N * 3) // 4]
            s_ids = ids[ids >= (N * 3) // 4]
            inject_pin_states(env, p_ids, pin_qpos, pin_qvel, device)
            inject_side_roll_pressure(env, s_ids, device)
        elif args.head == 3:
            # Close spawn on 35% of upright envs; prone drop on even envs
            even = ids[(ids % 2) == 0]
            odd = ids[(ids % 2) == 1]
            head3_drop_steps[even] = 65
            head3_drop_steps[odd] = 0
            # Bring 40% of odd envs closer (0.65-1.15m)
            if len(odd) > 0:
                mask = torch.rand(len(odd), device=device) < 0.40
                cids = odd[mask]
                if len(cids) > 0:
                    qp = wp.to_torch(env.physics.data.qpos)
                    qi1 = qp.shape[1] // 2
                    p0, p1 = qp[cids, :2], qp[cids, qi1 : qi1 + 2]
                    mid = 0.5 * (p0 + p1)
                    u = (p1 - p0) / (p1 - p0).norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    td = 0.60 + 0.50 * torch.rand((len(cids), 1), device=device)
                    qp[cids, :2] = mid - 0.5 * td * u
                    qp[cids, qi1 : qi1 + 2] = mid + 0.5 * td * u
                    env.physics.forward()
                    env._state()

    env._reset = custom_reset

    trainable_params = [p for p in agent.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable_params, lr=args.lr)

    obs_dict = env.reset()
    prev_dxy = torch.full((N,), 2.0, device=device)
    prev_ph = torch.full((N,), 0.72, device=device)
    last_hit_hand = torch.full((N,), -1, dtype=torch.long, device=device)
    time_since_hit = torch.full((N,), 10.0, device=device)

    t0 = time.monotonic()
    best_score = -1e9
    best_ckpt = args.out_dir / "best.pt"
    history = []

    obs_buf = torch.zeros((H, N, 1097), device=device)
    act_buf = torch.zeros((H, N, agent.act_dim), device=device)
    logp_buf = torch.zeros((H, N), device=device)
    val_buf = torch.zeros((H, N), device=device)
    rew_buf = torch.zeros((H, N), device=device)
    done_buf = torch.zeros((H, N), device=device)

    for it in range(1, args.updates + 1):
        # Cosine LR decay
        frac = (it - 1) / max(args.updates - 1, 1)
        cur_lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        it_rew = 0.0
        it_hits_a = it_hits_b = it_ko_win = it_ko_loss = it_esc = 0
        it_ph_sum = it_min_h_sum = 0.0
        it_cr_hits = 0

        with torch.no_grad():
            for st in range(H):
                observer.begin_control_step()
                for b in env.continuous_time_buffers.values():
                    b.zero_()

                oa = obs_dict["robot_A"]["task_policy"].clone()
                ob = obs_dict["robot_B"]["task_policy"]
                # Set realistic match clock for each specialist
                if args.head == 1:
                    oa[:, 1095] = (58.0 - ep_step * DT).clamp(31.0, 60.0)
                elif args.head == 2:
                    oa[:, 1095] = (45.0 - ep_step * DT).clamp(5.0, 60.0)
                else:
                    oa[:, 1095] = (29.5 - ep_step * DT).clamp(0.5, 30.0)

                c225_a, raw_a, logp_a, val_a = agent.act_and_value(oa)
                # For Head 3 prone-drop warmup steps, execute frozen Head 1 to get genuine 0.36m low-plank start!
                in_warmup = (head3_drop_steps > 0) if args.head == 3 else torch.zeros(N, dtype=torch.bool, device=device)
                if in_warmup.any():
                    c225_a[in_warmup] = pol.forward_head(oa[in_warmup], 1)
                    head3_drop_steps[in_warmup] -= 1

                # Opponent actions
                act_b = neutral.expand(N, -1).clone()
                q1, q2, q3 = N // 4, N // 2, (3 * N) // 4
                if args.head == 1:
                    act_b[q1 // 2 : q1] = opp_v2(ob[q1 // 2 : q1])
                    act_b[q1:q2] = opp_t32(ob[q1:q2])
                    act_b[q2:q3] = opp_v10n(ob[q2:q3])
                    # q3..N: collapsed opponent stays passive/weak crawl
                    act_b[q3:] = opp_cr(ob[q3:]) * 0.25 + neutral.expand(N - q3, -1) * 0.75
                elif args.head == 2:
                    s1, s2, s3 = N // 4, N // 2, (3 * N) // 4
                    act_b[:s1] = opp_v2(ob[:s1])
                    act_b[s1:s2] = opp_t32(ob[s1:s2])
                    act_b[s2:s3] = opp_v10n(ob[s2:s3])
                    act_b[s3:] = opp_v10n(ob[s3:])
                else:
                    s1, s2, s3, s4, s5 = N // 6, (2 * N) // 6, (3 * N) // 6, (4 * N) // 6, (5 * N) // 6
                    # 0..s1 Standing
                    act_b[s1:s2] = opp_v2(ob[s1:s2])
                    act_b[s2:s3] = opp_t32(ob[s2:s3])
                    act_b[s3:s4] = opp_sw3(ob[s3:s4])
                    act_b[s4:s5] = opp_cr(ob[s4:s5])
                    act_b[s5:] = opp_v10n(ob[s5:])

                next_obs, _, done_env, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                ep_step.add_(1.0)
                max_f, imp = observer.finish_control_step()
                invalid = infos["invalid_envs"]
                valid = ~invalid

                counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                hand_h = torch.as_tensor(observer.official.hand_hits.copy(), device=device)
                counts[invalid] = 0.0
                hand_h[invalid] = 0.0
                hits_a = counts[:, 0]
                hits_b = counts[:, 1]
                ko_a = (infos["robot_A"]["terminated"] & valid).float()
                ko_b = (infos["robot_B"]["terminated"] & valid).float()
                timeout = (infos["robot_A"]["time_outs"] & valid).float()

                # Exact kinematics
                bp_a = env.scene["robot_A"].data.body_pos_w
                bp_b = env.scene["robot_B"].data.body_pos_w
                pa = bp_a[:, i_pelv]
                ta = bp_a[:, i_torso]
                pb = bp_b[:, i_pelv]
                tb = bp_b[:, i_torso]
                ph_a = pa[:, 2] - floor_h
                th_a = ta[:, 2] - floor_h
                min_h_a = torch.minimum(ph_a, th_a)
                ph_b = pb[:, 2] - floor_h
                dxy = (pb[:, :2] - pa[:, :2]).norm(dim=-1)
                roll_abs = compute_roll_abs(next_obs["robot_A"]["task_policy"])
                gates = compute_blindspot_free_gates(oa)

                rew = torch.zeros(N, device=device)
                if args.head == 1:
                    # Head 1: Zero-sweep steady low-plank defense (0.35-0.41m) + ground-finish on collapsed opp!
                    is_fin = (ph_b < 0.365).float()
                    # Safe height band [0.345, 0.415]
                    in_band = ((ph_a >= 0.345) & (ph_a <= 0.420)).float()
                    rew += 1.2 * in_band - 2.0 * (ph_a - 0.375).abs()
                    # Hard safety wall below 0.335m (pelvis OR torso!)
                    rew -= 14.0 * (0.338 - min_h_a).clamp_min(0.0)
                    # Anti-side-roll stability
                    rew -= 3.5 * (roll_abs - 0.42).clamp_min(0.0)
                    # Anti-sweep: keep ankles near ground (< 0.16m) when low
                    ank_z = torch.maximum(bp_a[:, i_la, 2], bp_a[:, i_ra, 2]) - floor_h
                    rew -= 2.5 * (ank_z - 0.18).clamp_min(0.0)
                    # Ground-finish on collapsed opp (ONLINE_REPLAY_CLIP fix!): drive in and press/strike!
                    rew += is_fin * (2.5 * (prev_dxy - dxy).clamp(-0.1, 0.1) * 10.0 + 1.2 * (dxy < 0.55).float())
                    rew += 30.0 * hits_a - 35.0 * hits_b
                    rew += 220.0 * ko_b - 500.0 * ko_a
                elif args.head == 2:
                    # Head 2: Dual back-pin escape (Power-Crawl + Dual-Palm Push-Up Flip) + Emergency Anti-Roll!
                    ddxy = (dxy - prev_dxy).clamp(-0.15, 0.15)
                    # Separation / power-crawl tear-out velocity
                    rew += 18.0 * ddxy + 1.5 * (dxy > 0.68).float()
                    # Dual-palm push-up bucking force (slots 0 & 1 = L/R hand on floor)
                    dual_f = torch.minimum(max_f[:, 0], max_f[:, 1])
                    rew += 0.8 * (dual_f / 160.0).clamp(0.0, 1.2)
                    # Anti-roll & anti-collapse safety guard (fixes ONLINE_REPLAY_CLIP!)
                    rew -= 18.0 * (0.340 - min_h_a).clamp_min(0.0)
                    rew -= 5.0 * (roll_abs - 0.55).clamp_min(0.0)
                    # Penalize trunk touching floor (slot 9)
                    rew -= 3.0 * (max_f[:, 9] > 10.0).float()
                    # Destabilize opponent on top
                    rew += 3.0 * (0.55 - ph_b).clamp(0.0, 0.30) * (dxy < 0.75).float()
                    # Big escape/KO rewards & timeout draw penalty
                    escaped = ((dxy > 0.80) & (min_h_a > 0.345)).float()
                    it_esc += int(escaped.sum().item())
                    rew += 2.0 * escaped
                    rew += 28.0 * hits_a - 25.0 * hits_b
                    rew += 320.0 * ko_b - 500.0 * ko_a - 140.0 * timeout * (1.0 - escaped)
                else:
                    # Head 3: 30s Prone->DeepSquat Stand-Up + v10n Iron-Straight & Anti-Crawler Dorsal Hammer!
                    is_rising = (ph_a < 0.425).float()
                    is_squat = ((ph_a >= 0.40) & (ph_a <= 0.53)).float()
                    is_opp_low = (ph_b < 0.45).float()
                    # Smooth prone->deepsquat rise reward
                    dph = (ph_a - prev_ph).clamp(-0.08, 0.08)
                    rew += is_rising * (28.0 * dph + 2.0 * (gates["ego_up_z"].squeeze(-1) - 0.45))
                    # Close-range step-back disengagement when rising with opp < 0.55m
                    rew += is_rising * (dxy < 0.58).float() * (12.0 * (dxy - prev_dxy).clamp(-0.1, 0.1))
                    # Deep squat posture lock (ph in [0.41, 0.51]m, safe > 0.35m)
                    rew += (1.0 - is_rising) * (1.8 * is_squat - 3.5 * (ph_a - 0.46).abs())
                    rew -= 16.0 * (0.345 - min_h_a).clamp_min(0.0)
                    rew -= 3.0 * (max_f[:, 6] > 10.0).float()  # sprawl floor contact penalty
                    # Approach into punching pocket [0.55, 0.90]m
                    rew += (1.0 - is_rising) * (1.5 * ((dxy >= 0.50) & (dxy <= 0.92)).float() - 1.2 * (dxy - 0.72).clamp_min(0.0))
                    # Compact tight straight punches + alternating L/R + heavy PT & anti-crawler dorsal hammer!
                    pt_imp = imp[:, 0] + imp[:, 1] + imp[:, 2] + imp[:, 3]
                    pt_hit = (hits_a > 0) & (pt_imp > 1.5)
                    l_hit = hand_h[:, 0, 0] > 0.5
                    r_hit = hand_h[:, 0, 1] > 0.5
                    alt = ((l_hit & (last_hit_hand == 1)) | (r_hit & (last_hit_hand == 0))) & (time_since_hit <= 0.65)
                    rew += 24.0 * hits_a + 36.0 * hits_a * is_squat + 42.0 * pt_hit.float() + 75.0 * alt.float()
                    rew += 32.0 * (pt_imp - 5.0).clamp_min(0.0) * (hits_a > 0).float()
                    # Anti-crawler dorsal hammer jackpot!
                    cr_hit = (hits_a > 0) & (is_opp_low > 0.5)
                    it_cr_hits += int(cr_hit.sum().item())
                    rew += 75.0 * cr_hit.float() + 45.0 * (pt_imp - 4.5).clamp_min(0.0) * cr_hit.float()
                    rew -= 22.0 * hits_b
                    rew += 160.0 * ko_b - 520.0 * ko_a

                    # Update alternating tracker
                    time_since_hit = time_since_hit + DT
                    any_h = hits_a > 0.5
                    time_since_hit = torch.where(any_h, torch.zeros_like(time_since_hit), time_since_hit)
                    last_hit_hand = torch.where(l_hit, torch.zeros_like(last_hit_hand), last_hit_hand)
                    last_hit_hand = torch.where(r_hit, torch.ones_like(last_hit_hand), last_hit_hand)

                # Mask warmup steps for Head 3 so critic/actor don't get distorted by Head 1 warmup
                rew = torch.where(in_warmup | invalid, torch.zeros_like(rew), rew)
                done_f = (done_env | invalid).float()
                reset_ids = (done_env | invalid)
                prev_dxy = torch.where(reset_ids, torch.full_like(dxy, 2.0), dxy)
                prev_ph = torch.where(reset_ids, torch.full_like(ph_a, 0.72), ph_a)
                last_hit_hand = torch.where(reset_ids, torch.full_like(last_hit_hand, -1), last_hit_hand)
                time_since_hit = torch.where(reset_ids, torch.full_like(time_since_hit, 10.0), time_since_hit)

                obs_buf[st] = oa
                act_buf[st] = raw_a
                logp_buf[st] = logp_a
                val_buf[st] = val_a
                rew_buf[st] = rew
                done_buf[st] = done_f

                it_rew += float(rew.mean().item())
                it_hits_a += int(hits_a.sum().item())
                it_hits_b += int(hits_b.sum().item())
                it_ko_win += int(ko_b.sum().item())
                it_ko_loss += int(ko_a.sum().item())
                it_ph_sum += float(ph_a.mean().item())
                it_min_h_sum += float(min_h_a.mean().item())
                obs_dict = next_obs

            # Bootstrap value & GAE
            oa_last = obs_dict["robot_A"]["task_policy"].clone()
            oa_last[:, 1095] = 45.0 if args.head != 3 else 20.0
            _, next_val, _ = agent.get_mean_and_val(oa_last)
            adv_buf = torch.zeros_like(rew_buf)
            gae = torch.zeros(N, device=device)
            gamma, lam = 0.99, 0.95
            for st in reversed(range(H)):
                nxt = next_val if st == H - 1 else val_buf[st + 1]
                mask = 1.0 - done_buf[st]
                delta = rew_buf[st] + gamma * nxt * mask - val_buf[st]
                gae = delta + gamma * lam * mask * gae
                adv_buf[st] = gae
            ret_buf = adv_buf + val_buf

        kl = ppo_update(agent, opt, obs_buf, act_buf, logp_buf, adv_buf, ret_buf)
        mean_rew = it_rew / H
        mean_ph = it_ph_sum / H
        mean_minh = it_min_h_sum / H
        rec = {
            "it": it,
            "rew": round(mean_rew, 3),
            "hits_a": it_hits_a,
            "hits_b": it_hits_b,
            "cr_hits": it_cr_hits,
            "ko_win": it_ko_win,
            "ko_loss": it_ko_loss,
            "ph": round(mean_ph, 3),
            "min_h": round(mean_minh, 3),
            "kl": round(kl, 4),
            "std": round(float(agent.log_std.exp().mean().item()), 3),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        history.append(rec)

        # Save best based on head-appropriate composite metric
        if args.head == 1:
            score = mean_rew + 1.5 * it_ko_win - 4.0 * it_ko_loss - 0.3 * it_hits_b
        elif args.head == 2:
            score = mean_rew + 2.5 * it_ko_win - 4.0 * it_ko_loss + 0.002 * it_esc
        else:
            score = mean_rew + 0.4 * it_hits_a + 0.6 * it_cr_hits + 2.0 * it_ko_win - 5.0 * it_ko_loss
        if it >= 20 and score > best_score:
            best_score = score
            save_unified_policy(best_ckpt, pol, prior_path, meta={"stage": f"phase3_head{args.head}", "rec": rec})

        if it % 20 == 0 or it == 1 or it == args.updates:
            print(f"[H{args.head} it={it:03d}/{args.updates}] {json.dumps(rec)}", flush=True)
        if it % args.save_every == 0 or it == args.updates:
            save_unified_policy(args.out_dir / f"model_{it}.pt", pol, prior_path, meta={"stage": f"phase3_head{args.head}", "rec": rec})

    write_json(args.out_dir / "train_history.json", {"head": args.head, "seed": args.seed, "best_score": best_score, "history": history})
    print(f"[Head {args.head} PPO] DONE in {time.monotonic()-t0:.1f}s -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
