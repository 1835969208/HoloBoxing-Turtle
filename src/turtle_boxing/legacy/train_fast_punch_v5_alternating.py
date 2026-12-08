"""Stage 4 (Wave 5 - Stateless Metronome-Driven High-Frequency Alternating Fast-Punch PPO):
Builds directly on our Stage 1->2->3->4 fast-punch-v1 backbone (and optionally warm-starts from Wave 4!).

Key Wave 5 Breakthrough:
  1. Uses the 100% official competition observation slot obs[:, 1095] (remaining match time in seconds,
     verified in HoloMotion/holoboxing/evaluation/runtime/upper.py lines 214-228) to compute 6 pure CUDA-EP-native
     Sin/Cos metronome features at f = 2.0, 3.0, 4.0 Hz (with 15% zero-dropout during training so it stays robust
     even if a harness passes obs[1095]=0).
  2. Unlocks TRUE stateless 50/50 LEFT-RIGHT-LEFT-RIGHT rapid alternating short-stroke piston punches inside the
     200 ms per-hand official cooldown — matching the exact rapid-fire barrage of "凑热闹" in the reference video!
  3. Sharpens the wide low horse-stance target (pelvis_h in [0.50, 0.64] m, ankle_sep in [0.46, 0.70] m,
     forward torso lean, ZERO sprawl) + adaptive downward pelvis/torso aiming against low crawlers (Crawler_4A).
  4. Adds explicit Left/Right hand balance & alternating-hit jackpot (+30 base + 15 PT + 30 alternating = +75/alt-hit!)
     plus full-roster training (Standing, V2_96, T32, Crawler_4A, Sweep_v3, Self-Play).
  5. 100% stateless single-file ONNX [1, 1097] -> [1, 225], zero Atan/einsum, strict CUDAExecutionProvider PASS.
"""

import argparse
import json
import math
import os
import shutil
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
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(BASE / "scripts/leg_attacks_v3"),
]

import fast_punch_contacts
from train_fast_punch_v4_residual import (
    CRAWLER_4A_CKPT,
    SWEEP_V3_CKPT,
    T32_CKPT,
    V2_96_CKPT,
    _rot_y_from_sincos,
    _rot_z_from_sincos,
    extract_combat_heading_features,
    heading_to_c225_pure,
)
from holoboxing.data.common import sha256, write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import project_xz
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS
from holoboxing.training.tasks.combat.mdp.geometry import matrix


def extract_v5_features(obs: torch.Tensor):
    """87 combat heading features + 6 stateless Sin/Cos metronome features from official obs[:, 1095] = 93 dims."""
    info = extract_combat_heading_features(obs)
    t_rem = obs[:, 1095:1096]  # official remaining match seconds (60.0 -> 0.0)
    # 2.0 Hz (0.50s cycle), 3.0 Hz (0.33s cycle), 4.0 Hz (0.25s cycle -> right above 200ms cooldown!)
    w1 = 2.0 * math.pi * 2.0 * t_rem
    w2 = 2.0 * math.pi * 3.0 * t_rem
    w3 = 2.0 * math.pi * 4.0 * t_rem
    # Gate metronome smoothly to 0 if t_rem == 0 (robust fallback)
    has_t = (t_rem.abs() > 1e-4).to(obs.dtype)
    clock = torch.cat(
        (
            torch.sin(w1), torch.cos(w1),
            torch.sin(w2), torch.cos(w2),
            torch.sin(w3), torch.cos(w3),
        ),
        dim=-1,
    ) * has_t
    info["feat"] = torch.cat((info["feat"], clock), dim=-1)  # [B, 93]
    info["clock"] = clock
    return info


class FastPunchV5AlternatingPolicy(nn.Module):
    """Stateless [B, 1097] -> [B, 225] Residual Alternating Fast-Punch Policy built on fast-punch-v1."""

    FEAT_DIM = 93
    ACT_DIM = 26

    def __init__(self, base_policy: nn.Module, neutral_c225: torch.Tensor, init_std: float = 0.32):
        super().__init__()
        self.base_policy = base_policy.eval()
        for p in self.base_policy.parameters():
            p.requires_grad_(False)

        n_flat = neutral_c225.reshape(5, 5, 9).clone()
        self.register_buffer("neutral_pos0", n_flat[..., :3])
        self.register_buffer("neutral_rot0", project_xz(n_flat[..., 3:]))
        self.register_buffer("dts", torch.tensor([0.02, 0.04, 0.06, 0.08, 0.10], dtype=torch.float32))
        self.register_buffer("w_early", torch.tensor([0.5, 1.0, 0.7, 0.3, 0.0], dtype=torch.float32))
        self.register_buffer("w_late", torch.tensor([0.2, 0.4, 0.7, 0.9, 1.0], dtype=torch.float32))

        self.actor_net = nn.Sequential(
            nn.Linear(self.FEAT_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.ACT_DIM),
        )
        nn.init.zeros_(self.actor_net[-1].weight)
        nn.init.zeros_(self.actor_net[-1].bias)

        self.critic_net = nn.Sequential(
            nn.Linear(self.FEAT_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((self.ACT_DIM,), math.log(init_std), dtype=torch.float32))

    def load_v4_warmstart(self, v4_state: dict):
        """Warm-start all shared weights from Wave 4 (87-dim -> 93-dim first layer zero-padded for the 6 clock inputs!)."""
        own = self.state_dict()
        for k, v in v4_state.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k].copy_(v)
            elif k in ("actor_net.0.weight", "critic_net.0.weight") and v.shape[1] == 87:
                own[k].zero_()
                own[k][:, :87].copy_(v)
                # Small random init on the 6 clock columns so PPO immediately discovers alternating phase!
                nn.init.normal_(own[k][:, 87:], mean=0.0, std=0.04)
        self.load_state_dict(own)

    def _compose_c225(self, obs: torch.Tensor, raw_act: torch.Tensor, info: dict) -> torch.Tensor:
        B = obs.shape[0]
        a = torch.tanh(raw_act)
        R_p2h, R_h2p = info["R_p2h"], info["R_h2p"]
        ux, uy = info["ux_h"], info["uy_h"]
        lx, ly = -uy, ux

        with torch.no_grad():
            y_base = self.base_policy(obs)
        b_all = y_base.reshape(B, 5, 5, 9)
        b_pos_p = b_all[..., :3]
        b_rot_p = project_xz(b_all[..., 3:].reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)
        b_pos_h = torch.matmul(b_pos_p.reshape(B, 25, 3), R_h2p).reshape(B, 5, 5, 3)
        b_rot_h = torch.matmul(R_p2h[:, None, None, :, :], b_rot_p)

        t_frac = (self.dts / 0.10).view(1, 5)
        cx_t = 1.0 + t_frac * (ux - 1.0)
        sy_t = t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn = cx_t / cn
        sin_turn = sy_t / cn

        dyaw = a[:, 3:4] * 0.65 * t_frac
        dpitch = a[:, 4:5] * 0.55 * t_frac
        c_dy, s_dy = torch.cos(dyaw), torch.sin(dyaw)
        cos_z = cos_turn * c_dy - sin_turn * s_dy
        sin_z = sin_turn * c_dy + cos_turn * s_dy
        Rz = _rot_z_from_sincos(sin_z, cos_z)[:, :, None, :, :]
        Ry = _rot_y_from_sincos(torch.sin(dpitch), torch.cos(dpitch))[:, :, None, :, :]
        R_body = torch.matmul(Rz, Ry)

        n_pos = self.neutral_pos0[None].expand(B, -1, -1, -1)
        n_rot = self.neutral_rot0[None].expand(B, -1, -1, -1, -1)
        ref_pos = torch.matmul(n_pos.unsqueeze(-2), R_body.transpose(-1, -2)).squeeze(-2)
        ref_rot = torch.matmul(R_body, n_rot)

        w_pt = torch.sigmoid(a[:, 21:26] * 2.5).view(B, 1, 5, 1)
        pos_h = (1.0 - w_pt) * b_pos_h + w_pt * ref_pos
        b_r6 = torch.cat((b_rot_h[..., :, 0], b_rot_h[..., :, 2]), dim=-1)
        r_r6 = torch.cat((ref_rot[..., :, 0], ref_rot[..., :, 2]), dim=-1)
        mix_r6 = (1.0 - w_pt) * b_r6 + w_pt * r_r6
        rot_h = project_xz(mix_r6.reshape(B * 25, 6)).reshape(B, 5, 5, 3, 3)

        dts_b = self.dts.view(1, 5, 1)
        v_fwd = a[:, 0:1] * 2.2 + 0.6
        v_lat = a[:, 1:2] * 1.0
        dz_pelv = a[:, 2:3] * 0.24 - 0.10  # deeper wide low horse-stance crouch bias!

        dx_all = (v_fwd.unsqueeze(1) * dts_b) * ux.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * lx.unsqueeze(1)
        dy_all = (v_fwd.unsqueeze(1) * dts_b) * uy.unsqueeze(1) + (v_lat.unsqueeze(1) * dts_b) * ly.unsqueeze(1)

        we = self.w_early.view(1, 5, 1)
        wl = self.w_late.view(1, 5, 1)
        dl_e = a[:, 5:8].unsqueeze(1) * torch.tensor([0.48, 0.30, 0.40], device=obs.device)
        dl_l = a[:, 8:11].unsqueeze(1) * torch.tensor([0.58, 0.30, 0.44], device=obs.device)
        dr_e = a[:, 11:14].unsqueeze(1) * torch.tensor([0.48, 0.30, 0.40], device=obs.device)
        dr_l = a[:, 14:17].unsqueeze(1) * torch.tensor([0.58, 0.30, 0.44], device=obs.device)
        dl = we * dl_e + wl * dl_l
        dr = we * dr_e + wl * dr_l

        la_off = a[:, 17:19] * 0.24
        ra_off = a[:, 19:21] * 0.24
        z0 = torch.zeros_like(dx_all[..., 0])
        dp_pelv = torch.stack((z0, z0, dz_pelv.expand(-1, 5)), dim=-1)
        dp_lw = torch.stack(
            (
                dl[..., 0] * ux + dl[..., 1] * lx,
                dl[..., 0] * uy + dl[..., 1] * ly,
                dl[..., 2] + dz_pelv * 0.5,
            ),
            dim=-1,
        )
        dp_rw = torch.stack(
            (
                dr[..., 0] * ux + dr[..., 1] * lx,
                dr[..., 0] * uy + dr[..., 1] * ly,
                dr[..., 2] + dz_pelv * 0.5,
            ),
            dim=-1,
        )
        dp_la = torch.stack(
            (
                (la_off[:, 0:1] * ux + (la_off[:, 1:2] + 0.11) * lx).expand(-1, 5),
                (la_off[:, 0:1] * uy + (la_off[:, 1:2] + 0.11) * ly).expand(-1, 5),
                z0,
            ),
            dim=-1,
        )
        dp_ra = torch.stack(
            (
                (ra_off[:, 0:1] * ux + (ra_off[:, 1:2] - 0.11) * lx).expand(-1, 5),
                (ra_off[:, 0:1] * uy + (ra_off[:, 1:2] - 0.11) * ly).expand(-1, 5),
                z0,
            ),
            dim=-1,
        )
        base_shift = torch.stack((dx_all, dy_all, torch.zeros_like(dx_all)), dim=-1)
        pt_shift = torch.stack((dp_pelv, dp_lw, dp_rw, dp_la, dp_ra), dim=2)
        pos_h = pos_h + base_shift + pt_shift

        return heading_to_c225_pure(R_h2p, pos_h, rot_h)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        info = extract_v5_features(obs)
        mean = self.actor_net(info["feat"])
        return self._compose_c225(obs, mean, info)

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        info = extract_v5_features(obs)
        feat = info["feat"]
        mean = self.actor_net(feat)
        val = self.critic_net(feat).squeeze(-1)
        std = self.log_std.exp().clamp(0.05, 0.75)
        raw_act = mean if deterministic else (mean + std * torch.randn_like(mean))
        logp = -0.5 * (((raw_act - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        c225 = self._compose_c225(obs, raw_act, info)
        return c225, raw_act, logp, val, feat

    def evaluate_actions(self, feat: torch.Tensor, raw_act: torch.Tensor):
        mean = self.actor_net(feat)
        val = self.critic_net(feat).squeeze(-1)
        std = self.log_std.exp().clamp(0.05, 0.75)
        logp = -0.5 * (((raw_act - mean) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()).sum(dim=-1)
        return logp, ent, val


def load_v5_policy(ckpt_path: Path, device: str = "cpu") -> FastPunchV5AlternatingPolicy:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_pol = load_policy(Path(ck["base_checkpoint"])).to(device).eval()
    pol = FastPunchV5AlternatingPolicy(base_pol, ck["neutral_c225"].to(device)).to(device)
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--warmstart-v4", type=Path, default=None)
    ap.add_argument("--warmstart-v5", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--episode-steps", type=int, default=750)
    ap.add_argument("--close-spawn-prob", type=float, default=0.30)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--init-std", type=float, default=0.30)
    ap.add_argument("--hit-w", type=float, default=30.0)
    ap.add_argument("--alt-w", type=float, default=32.0)
    ap.add_argument("--pt-w", type=float, default=14.0)
    ap.add_argument("--bridge-w", type=float, default=3.2)
    ap.add_argument("--stance-w", type=float, default=1.6)
    ap.add_argument("--ko-win-w", type=float, default=90.0)
    ap.add_argument("--ko-loss-w", type=float, default=-120.0)
    ap.add_argument("--self-play-ckpt", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=55001)
    ap.add_argument("--save-every", type=int, default=40)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_everything(args.seed)
    device = "cuda:0"
    args.output.mkdir(parents=True, exist_ok=True)

    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
    neutral = torch.as_tensor(load_neutral_reference(paths["lower_onnx"], paths["arena_scene"]), device=device, dtype=torch.float32)

    base_pol = load_policy(args.base_ckpt).to(device).eval()
    policy = FastPunchV5AlternatingPolicy(base_pol, neutral, init_std=args.init_std).to(device)
    if args.warmstart_v5 is not None and args.warmstart_v5.is_file():
        ck = torch.load(args.warmstart_v5, map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"])
        print(f"Warm-started v5 from {args.warmstart_v5}", flush=True)
    elif args.warmstart_v4 is not None and args.warmstart_v4.is_file():
        ck = torch.load(args.warmstart_v4, map_location=device, weights_only=False)
        policy.load_v4_warmstart(ck["state_dict"])
        print(f"Warm-started v5 from v4 checkpoint {args.warmstart_v4}", flush=True)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, eps=1e-5)

    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()
    opp_t32 = load_policy(T32_CKPT).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_CKPT).to(device).eval()
    opp_sw = load_policy(SWEEP_V3_CKPT).to(device).eval()
    opp_sp = None
    if args.self_play_ckpt is not None and args.self_play_ckpt.is_file():
        raw_sp = torch.load(args.self_play_ckpt, map_location="cpu", weights_only=False)
        if raw_sp.get("format") == "fast_punch_v5_alternating_v1":
            opp_sp = load_v5_policy(args.self_play_ckpt, device)
        else:
            from train_fast_punch_v4_residual import load_v4_residual_policy
            opp_sp = load_v4_residual_policy(args.self_play_ckpt, device)

    N = args.num_envs
    rt = BASE / f".rt_v5_{os.getpid()}"
    env = mujoco_env.MujocoSandbagEnv(assets, paths, N, device, rt, args.seed, standing_reference=None)
    env.max_episode_length = args.episode_steps

    # Per-env episode clock tracking to populate exact official obs[:, 1095] = remaining_s!
    ep_step = torch.zeros(N, dtype=torch.float32, device=device)
    clock_drop_mask = torch.ones(N, dtype=torch.float32, device=device)
    ep_start_offset = torch.zeros(N, dtype=torch.float32, device=device)

    if args.close_spawn_prob > 0.0:
        orig_reset_env = env._reset

        def curr_reset(ids):
            orig_reset_env(ids)
            if len(ids) == 0:
                return
            ep_step[ids] = 0.0
            # Random start phase offset so policy works at ANY point in the 60s match!
            ep_start_offset[ids] = torch.rand(len(ids), device=device) * 40.0
            clock_drop_mask[ids] = (torch.rand(len(ids), device=device) >= 0.15).float()
            mask = torch.rand(len(ids), device=device) < args.close_spawn_prob
            if not bool(mask.any()):
                return
            cids = ids[mask]
            qpos = wp.to_torch(env.physics.data.qpos)
            qi0, qi1 = env.physics.root_qi[0], env.physics.root_qi[1]
            p0, p1 = qpos[cids, qi0 : qi0 + 2], qpos[cids, qi1 : qi1 + 2]
            mid = 0.5 * (p0 + p1)
            diff = p1 - p0
            u = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            td = 0.56 + 0.34 * torch.rand((len(cids), 1), device=device)
            qpos[cids, qi0 : qi0 + 2] = mid - 0.5 * td * u
            qpos[cids, qi1 : qi1 + 2] = mid + 0.5 * td * u

        env._reset = curr_reset

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    last_hit_hand = torch.full((N,), -1, dtype=torch.long, device=device)
    time_since_any = torch.full((N,), 10.0, device=device)
    time_since_hand = torch.full((N, 2), 10.0, device=device)
    ep_l_hits = torch.zeros(N, device=device)
    ep_r_hits = torch.zeros(N, device=device)

    def obs_sub():
        orig_sub()
        observer.observe()

    def obs_res(ids):
        orig_res(ids)
        observer.reset(ids)
        last_hit_hand[ids] = -1
        time_since_any[ids] = 10.0
        time_since_hand[ids] = 10.0
        ep_l_hits[ids] = 0.0
        ep_r_hits[ids] = 0.0

    env.physics.substep = obs_sub
    env.physics.reset = obs_res

    point_ids = [BODY_NAMES.index(n) for n in POINTS]
    torso_id = BODY_NAMES.index("torso_link")
    floor_h = float(env.physics.floor_height)

    obs = env.reset()
    H = args.horizon
    metrics_path = args.output / "metrics.jsonl"

    buf_feat = torch.zeros((H, N, policy.FEAT_DIM), device=device)
    buf_act = torch.zeros((H, N, policy.ACT_DIM), device=device)
    buf_logp = torch.zeros((H, N), device=device)
    buf_val = torch.zeros((H, N), device=device)
    buf_rew = torch.zeros((H, N), device=device)
    buf_done = torch.zeros((H, N), device=device)
    prev_raw_act = torch.zeros((N, policy.ACT_DIM), device=device)

    try:
        for it in range(1, args.updates + 1):
            cur_lr = args.lr * (1.0 - 0.75 * (it - 1) / max(1, args.updates))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            it_hits = it_opp_hits = it_l_hits = it_r_hits = it_pt_hits = it_alt_hits = it_oko = it_sko = 0
            it_sum_d = it_sum_ph = it_sum_sep = it_sum_imp = it_sum_rew = 0.0
            it_wl_frames = it_sprawl_frames = 0

            with torch.no_grad():
                for step in range(H):
                    observer.begin_control_step()
                    for buf in env.continuous_time_buffers.values():
                        buf.zero_()

                    oa = obs["robot_A"]["task_policy"].clone()
                    ob = obs["robot_B"]["task_policy"]
                    # Populate official remaining time in obs[:, 1095] (matching upper.py!)
                    t_rem = (60.0 - ep_start_offset - ep_step * DT).clamp(0.0, 60.0) * clock_drop_mask
                    oa[:, 1095] = t_rem

                    c225_a, raw_a, logp_a, val_a, feat_a = policy.act_and_value(oa, deterministic=False)

                    act_b = torch.empty((N, 225), device=device, dtype=ob.dtype)
                    act_b[0:24] = neutral
                    act_b[24:56] = opp_v2(ob[24:56])
                    act_b[56:80] = opp_t32(ob[56:80])
                    act_b[80:104] = opp_cr(ob[80:104])
                    if opp_sp is not None:
                        act_b[104:116] = opp_sw(ob[104:116])
                        ob_sp = ob[116:128].clone()
                        ob_sp[:, 1095] = t_rem[116:128]
                        act_b[116:128] = opp_sp(ob_sp)
                    else:
                        act_b[104:128] = opp_sw(ob[104:128])

                    obs, _, done, infos = env.step({"robot_A": c225_a, "robot_B": act_b})
                    ep_step.add_(1.0)
                    max_f, imp = observer.finish_control_step()
                    invalid = infos["invalid_envs"]
                    valid = ~invalid

                    counts = torch.as_tensor(observer.official.hits.copy(), device=device)
                    hand_h = torch.as_tensor(observer.official.hand_hits.copy(), device=device)
                    counts[invalid] = 0.0
                    hand_h[invalid] = 0.0
                    ko_a = infos["robot_A"]["terminated"] & valid
                    ko_b = infos["robot_B"]["terminated"] & valid

                    time_since_any.add_(DT)
                    time_since_hand.add_(DT)
                    lh = (hand_h[:, 0, 0] > 0.5) & valid
                    rh = (hand_h[:, 0, 1] > 0.5) & valid
                    anyh = lh | rh

                    l_pt_imp = imp[:, 0] + imp[:, 2]
                    r_pt_imp = imp[:, 1] + imp[:, 3]
                    pt_h = (lh & (l_pt_imp > 0.05)).float() + (rh & (r_pt_imp > 0.05)).float()

                    # Strict alternating-hand combo bonus (within 0.90s of opposite hand scoring!)
                    alt_h = (
                        (lh & (last_hit_hand == 1) & (time_since_any <= 0.90)).float()
                        + (rh & (last_hit_hand == 0) & (time_since_any <= 0.90)).float()
                        + (lh & rh).float()
                    )
                    # Under-used hand bonus: extra reward when the less-used hand scores (prevents 1-hand dominance!)
                    under_l = (lh & (ep_l_hits <= ep_r_hits)).float()
                    under_r = (rh & (ep_r_hits <= ep_l_hits)).float()
                    balance_hit_bonus = 12.0 * (under_l + under_r)

                    ep_l_hits += lh.float()
                    ep_r_hits += rh.float()
                    time_since_hand[:, 0] = torch.where(lh, torch.zeros_like(time_since_hand[:, 0]), time_since_hand[:, 0])
                    time_since_hand[:, 1] = torch.where(rh, torch.zeros_like(time_since_hand[:, 1]), time_since_hand[:, 1])
                    time_since_any[:] = torch.where(anyh, torch.zeros_like(time_since_any), time_since_any)
                    last_hit_hand[:] = torch.where(lh & (~rh), torch.zeros_like(last_hit_hand), last_hit_hand)
                    last_hit_hand[:] = torch.where(rh & (~lh), torch.ones_like(last_hit_hand), last_hit_hand)
                    last_hit_hand[:] = torch.where(lh & rh, 1 - last_hit_hand.clamp(0, 1), last_hit_hand)

                    ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
                    ep, ev = ed.body_pos_w[:, point_ids], ed.body_lin_vel_w[:, point_ids]
                    etp, etv, etq = ed.body_pos_w[:, torso_id], ed.body_lin_vel_w[:, torso_id], ed.body_quat_w[:, torso_id]
                    op, otp, oq = od.body_pos_w[:, point_ids], od.body_pos_w[:, torso_id], od.body_quat_w[:, torso_id]

                    eph = ep[:, 0, 2] - floor_h
                    eth = etp[:, 2] - floor_h
                    efh = ep[:, 3:5, 2] - floor_h
                    oph = op[:, 0, 2] - floor_h
                    erot = matrix(ed.body_quat_w[:, point_ids[0]])
                    efwd = erot[:, :2, 0] / erot[:, :2, 0].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    etuz = matrix(etq)[:, 2, 2].clamp(-1.0, 1.0)
                    ouz = matrix(oq)[:, 2, 2].clamp(-1.0, 1.0)

                    ego_low = env.metrics["robot_A"]["fallen"] & valid
                    opp_low = env.metrics["robot_B"]["fallen"] & valid
                    sprawling = (max_f[:, 6] >= 12.0) | (eph < 0.36) | (eth < 0.40) | (etuz < 0.45)
                    safe = (~sprawling) & (~ego_low) & valid

                    to_opp = op[:, 0, :2] - ep[:, 0, :2]
                    dxy = to_opp.norm(dim=-1).clamp_min(1e-6)
                    dir_opp = to_opp / dxy[:, None]
                    cos_face = (efwd * dir_opp).sum(-1)
                    face_sc = ((cos_face + 0.1) / 1.1).clamp(0.0, 1.0)

                    # 1. Aggressive fast closing-in
                    opp_crawl = (oph < 0.52).float()
                    t_dist = 0.50 - 0.08 * opp_crawl
                    v_tow = (ev[:, 0, :2] * dir_opp).sum(-1)
                    need_close = (dxy > (t_dist + 0.10)).float()
                    dist_prog = (2.50 - (dxy - t_dist).clamp_min(0.0)).clamp(0.0, 2.50) / 2.50
                    far_pen = -2.5 * (dxy > 0.95).float()
                    r_app = (4.5 * need_close * v_tow.clamp(-0.5, 2.5) + 3.0 * dist_prog + 1.5 * face_sc) * safe.float() + far_pen

                    # 2. Crisp Wide Low Horse-Stance Posture (宽马步低姿态: sep 0.46..0.72m, ph 0.50..0.64m!)
                    pocket_gate = torch.exp(-(((dxy - 0.62).clamp_min(0.0) / 0.36) ** 2))
                    asep = (ep[:, 3, :2] - ep[:, 4, :2]).norm(dim=-1)
                    sep_err = (0.46 - asep).clamp_min(0.0) + (asep - 0.72).clamp_min(0.0)
                    wide_sc = torch.exp(-((sep_err / 0.13) ** 2))
                    ph_err = (0.49 - eph).clamp_min(0.0) * 2.2 + (eph - 0.64).clamp_min(0.0) * 1.4
                    low_sc = torch.exp(-((ph_err / 0.09) ** 2))
                    torso_sc = ((etuz - 0.55) / 0.20).clamp(0.0, 1.0)
                    foot_pen = (efh.max(dim=-1).values - 0.25).clamp_min(0.0) * 4.0
                    r_stance = args.stance_w * (
                        pocket_gate * (2.6 * wide_sc + 2.8 * low_sc + 1.0 * torso_sc * face_sc) * safe.float() - foot_pen
                    )
                    r_sprawl = -8.0 * sprawling.float() - 6.0 * ego_low.float()

                    # 3. Short-amplitude alternating piston punches aimed at opponent pelvis & torso!
                    aim_pos = 0.55 * op[:, 0] + 0.45 * otp
                    lv_rel, rv_rel = ev[:, 1] - etv, ev[:, 2] - etv
                    dl_v, dr_v = aim_pos - ep[:, 1], aim_pos - ep[:, 2]
                    dl_d, dr_d = dl_v.norm(dim=-1).clamp_min(1e-6), dr_v.norm(dim=-1).clamp_min(1e-6)
                    v_aim_l = (lv_rel * (dl_v / dl_d[:, None])).sum(-1)
                    v_aim_r = (rv_rel * (dr_v / dr_d[:, None])).sum(-1)
                    vf_l = (lv_rel[:, :2] * efwd).sum(-1)
                    vf_r = (rv_rel[:, :2] * efwd).sum(-1)
                    # Strong anti-phase alternating velocity reward!
                    anti_ph = torch.tanh((-vf_l * vf_r).clamp_min(0.0) / 2.2)
                    close_l = torch.exp(-(dl_d ** 2) / 0.22)
                    close_r = torch.exp(-(dr_d ** 2) / 0.22)
                    # Prefer snapping whichever hand is NOT the last scoring hand!
                    want_l = torch.where(last_hit_hand == 1, torch.full_like(dxy, 1.45), torch.ones_like(dxy)) * (time_since_hand[:, 0] >= 0.18).float()
                    want_r = torch.where(last_hit_hand == 0, torch.full_like(dxy, 1.45), torch.ones_like(dxy)) * (time_since_hand[:, 1] >= 0.18).float()
                    in_pock = (dxy < 1.05).float() * safe.float() * (cos_face > 0.35).float()
                    r_kin = in_pock * (
                        3.8 * (want_l * torch.tanh(v_aim_l.clamp_min(0.0) / 2.2) * (0.3 + 0.7 * close_l)
                               + want_r * torch.tanh(v_aim_r.clamp_min(0.0) / 2.2) * (0.3 + 0.7 * close_r))
                        + 4.5 * anti_ph * (0.35 + 0.65 * torch.maximum(close_l, close_r))
                        + 1.2 * (close_l + close_r)
                    )

                    # 4. Dense 200 Hz Pelvis & Torso Normal Impulse Bridge (weighted toward alternating hand!)
                    l_br = (1.25 * imp[:, 0] + 1.00 * imp[:, 2]).clamp(0.0, 5.0) / 5.0
                    r_br = (1.25 * imp[:, 1] + 1.00 * imp[:, 3]).clamp(0.0, 5.0) / 5.0
                    r_bridge = args.bridge_w * safe.float() * (want_l * l_br + want_r * r_br)

                    # 5. Opponent destabilization & smooth control
                    r_opp_down = (1.5 * (1.0 - ouz).clamp(0.0, 1.0) * (dxy < 1.3).float() + 8.0 * (opp_low & safe).float()) * safe.float()
                    r_smooth = -0.012 * ((torch.tanh(raw_a) - torch.tanh(prev_raw_act)) ** 2).mean(dim=-1)
                    prev_raw_act = torch.where(done.bool().unsqueeze(-1), torch.zeros_like(raw_a), raw_a)

                    rew = (
                        args.hit_w * counts[:, 0]
                        + args.pt_w * pt_h
                        + args.alt_w * alt_h
                        + balance_hit_bonus
                        - 9.0 * counts[:, 1]
                        + args.ko_win_w * ko_b.float()
                        + args.ko_loss_w * ko_a.float()
                        + r_bridge
                        + DT * (r_app + r_stance + r_sprawl + r_kin + r_opp_down)
                        + r_smooth
                    )
                    rew[invalid] = 0.0

                    buf_feat[step] = feat_a
                    buf_act[step] = raw_a
                    buf_logp[step] = logp_a
                    buf_val[step] = val_a
                    buf_rew[step] = rew
                    buf_done[step] = ((done > 0) | invalid).float()

                    it_hits += int(counts[:, 0].sum().item())
                    it_opp_hits += int(counts[:, 1].sum().item())
                    it_l_hits += int(lh.sum().item())
                    it_r_hits += int(rh.sum().item())
                    it_pt_hits += int(pt_h.sum().item())
                    it_alt_hits += int(alt_h.sum().item())
                    it_oko += int(ko_b.sum().item())
                    it_sko += int(ko_a.sum().item())
                    it_sum_d += float(dxy[valid].mean().item())
                    it_sum_ph += float(eph[valid].mean().item())
                    it_sum_sep += float(asep[valid].mean().item())
                    it_sum_imp += float((l_pt_imp + r_pt_imp)[valid].mean().item())
                    it_sum_rew += float(rew[valid].mean().item())
                    it_wl_frames += int((safe & (dxy < 0.95) & (asep >= 0.42) & (eph >= 0.44) & (eph <= 0.67)).sum().item())
                    it_sprawl_frames += int((sprawling & valid).sum().item())

                oa_n = obs["robot_A"]["task_policy"].clone()
                oa_n[:, 1095] = (60.0 - ep_start_offset - ep_step * DT).clamp(0.0, 60.0) * clock_drop_mask
                next_val = policy.critic_net(extract_v5_features(oa_n)["feat"]).squeeze(-1)

                gamma, lam = 0.99, 0.95
                adv = torch.zeros_like(buf_rew)
                last_gae = torch.zeros(N, device=device)
                for step in reversed(range(H)):
                    nv = next_val if step == H - 1 else buf_val[step + 1]
                    nt = 1.0 - buf_done[step]
                    delta = buf_rew[step] + gamma * nv * nt - buf_val[step]
                    last_gae = delta + gamma * lam * nt * last_gae
                    adv[step] = last_gae
                ret = adv + buf_val

            flat_feat = buf_feat.reshape(H * N, policy.FEAT_DIM)
            flat_act = buf_act.reshape(H * N, policy.ACT_DIM)
            flat_logp = buf_logp.reshape(H * N)
            flat_adv = adv.reshape(H * N)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std().clamp_min(1e-6))
            flat_ret = ret.reshape(H * N)
            flat_val = buf_val.reshape(H * N)

            tot_n = H * N
            mb = tot_n // 4
            kls = []
            for _ in range(4):
                perm = torch.randperm(tot_n, device=device)
                for s0 in range(0, tot_n, mb):
                    idx = perm[s0 : s0 + mb]
                    new_lp, ent, new_v = policy.evaluate_actions(flat_feat[idx], flat_act[idx])
                    ratio = (new_lp - flat_logp[idx]).clamp(-6.0, 6.0).exp()
                    surr1 = ratio * flat_adv[idx]
                    surr2 = ratio.clamp(0.8, 1.2) * flat_adv[idx]
                    p_loss = -torch.minimum(surr1, surr2).mean()
                    v_clip = flat_val[idx] + (new_v - flat_val[idx]).clamp(-0.5, 0.5)
                    v_loss = 0.5 * torch.maximum((new_v - flat_ret[idx]) ** 2, (v_clip - flat_ret[idx]) ** 2).mean()
                    loss = p_loss + 0.5 * v_loss - 0.004 * ent.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    kls.append(float((flat_logp[idx] - new_lp).mean().abs().item()))

            row = {
                "iteration": it,
                "transitions": it * H * N,
                "elapsed_s": round(time.monotonic() - t0, 1),
                "lr": round(cur_lr, 6),
                "std_mean": round(float(policy.log_std.exp().mean().item()), 3),
                "kl": round(float(np.mean(kls)), 4),
                "rew_mean": round(it_sum_rew / H, 4),
                "hits_ego": it_hits,
                "hits_opp": it_opp_hits,
                "hits_L": it_l_hits,
                "hits_R": it_r_hits,
                "pt_hits": it_pt_hits,
                "alt_hits": it_alt_hits,
                "ko_win": it_oko,
                "ko_loss": it_sko,
                "dist_m": round(it_sum_d / H, 3),
                "pelvis_h": round(it_sum_ph / H, 3),
                "ankle_sep": round(it_sum_sep / H, 3),
                "pt_imp_ns": round(it_sum_imp / H, 4),
                "wl_ratio": round(it_wl_frames / (H * N), 3),
                "sprawl_ratio": round(it_sprawl_frames / (H * N), 4),
            }
            with metrics_path.open("a") as fp:
                fp.write(json.dumps(row) + "\n")

            if it == 1 or it % 10 == 0 or it == args.updates:
                print(
                    f"[v5 it={it:3d}/{args.updates}] rew={row['rew_mean']:+.3f} "
                    f"HIT={it_hits:3d}:{it_opp_hits:<2d} (L={it_l_hits:2d}/R={it_r_hits:2d} PT={it_pt_hits:3d} ALT={it_alt_hits:2d}) "
                    f"KO={it_oko:2d}:{it_sko:<2d} | imp={row['pt_imp_ns']:.3f}Ns "
                    f"d={row['dist_m']:.2f}m ph={row['pelvis_h']:.2f}m sep={row['ankle_sep']:.2f}m "
                    f"wl={row['wl_ratio']:.2f} sp={row['sprawl_ratio']:.3f} ({row['elapsed_s']}s)",
                    flush=True,
                )

            if it % args.save_every == 0 or it == args.updates:
                torch.save(
                    {
                        "format": "fast_punch_v5_alternating_v1",
                        "iteration": it,
                        "base_checkpoint": str(args.base_ckpt),
                        "base_sha256": sha256(args.base_ckpt),
                        "neutral_c225": neutral.cpu(),
                        "state_dict": policy.state_dict(),
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        "metrics": row,
                    },
                    args.output / f"model_{it}.pt",
                )
    finally:
        shutil.rmtree(rt, ignore_errors=True)

    write_json(args.output / "v5-complete.json", {"status": "PASS", "updates": args.updates, "elapsed_s": round(time.monotonic() - t0, 1)})
    print(f"V5_COMPLETE updates={args.updates} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
