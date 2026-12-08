"""Stage 4: Competition-legal Spherical PPO + AMP RL for Hand-Supported Leg-Sweep Knockdown KO.

Trains the 1097 -> latent32 -> frozen Sweep Motion Decoder -> C225 SphericalActorCritic
on untouched competition MuJoCo physics, frozen HoloMotion V2 lower controller, and
unchanged production 200 Hz referee (5 N*s hand HIT + 3.0 s < 0.30 m KO +1000).

Supports:
  --opponent-mode standing       : balanced standing G1 opponent (Stage 4A)
  --opponent-mode fixed-v2-96    : frozen attacking V2-96 opponent (Stage 4B)
  --opponent-mode mixed          : 50% standing / 50% frozen V2-96 (generalization)
"""
import os

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE / "HoloMotion"), str(BASE / "scripts"), str(BASE / "scripts/sweep_v1"), str(BASE / "scripts/leg_attacks_v3")]

import single_reference
single_reference.install()

import sweep_contacts
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import state_sha256
from holoboxing.training.rsl_rl.algorithms.ppo import require_finite
from holoboxing.training.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from holoboxing.training.scripts.common import write_json
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS, sha256
from holoboxing.training.tasks.combat.mdp.geometry import matrix


V2_96_CKPT = BASE / "outputs/rl-six-v2-96-v1/frozen-opponent/model_96.pt"


def install_sweep_combat_env(env):
    """Attach 200 Hz SweepContactObserver + production referee + physically grounded sweep-KO rewards."""
    observer = sweep_contacts.SweepContactObserver(env.physics)
    substep, reset, step = env.physics.substep, env.physics.reset, env.step
    point_ids = [BODY_NAMES.index(n) for n in POINTS]
    floor_h = float(env.physics.floor_height)
    low_streak = torch.zeros((env.num_envs, 2), device=env.device)

    totals = {
        "frames": 0,
        "invalid": 0,
        "hits": [0, 0],
        "ko": [0, 0],
        "hand_floor_support_frames": 0,
        "leg_opp_contact_frames": 0,
        "hand_supported_sweep_hit_frames": 0,
        "opp_low_frames": 0,
        "ego_low_frames": 0,
        "max_leg_opp_force_n": 0.0,
        "max_hand_floor_force_n": 0.0,
    }

    def observed_substep():
        substep()
        observer.observe()

    def observed_reset(ids):
        reset(ids)
        observer.reset(ids)
        low_streak[ids] = 0.0

    def observed_step(actions):
        observer.begin_control_step()
        # Disable legacy sandbag sustained-contact timeout; preserve true official KO & round timeout.
        for buf in env.continuous_time_buffers.values():
            buf.zero_()

        observations, rewards, done, infos = step(actions)
        max_f, imp = observer.finish_control_step()
        invalid = infos["invalid_envs"]
        valid = ~invalid

        # Official 200 Hz hand hits & official 3.0 s KO
        counts = torch.as_tensor(observer.official.hits.copy(), device=env.device)
        counts[invalid] = 0.0
        ko = torch.stack([infos[a]["terminated"] for a in ("robot_A", "robot_B")], -1) & valid[:, None]

        # Robot A (ego) & Robot B (opponent) 5-point positions, velocities, orientations
        ego_d = env.scene["robot_A"].data
        opp_d = env.scene["robot_B"].data
        ego_p = ego_d.body_pos_w[:, point_ids]     # [N, 5, 3]: pelvis, lw, rw, lf, rf
        ego_v = ego_d.body_lin_vel_w[:, point_ids] # [N, 5, 3]
        ego_q = ego_d.body_quat_w[:, point_ids[0]] # pelvis quat WXYZ
        opp_p = opp_d.body_pos_w[:, point_ids]
        opp_q = opp_d.body_quat_w[:, point_ids[0]]

        ego_pelvis_h = ego_p[:, 0, 2] - floor_h
        opp_pelvis_h = opp_p[:, 0, 2] - floor_h
        ego_wrist_h = ego_p[:, 1:3, 2].min(dim=-1).values - floor_h
        ego_foot_h = ego_p[:, 3:5, 2] - floor_h  # [N, 2]

        ego_low = env.metrics["robot_A"]["fallen"] & valid
        opp_low = env.metrics["robot_B"]["fallen"] & valid
        low_streak[:, 0] = torch.where(ego_low, low_streak[:, 0] + DT, torch.zeros_like(low_streak[:, 0]))
        low_streak[:, 1] = torch.where(opp_low, low_streak[:, 1] + DT, torch.zeros_like(low_streak[:, 1]))
        low_streak[done] = 0.0

        # Distance & facing direction
        to_opp_xy = opp_p[:, 0, :2] - ego_p[:, 0, :2]
        dist_xy = to_opp_xy.norm(dim=-1).clamp_min(1e-6)
        dir_to_opp = to_opp_xy / dist_xy[:, None]
        ego_rot = matrix(ego_q)
        ego_fwd_xy = ego_rot[:, :2, 0]
        ego_fwd_xy = ego_fwd_xy / ego_fwd_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_face = (ego_fwd_xy * dir_to_opp).sum(-1)

        opp_rot = matrix(opp_q)
        opp_up_z = opp_rot[:, 2, 2].clamp(-1.0, 1.0)

        # 1. Strong, non-vanishing approach & facing from any arena distance (0.5 m to 3.5 m)
        ego_v_xy = ego_v[:, 0, :2]
        v_toward = (ego_v_xy * dir_to_opp).sum(-1)
        need_close = (dist_xy > 0.72).float()
        dist_score = torch.exp(-((dist_xy - 0.70).clamp_min(0.0) / 1.40) ** 2)
        face_score = ((cos_face + 0.2) / 1.2).clamp(0.0, 1.0)
        engage_gate = (dist_xy < 1.45).float()
        ego_safe_gate = (low_streak[:, 0] < 1.5).float()
        r_approach = (
            1.5 * dist_score
            + 1.0 * face_score
            + 2.0 * need_close * v_toward.clamp(-0.5, 1.5)
        ) * (~ego_low).float()

        # 2. Low horizontal leg sweep kinematics (either left or right foot)
        radial = ego_p[:, 3:5, :2] - ego_p[:, 0:1, :2]  # [N, 2, 2]
        rad = radial.norm(dim=-1).clamp_min(1e-6)       # [N, 2]
        rad_hat = radial / rad[..., None]
        rel_v_xy = ego_v[:, 3:5, :2] - ego_v[:, 0:1, :2]
        # Tangential horizontal velocity around pelvis: |rad_hat x rel_v_xy|
        v_tan = (rad_hat[..., 0] * rel_v_xy[..., 1] - rad_hat[..., 1] * rel_v_xy[..., 0]).abs()
        low_foot_gate = ((ego_foot_h >= -0.04) & (ego_foot_h <= 0.34)).float()
        ext_score = ((rad - 0.22) / 0.25).clamp(0.0, 1.0)
        foot_to_opp_xy = (ego_p[:, 3:5, :2] - opp_p[:, 0:1, :2]).norm(dim=-1)
        foot_close_bonus = torch.exp(-(foot_to_opp_xy ** 2) / 0.35)
        per_leg_sweep = low_foot_gate * ext_score * torch.tanh(v_tan / 1.4) * (0.4 + 0.6 * foot_close_bonus)
        best_sweep_activity = per_leg_sweep.max(dim=-1).values
        r_low_sweep = 4.0 * best_sweep_activity * engage_gate * ego_safe_gate

        # 3. Real physical hand-on-floor support (200 Hz contact force + low wrist while crouching & sweeping)
        hand_floor_f = max_f[:, 0:2].max(dim=-1).values  # [N] Newtons
        crouch_gate = ((ego_pelvis_h >= 0.29) & (ego_pelvis_h <= 0.66)).float()
        real_hand_contact = torch.tanh((hand_floor_f - 8.0).clamp_min(0.0) / 45.0)
        low_wrist_shaping = 0.35 * torch.exp(-(ego_wrist_h - 0.12).clamp_min(0.0) / 0.16)
        sweep_or_attack = (0.30 + 0.70 * (best_sweep_activity > 0.12).float())
        r_hand_support = 3.5 * (real_hand_contact + low_wrist_shaping) * crouch_gate * engage_gate * ego_safe_gate * sweep_or_attack

        # 4. Real physical 200 Hz leg-to-opponent contact force & impulse!
        leg_opp_f = max_f[:, 2:4].max(dim=-1).values      # [N] Newtons
        leg_opp_imp = imp[:, 2:4].sum(dim=-1)             # [N] N*s in this 20 ms control step
        r_leg_contact = 6.0 * torch.tanh(leg_opp_f / 55.0) + 6.0 * (leg_opp_imp / 1.2).clamp(0.0, 1.0)
        r_leg_contact = r_leg_contact * ego_safe_gate

        # Combo bonus: real physical hand-on-ground support + real physical leg-to-opponent impact!
        has_hand_support = (hand_floor_f >= 10.0) | (ego_wrist_h < 0.26)
        has_leg_hit = leg_opp_f >= 15.0
        r_combo = 10.0 * (has_hand_support & has_leg_hit & (ego_pelvis_h >= 0.28)).float()

        # 5. Opponent destabilization, knockdown, and staying upright while opponent is down!
        opp_tilt = (1.0 - opp_up_z).clamp(0.0, 1.0)
        opp_drop = (0.72 - opp_pelvis_h).clamp(0.0, 0.50) / 0.50
        opp_down_ego_up = (opp_low & (~ego_low)).float()
        r_opp_down = (2.5 * opp_tilt + 4.0 * opp_drop) * (dist_xy < 1.8).float() + 8.0 * opp_down_ego_up

        # 6. Ego safe recovery (prevents self-KO / double-KO draw while allowing brief low sweeps)
        ego_vz = ego_v[:, 0, 2]
        r_ego_low_pen = -3.0 * ego_low.float() * (1.0 + low_streak[:, 0])
        r_ego_recover = 1.5 * (ego_pelvis_h < 0.42).float() * ego_vz.clamp(0.0, 1.0)

        # Combine continuous terms (* DT) and discrete official referee events
        extra = {
            "sweep_approach": DT * r_approach,
            "sweep_low_leg_motion": DT * r_low_sweep,
            "sweep_hand_support": DT * r_hand_support,
            "sweep_leg_opp_contact": DT * r_leg_contact,
            "sweep_hand_leg_combo": DT * r_combo,
            "sweep_opp_destabilize_down": DT * r_opp_down,
            "sweep_ego_recovery": DT * (r_ego_low_pen + r_ego_recover),
            "official_hit": 2.5 * counts[:, 0],
            "official_hit_received": -2.0 * counts[:, 1],
            "official_ko": 25.0 * ko[:, 1].float(),
            "official_ko_received": -25.0 * ko[:, 0].float(),
        }
        for v in extra.values():
            v[invalid] = 0.0
        env.reward_terms["robot_A"].update(extra)
        rewards["robot_A"] = rewards["robot_A"] + sum(extra.values())

        # Accumulate real physical audit counters
        totals["frames"] += int(valid.sum())
        totals["invalid"] += int(invalid.sum())
        for k, tensor in (("hits", counts), ("ko", ko)):
            inc = tensor.sum(0).long().cpu().tolist()
            totals[k] = [a + b for a, b in zip(totals[k], inc, strict=True)]
        totals["hand_floor_support_frames"] += int(((hand_floor_f >= 10.0) & valid).sum())
        totals["leg_opp_contact_frames"] += int(((leg_opp_f >= 15.0) & valid).sum())
        totals["hand_supported_sweep_hit_frames"] += int((has_hand_support & has_leg_hit & valid).sum())
        totals["opp_low_frames"] += int(opp_low.sum())
        totals["ego_low_frames"] += int(ego_low.sum())
        if bool(valid.any()):
            totals["max_leg_opp_force_n"] = max(totals["max_leg_opp_force_n"], float(leg_opp_f[valid].max().item()))
            totals["max_hand_floor_force_n"] = max(totals["max_hand_floor_force_n"], float(hand_floor_f[valid].max().item()))

        env.metrics["robot_A"].update({
            "hand_floor_force_n": hand_floor_f,
            "leg_opp_force_n": leg_opp_f,
            "opp_fallen": opp_low.float(),
            "sweep_activity": best_sweep_activity,
        })
        infos["official_hits"] = counts
        infos["official_ko"] = ko
        infos["sweep_max_force"] = max_f
        return observations, rewards, done, infos

    env.physics.substep = observed_substep
    env.physics.reset = observed_reset
    env.step = observed_step
    return observer, totals


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--opponent-mode", choices=("standing", "fixed-v2-96", "mixed"), default="standing")
    parser.add_argument("--fixed-opponent", type=Path, default=V2_96_CKPT)
    parser.add_argument("--checkpoint-every", type=int, default=64)
    options, remaining = parser.parse_known_args(argv)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from holoboxing.training.envs import mujoco_env
    from holoboxing.training.scripts import train_mujoco

    original_terms = mujoco_env.terms
    KEEP_BASE_A = {"action_rate_l2", "foot_slip_penalty", "joint_limit"}
    SCALE_BASE_A = {"action_rate_l2": -0.005, "foot_slip_penalty": -0.005, "joint_limit": -0.5}

    def sweep_terms(agent):
        if agent == "robot_B":
            return original_terms(agent)
        kept = []
        for name, weight, fn, params in original_terms(agent):
            if name in KEEP_BASE_A:
                kept.append((name, SCALE_BASE_A[name], fn, params))
        return kept

    mujoco_env.terms = sweep_terms

    class SweepCombatRunner(OnPolicyRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.opponent_pool = None
            self.fixed_opponent = None
            if options.opponent_mode in ("fixed-v2-96", "mixed"):
                assert options.fixed_opponent.is_file(), options.fixed_opponent
                self.fixed_opponent = (
                    load_policy(options.fixed_opponent)
                    .to(self.device)
                    .eval()
                    .requires_grad_(False)
                )
            # Keep actor normalizer frozen to the supervised statistics (prevents drift)
            for role in ("ego", "opponent"):
                self.normalizers[f"actor_{role}"].update = lambda *args: None

            self.observer, self.sweep_totals = install_sweep_combat_env(self.env)
            self.protocol = {
                "stage": f"sweep_rl_{options.opponent_mode}",
                "opponent_mode": options.opponent_mode,
                "fixed_opponent": str(options.fixed_opponent) if self.fixed_opponent is not None else None,
                "fixed_opponent_sha256": sha256(options.fixed_opponent) if self.fixed_opponent is not None else None,
                "scoring": "production_referee_200Hz_5Ns_plus_3s_KO",
                "contacts": "200Hz_hand_floor_and_leg_opponent_normal_force",
                "actor_normalization": "frozen_supervised_statistics",
            }
            write_json(self.output / "sweep-rl-protocol.json", self.protocol)

        @torch.no_grad()
        def _opponent_actions(self, snapshots):
            if options.opponent_mode == "standing":
                return super()._opponent_actions(snapshots)
            raw = self.observations["robot_B"]["task_policy"]
            act = self.fixed_opponent(raw)
            require_finite(act, "fixed opponent output")
            if options.opponent_mode == "mixed":
                # First half standing neutral reference, second half dynamic V2-96
                half = self.config.num_envs // 2
                act = act.clone()
                act[:half] = self.policy.taskpolicy_ego.neutral_reference.to(act.device)
            return {"robot_B": act}

        def learn(self, updates, *args, **kwargs):
            kwargs["save_interval"] = options.checkpoint_every
            kwargs["extra_save_interval"] = options.checkpoint_every
            result = super().learn(updates, *args, **kwargs)
            assert self.algorithm.optimizer_steps["opponent"] == 0
            write_json(
                self.output / "sweep-rl-complete.json",
                {
                    "status": "PASS",
                    "updates": self.iteration,
                    "transitions_per_role": self.transitions_per_role,
                    "invalid_transitions": self.invalid_transitions,
                    "sweep_totals": self.sweep_totals,
                    "protocol": self.protocol,
                },
            )
            return result

    train_mujoco.OnPolicyRunner = SweepCombatRunner
    from holoboxing.training.train_rl import main as train_rl_main
    train_rl_main(remaining)


if __name__ == "__main__":
    main()
