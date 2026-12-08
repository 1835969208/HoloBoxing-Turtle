"""Step 1 (crawl-prior-v3-antipin): Harvest & settle physically valid 'opponent-pinned-on-back' MuJoCo states
for training curriculum AND held-out anti-pin benchmark, and measure baseline crawl_prior_v3_champ.

Produces:
  - data/crawl-prior-v3-antipin/train_pin_states.pt  (diverse real + settled pinned-on-back qpos/qvel)
  - data/crawl-prior-v3-antipin/eval_pin_states.pt   (held-out 32 pinned-on-back scenarios, never used in training)
"""
import os

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "contacts"),
]

from holoboxing.data.common import write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS
from holoboxing.training.tasks.combat.mdp.geometry import matrix

CHAMP_PT = BASE / "outputs/crawl-prior-v3/stage4c/rl4c-meas-bal/model_384.pt"
V2_96_CKPT = BASE / "outputs/rl-six-v2-96-v1/frozen-opponent/model_96.pt"
TERMINAL32_CKPT = BASE / "HoloMotion/results/anchored32-counter-v1/score-repair-v2/terminal-train/model_32.pt"
SWEEP_V3_CKPT = BASE / "outputs/sweep-v1/rl-v3-exact-vs-v2-96/model_512.pt"


def euler_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float32)


def set_env_qpos_qvel(env, env_ids, qpos_batch: torch.Tensor, qvel_batch: torch.Tensor):
    qp = wp.to_torch(env.physics.data.qpos)
    qv = wp.to_torch(env.physics.data.qvel)
    qp[env_ids] = qpos_batch.to(qp.device, qp.dtype)
    qv[env_ids] = qvel_batch.to(qv.device, qv.dtype)
    env.physics.targets[env_ids] = qp[env_ids][:, env.physics.qi]
    env.physics.net_history[env_ids] = 0
    env.physics.paired_history[env_ids] = 0
    env.physics.joint_acceleration[env_ids] = 0
    env.physics.forward()


@torch.no_grad()
def harvest_states(num_envs: int, seed: int, out_path: Path, target_real: int, target_synth: int):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = "cuda:0"
    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
    env = mujoco_env.MujocoSandbagEnv(assets, paths, num_envs, device, out_path.parent / f".rt_{seed}", seed, standing_reference=None)

    ego = load_policy(CHAMP_PT).to(device).eval()
    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()
    opp_t32 = load_policy(TERMINAL32_CKPT).to(device).eval()
    neutral = torch.as_tensor(load_neutral_reference(paths["lower_onnx"], paths["arena_scene"]), device=device, dtype=torch.float32)

    pid = [BODY_NAMES.index(n) for n in POINTS]
    torso_id = BODY_NAMES.index("torso_link")
    floor_h = float(env.physics.floor_height)

    # Phase A: Harvest REAL match pinned-on-back states + clean bear-crawl base states
    obs = env.reset()
    pin_streak = torch.zeros(num_envs, device=device)
    real_qpos, real_qvel, real_meta = [], [], []
    crawl_bases = []

    for step_i in range(700):
        act_a = ego(obs["robot_A"]["task_policy"])
        half = num_envs // 2
        act_b = torch.cat([
            opp_v2(obs["robot_B"]["task_policy"][:half]),
            opp_t32(obs["robot_B"]["task_policy"][half:]),
        ], dim=0)
        obs, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
        ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
        pa, pb = ed.body_pos_w[:, pid[0]], od.body_pos_w[:, pid[0]]
        pah, pbh = pa[:, 2] - floor_h, pb[:, 2] - floor_h
        dxy = (pb[:, :2] - pa[:, :2]).norm(dim=-1)
        opp_up = matrix(od.body_quat_w[:, torso_id])[:, 2, 2]
        valid = ~infos["invalid_envs"]

        if step_i in (140, 200, 260) and len(crawl_bases) < 32:
            qp = env.physics.data.qpos.numpy()
            qv = env.physics.data.qvel.numpy()
            for w in range(num_envs):
                if valid[w] and 0.36 <= pah[w] <= 0.46 and dxy[w] > 0.9:
                    crawl_bases.append((qp[w].copy(), qv[w].copy()))

        pinned = valid & (pah >= 0.31) & (pah <= 0.52) & (pbh >= 0.30) & (pbh <= 0.62) & (opp_up < 0.52) & (dxy < 0.58)
        pin_streak = torch.where(pinned, pin_streak + DT, torch.zeros_like(pin_streak))
        if step_i > 80 and (pin_streak >= 0.40).any() and len(real_qpos) < target_real:
            qp = env.physics.data.qpos.numpy()
            qv = env.physics.data.qvel.numpy()
            for w in torch.where(pin_streak >= 0.40)[0].tolist():
                if len(real_qpos) >= target_real:
                    break
                real_qpos.append(qp[w].copy())
                real_qvel.append(qv[w].copy())
                real_meta.append({"kind": "real", "pelvA": round(float(pah[w]), 3), "pelvB": round(float(pbh[w]), 3), "oppUp": round(float(opp_up[w]), 3), "dxy": round(float(dxy[w]), 3)})
                pin_streak[w] = 0.0

    # Phase B: Synthesize & physically settle diverse opponent-dropped-on-back states (exact video geometry!)
    synth_qpos, synth_qvel, synth_meta = [], [], []
    if crawl_bases and target_synth > 0:
        rounds = max(1, (target_synth + num_envs - 1) // num_envs + 2)
        for rd in range(rounds):
            if len(synth_qpos) >= target_synth:
                break
            obs = env.reset()
            qp_init = np.zeros((num_envs, 72), dtype=np.float32)
            qv_init = np.zeros((num_envs, 70), dtype=np.float32)
            for w in range(num_envs):
                bqp, bqv = crawl_bases[int(rng.integers(0, len(crawl_bases)))]
                qp = bqp.copy()
                qv = np.zeros_like(bqv)
                # Place robot_B (qpos[36:72]) directly above Red's back in tripped/fallen horizontal orientation!
                ax, ay, az = qp[0], qp[1], qp[2]
                dx = float(rng.uniform(-0.22, 0.22))
                dy = float(rng.uniform(-0.22, 0.22))
                dz = float(rng.uniform(0.28, 0.42))  # drops gently onto Red's back (az ~ 0.40 + 0.34 = 0.74)
                # Horizontal supine/prone/side-lying pose (pitch +-75..105 deg, random roll & yaw)
                pitch = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.25, 1.65))
                roll = float(rng.uniform(-0.65, 0.65))
                yaw = float(rng.uniform(-math.pi, math.pi))
                qp[36] = ax + dx
                qp[37] = ay + dy
                qp[38] = az + dz
                qp[39:43] = euler_to_quat_wxyz(roll, pitch, yaw)
                # Slight natural joint bend for fallen opponent
                qp[43:72] = bqp[43:72] + rng.uniform(-0.15, 0.15, size=29).astype(np.float32)
                qp_init[w] = qp
                qv_init[w] = qv
            all_ids = torch.arange(num_envs, device=device)
            set_env_qpos_qvel(env, all_ids, torch.from_numpy(qp_init), torch.from_numpy(qv_init))
            # Refresh observations & settle for 0.6s (30 steps) under real physics with rl4c-meas-bal holding plank & Blue flailing!
            for s in range(32):
                # Recompute obs via env.step with champ & opponent
                if s == 0:
                    act_a = neutral.unsqueeze(0).expand(num_envs, -1)
                    act_b = neutral.unsqueeze(0).expand(num_envs, -1)
                else:
                    act_a = ego(obs["robot_A"]["task_policy"])
                    half = num_envs // 2
                    act_b = torch.cat([
                        opp_v2(obs["robot_B"]["task_policy"][:half]),
                        opp_t32(obs["robot_B"]["task_policy"][half:]),
                    ], dim=0)
                obs, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
            ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
            pa, pb = ed.body_pos_w[:, pid[0]], od.body_pos_w[:, pid[0]]
            pah, pbh = pa[:, 2] - floor_h, pb[:, 2] - floor_h
            dxy = (pb[:, :2] - pa[:, :2]).norm(dim=-1)
            opp_up = matrix(od.body_quat_w[:, torso_id])[:, 2, 2]
            valid = ~infos["invalid_envs"]
            qp_now = env.physics.data.qpos.numpy()
            qv_now = env.physics.data.qvel.numpy()
            for w in range(num_envs):
                if len(synth_qpos) >= target_synth:
                    break
                # Strictly accept ONLY genuine video-style pinned states: BOTH pelv > 0.31m, Blue tilted & on Red!
                if valid[w] and (0.31 <= pah[w] <= 0.50) and (0.31 <= pbh[w] <= 0.62) and (opp_up[w] < 0.55) and (dxy[w] < 0.55):
                    synth_qpos.append(qp_now[w].copy())
                    synth_qvel.append(qv_now[w].copy())
                    synth_meta.append({"kind": "settled_pin", "pelvA": round(float(pah[w]), 3), "pelvB": round(float(pbh[w]), 3), "oppUp": round(float(opp_up[w]), 3), "dxy": round(float(dxy[w]), 3)})

    all_qpos = np.asarray(real_qpos + synth_qpos, dtype=np.float32)
    all_qvel = np.asarray(real_qvel + synth_qvel, dtype=np.float32)
    all_meta = real_meta + synth_meta
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": torch.from_numpy(all_qpos), "qvel": torch.from_numpy(all_qvel), "meta": all_meta}, out_path)
    print(f"SAVED {out_path}: total={len(all_qpos)} (real={len(real_qpos)}, settled_pin={len(synth_qpos)})", flush=True)
    if len(all_meta) > 0:
        print("  sample metas:", all_meta[:4], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=BASE / "data/crawl-prior-v3-antipin")
    args = p.parse_args()
    harvest_states(32, 81001, args.out_dir / "train_pin_states.pt", target_real=24, target_synth=96)
    harvest_states(32, 82099, args.out_dir / "eval_pin_states.pt", target_real=8, target_synth=24)


if __name__ == "__main__":
    main()
