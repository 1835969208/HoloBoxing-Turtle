"""Phase 1C: Gate 3 Live MuJoCo Causal Bottleneck Verification for Unified-V9 32D Prior."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing"),
]

from holoboxing.data.common import write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import load_prior
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES
from train_fast_punch_v9_deepsquat import load_v9_policy
from unified_policy import make_boxing_env


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=Path, default=BASE / "outputs/unified-v9/prior/best.pt")
    ap.add_argument("--out", type=Path, default=BASE / "outputs/unified-v9/prior-gate3-report.json")
    args = ap.parse_args()

    device = "cuda"
    t0 = time.monotonic()
    prior, _ = load_prior(args.prior, device=device, frozen=True)
    v10n = load_v9_policy(BASE / "outputs/fast-punch-v1/rl-v10n-iron-straight-v10a/model_160.pt", device=device)
    opp_v2 = load_policy(BASE / "outputs/fast-punch-v1/rl-v2c-full-roster/model_512.pt").to(device).eval()
    opp_cr = load_policy(BASE / "outputs/sweep-v1/rl-stage4a-mixed/model_512.pt").to(device).eval()

    N = 16
    env, neutral = make_boxing_env(N, 450, BASE / "outputs/unified-v9/.rt_gate3", seed=99, device=device)
    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")
    floor_h = float(env.physics.floor_height)

    # Test A: v10n through prior bottleneck (8 vs Standing, 8 vs 4A_Crawler)
    obs = env.reset()
    min_h = torch.full((N,), 9.9, device=device)
    ph_sum = torch.zeros(N, device=device)
    ko_falls = 0
    rec_err_sum = 0.0

    with torch.no_grad():
        for st in range(380):
            obs_a = obs["robot_A"]["task_policy"]
            obs_b = obs["robot_B"]["task_policy"]
            c225_raw = v10n(obs_a)
            c225_bot = prior.decoder(prior.encode(c225_raw))
            rec_err_sum += float((c225_bot - c225_raw).reshape(N, 25, 9)[..., :3].norm(dim=-1).mean())

            act_b = neutral.expand(N, -1).clone()
            act_b[8:] = opp_cr(obs_b[8:])
            obs, _, _, infos = env.step({"robot_A": c225_bot, "robot_B": act_b})

            bp = env.scene["robot_A"].data.body_pos_w
            ph = bp[:, i_pelv, 2] - floor_h
            th = bp[:, i_torso, 2] - floor_h
            h = torch.minimum(ph, th)
            min_h = torch.minimum(min_h, h)
            ph_sum += ph
            if infos["robot_A"]["terminated"].any():
                ko_falls += int(infos["robot_A"]["terminated"].sum().item())

    v10n_res = {
        "envs": N,
        "steps": 380,
        "mean_pelvis_h_m": round(float((ph_sum / 380.0).mean()), 4),
        "min_pelv_or_torso_h_m": round(float(min_h.min()), 4),
        "ko_terminations": int(ko_falls),
        "mean_pos_bottleneck_err_cm": round(100.0 * rec_err_sum / 380.0, 3),
    }

    # Test B: low-plank -> stand-up -> v10n through prior bottleneck
    obs = env.reset()
    min_h_rise = torch.full((N,), 9.9, device=device)
    max_h_rise = torch.zeros(N, device=device)
    rise_falls = 0
    end_ph = None

    with torch.no_grad():
        for st in range(380):
            obs_a = obs["robot_A"]["task_policy"]
            obs_b = obs["robot_B"]["task_policy"]
            if st < 110:
                c225_raw = opp_cr(obs_a)
            elif st < 165:
                alpha = (st - 110) / 55.0
                c225_raw = (1.0 - alpha) * neutral.expand(N, -1) + alpha * v10n(obs_a)
            else:
                c225_raw = v10n(obs_a)
            c225_bot = prior.decoder(prior.encode(c225_raw))

            act_b = neutral.expand(N, -1).clone()
            act_b[8:] = opp_v2(obs_b[8:])
            obs, _, _, infos = env.step({"robot_A": c225_bot, "robot_B": act_b})

            bp = env.scene["robot_A"].data.body_pos_w
            ph = bp[:, i_pelv, 2] - floor_h
            th = bp[:, i_torso, 2] - floor_h
            h = torch.minimum(ph, th)
            if st >= 110:
                min_h_rise = torch.minimum(min_h_rise, h)
                max_h_rise = torch.maximum(max_h_rise, ph)
                if infos["robot_A"]["terminated"].any():
                    rise_falls += int(infos["robot_A"]["terminated"].sum().item())
            if st == 379:
                end_ph = ph.clone()

    standup_res = {
        "envs": N,
        "min_h_during_rise_m": round(float(min_h_rise.min()), 4),
        "mean_max_pelvis_h_m": round(float(max_h_rise.mean()), 4),
        "mean_end_pelvis_h_m": round(float(end_ph.mean()), 4),
        "rise_ko_terminations": int(rise_falls),
        "reached_deepsquat_frac (>=0.43m)": round(float((max_h_rise >= 0.43).float().mean()), 4),
    }

    passed = (
        v10n_res["ko_terminations"] == 0
        and standup_res["rise_ko_terminations"] == 0
        and standup_res["reached_deepsquat_frac (>=0.43m)"] >= 0.85
    )
    rep = {
        "status": "PASS" if passed else "WARN",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "v10n_bottleneck": v10n_res,
        "standup_bottleneck": standup_res,
    }
    write_json(args.out, rep)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
