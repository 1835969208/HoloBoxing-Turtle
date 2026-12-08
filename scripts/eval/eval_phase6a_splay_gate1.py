"""Gate 1 Benchmark: Evaluates Calm Figure-8 Splay Silhouette + 80-Bout Pre-15s Anti-Collision/Impulse
Stress Suite + PINS64 Non-Loss across v2-stable and all Phase 6A H1 candidates.
"""
import argparse, json, os, shutil, sys
from pathlib import Path
import torch
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE/"HoloMotion"), str(BASE/"scripts"), str(BASE/"scripts/fast_punch_v1"), str(BASE/"scripts/unified_v9")]
from export_and_eval_unified_v9 import eval_pins64
from export_splay_v2_stable import SplayV2StableFusedV9
from holoboxing.training.export import load_policy
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v9_deepsquat import load_v9_policy
from train_phase3_specialist_ppo import CRAWLER_4A_PT, T32_PT, V10N_PT, V2C_PT, _resolve_opp_ckpt
from unified_policy import load_unified_policy, make_boxing_env

V14M_PT = BASE / "outputs/fast-punch-v1/rl-v14m-od27-sledge/model_180.pt"


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = "cuda"
    seed_everything(9991)
    pol, _ = load_unified_policy(args.ckpt, device=device)
    mod = SplayV2StableFusedV9(pol.eval(), gate_mode="G1").to(device).eval()

    # 1) 80-Bout Pre-15s Anti-Collision / Lateral-Impulse Stress Test
    #   [0:16]  Standing + strong lateral push & roll impulses @ t=3s, 6.5s, 10s
    #   [16:32] 4A_Crawler (low-crawler ramming & squeeze)
    #   [32:48] FastPunch v10n (deep-squat smash)
    #   [48:64] v14m-m180 (high-impulse resonance piston jabber)
    #   [64:80] V2-96 (upright rushdown)
    N = 80
    rt = Path(f"/tmp/rt_g1_{args.name}_{os.getpid()}")
    env, neutral = make_boxing_env(N, 800, rt, seed=9991, device=device)
    fh = float(env.physics.floor_height)

    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)
    opp_v14m = load_v9_policy(V14M_PT, device=device)
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()

    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")
    i_lelb = BODY_NAMES.index("left_elbow_link")
    i_relb = BODY_NAMES.index("right_elbow_link")
    i_lw = BODY_NAMES.index("left_wrist_yaw_link")
    i_rw = BODY_NAMES.index("right_wrist_yaw_link")

    obs = env.reset()
    # Half of active-opponent envs spawn closer (0.65..1.05m) to test intense collision/squeezing!
    qp = wp.to_torch(env.physics.data.qpos)
    qv = wp.to_torch(env.physics.data.qvel)
    qi1 = qp.shape[1] // 2
    close_ids = torch.arange(16, 80, 2, device=device)
    qp[close_ids, qi1 + 0] = qp[close_ids, 0] + 0.82
    qv[close_ids] = 0.0
    env.physics.targets[close_ids] = qp[close_ids][:, env.physics.qi]
    env.physics.forward()
    env._state()

    active = torch.ones(N, dtype=torch.bool, device=device)
    ko_a = torch.zeros(N, dtype=torch.bool, device=device)
    max_roll = torch.zeros(N, device=device)
    drop_step = torch.full((16,), 750.0, device=device)
    pelv_zs, head_zs, elb_zs, wseps, spds_calm, spds_press = [], [], [], [], [], []

    with torch.no_grad():
        for st in range(750):  # 15.0s pre-30s stress test!
            t_rem = 60.0 - st * DT
            if st in (150, 325, 500):
                sgn = torch.where(torch.arange(16, device=device) % 2 == 0, 1.0, -1.0)
                if st == 325:
                    sgn = -sgn
                mag = 3.0 if st == 150 else (4.0 if st == 325 else 4.8)
                qv[0:16, 3] += sgn * mag
                qv[0:16, 1] += sgn * 0.60
                env.physics.forward()
                env._state()

            oa = obs["robot_A"]["task_policy"].clone()
            ob = obs["robot_B"]["task_policy"].clone()
            oa[:, 1095] = t_rem
            ob[:, 1095] = t_rem

            act_a = mod(oa)
            act_b = neutral.expand(N, -1).clone()
            act_b[16:32] = opp_cr(ob[16:32])
            act_b[32:48] = opp_v10n(ob[32:48])
            act_b[48:64] = opp_v14m(ob[48:64])
            act_b[64:80] = opp_v2(ob[64:80])
            obs, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})

            ed, od = env.scene["robot_A"].data, env.scene["robot_B"].data
            bp, bq = ed.body_pos_w, ed.body_quat_w
            pelv_h = bp[:, i_pelv, 2] - fh
            torso_h = bp[:, i_torso, 2] - fh
            qw, qx, qy, qz = bq[:, i_torso, 0], bq[:, i_torso, 1], bq[:, i_torso, 2], bq[:, i_torso, 3]
            head_z = torso_h + 0.02 * (2.0 * (qx * qz - qw * qy)) + 0.24 * (1.0 - 2.0 * (qx * qx + qy * qy))
            elb_z = 0.5 * ((bp[:, i_lelb, 2] - fh) + (bp[:, i_relb, 2] - fh))
            wsep = (bp[:, i_lw, :2] - bp[:, i_rw, :2]).norm(dim=-1)
            spd = ed.root_lin_vel_w[:, :2].norm(dim=-1)

            # Drop time on calm Standing [0:16] before first impulse (st < 150)
            if st < 150:
                splayed_now = (pelv_h[0:16] <= 0.395) & (elb_z[0:16] <= 0.195) & (wsep[0:16] >= 0.55)
                drop_step = torch.where(splayed_now & (drop_step == 750.0), torch.full_like(drop_step, float(st)), drop_step)

            if 95 <= st <= 145:  # calm window t=1.9..2.9s on [0:16]
                pelv_zs.append(pelv_h[0:16].mean().item())
                head_zs.append(head_z[0:16].mean().item())
                elb_zs.append(elb_z[0:16].mean().item())
                wseps.append(wsep[0:16].mean().item())
                spds_calm.append(spd[0:16].mean().item())

            dxy = (od.body_pos_w[:, i_pelv, :2] - bp[:, i_pelv, :2]).norm(dim=-1)
            m_pr = active[16:] & (dxy[16:] < 0.70) & (st >= 70)
            if m_pr.any():
                spds_press.append(spd[16:][m_pr].mean().item())

            rx, rz = oa[:, 978:981], oa[:, 981:984]
            roll_abs = (rz[:, 0] * rx[:, 1] - rz[:, 1] * rx[:, 0]).abs()
            max_roll[active] = torch.maximum(max_roll[active], roll_abs[active])

            ka = infos["robot_A"]["terminated"] & active
            if ka.any():
                ko_a[ka] = True
                active[ka] = False

    shutil.rmtree(rt, ignore_errors=True)

    # 2) Held-out PINS64 check
    pins = eval_pins64(mod, opp_v2, opp_t32, device=device)
    p64 = pins["total64"]
    pins_nl = round((p64["win"] + p64["draw"]) / p64["n"], 4)

    res = {
        "name": args.name,
        "drop_s": round(float((drop_step * DT).mean().item()), 3),
        "pelv_z": round(sum(pelv_zs) / len(pelv_zs), 3),
        "head_z": round(sum(head_zs) / len(head_zs), 3),
        "elb_z": round(sum(elb_zs) / len(elb_zs), 3),
        "wsep": round(sum(wseps) / len(wseps), 3),
        "calm_spd": round(sum(spds_calm) / len(spds_calm), 3),
        "press_spd": round(sum(spds_press) / max(len(spds_press), 1), 3),
        "ko80": int(ko_a.sum().item()),
        "ko_imp16": int(ko_a[0:16].sum().item()),
        "ko_cr16": int(ko_a[16:32].sum().item()),
        "ko_v10n16": int(ko_a[32:48].sum().item()),
        "ko_v14m16": int(ko_a[48:64].sum().item()),
        "ko_v2_16": int(ko_a[64:80].sum().item()),
        "mean_max_roll": round(float(max_roll.mean().item()), 3),
        "pins64_wr": p64["win_rate"],
        "pins64_nl": pins_nl,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
