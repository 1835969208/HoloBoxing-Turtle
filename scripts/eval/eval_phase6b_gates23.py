"""Gate 2 & Gate 3 Comprehensive Evaluator for Phase 6B (v3) ONNX / PyTorch Candidates:
  - Gate 2 (64-bout 60s full match from t=0 -> splay -> 30s rise -> v15j piston jab):
      16x Standing | 16x v14m-m180 | 16x FastPunch-v10n | 16x 4A_Crawler
      Measures: glove_lat_m (<=0.11m = straight jab!), bullseye_ratio (pelvis/torso core hits!),
                hits_stand, post30_0hit_kol, 64-bout W/D/L!
  - PINS64 verification (>=87.5% Non-Loss).
"""
import argparse, json, os, shutil, sys
from pathlib import Path
import torch

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE/"HoloMotion"), str(BASE/"scripts"), str(BASE/"scripts/fast_punch_v1"), str(BASE/"scripts/unified_v9")]
import fast_punch_contacts
from export_and_eval_unified_v9 import eval_pins64
from export_splay_v3_v15jab import SplayV3PistonJabFusedV9
from holoboxing.training.export import load_policy
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v9_deepsquat import load_v9_policy
from train_phase3_specialist_ppo import CRAWLER_4A_PT, T32_PT, V10N_PT, V2C_PT, _resolve_opp_ckpt
from unified_policy import load_unified_policy, make_boxing_env

V14M_PT = BASE / "outputs/fast-punch-v1/rl-v14m-od27-sledge/model_180.pt"


def wdl_s(xs):
    w = sum(1 for x in xs if "win" in x)
    d = sum(1 for x in xs if x == "draw")
    l = sum(1 for x in xs if "loss" in x)
    return f"{w}W/{d}D/{l}L"


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--ramp35-v2", action="store_true")
    args = ap.parse_args()

    device = "cuda"
    seed_everything(60301)
    pol, ck = load_unified_policy(args.ckpt, device=device)
    meta_cfg = ck.get("meta", {}).get("v15j_cfg", None) if isinstance(ck, dict) else None
    if args.ramp35_v2:
        from export_splay_v3_ramp35_v2 import SplayV3Ramp35V2FusedV9
        pol_cr, _ = load_unified_policy(BASE / "outputs/unified-v9/phase6a/h1_soups/s_50_50.pt", device="cpu")
        mod = SplayV3Ramp35V2FusedV9(pol.cpu().eval(), pol_cr.eval(), meta_cfg).to(device).eval()
    else:
        mod = SplayV3PistonJabFusedV9(pol.eval(), v15j_cfg=meta_cfg).to(device).eval()

    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v10n = load_v9_policy(V10N_PT, device=device)
    opp_v14m = load_v9_policy(V14M_PT, device=device)
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_t32 = load_policy(_resolve_opp_ckpt(T32_PT, V2C_PT)).to(device).eval()

    # 1) Gate 2: Full 60s (3000 steps) 64-bout Kinematics + Bullseye + Combat Evaluation
    N = 64
    rt = Path(f"/tmp/rt_g2_{args.name}_{os.getpid()}")
    env, neutral = make_boxing_env(N, 3050, rt, seed=60301, device=device)
    fh = float(env.physics.floor_height)
    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")
    i_lw = BODY_NAMES.index("left_wrist_yaw_link")
    i_rw = BODY_NAMES.index("right_wrist_yaw_link")

    observer = fast_punch_contacts.FastPunchContactObserver(env.physics)
    orig_sub, orig_res = env.physics.substep, env.physics.reset
    env.physics.substep = lambda: (orig_sub(), observer.observe())
    env.physics.reset = lambda ids=None: (orig_res(ids), observer.reset(ids))

    obs = env.reset()
    active = torch.ones(N, dtype=torch.bool, device=device)
    sa = torch.zeros(N, device=device)
    sb = torch.zeros(N, device=device)
    outcome = ["draw"] * N
    ko_t = [-1.0] * N

    glat_sum = 0.0
    glat_n = 0
    hits_total = 0.0
    hits_bullseye = 0.0

    with torch.no_grad():
        for st in range(3000):
            observer.begin_control_step()
            t_rem = max(0.0, 60.0 - st * DT)
            oa = obs["robot_A"]["task_policy"].clone()
            ob = obs["robot_B"]["task_policy"].clone()
            oa[:, 1095] = t_rem
            oa[:, 1096] = (sa - sb).clamp(-15.0, 15.0)
            ob[:, 1095] = t_rem
            ob[:, 1096] = (sb - sa).clamp(-15.0, 15.0)

            act_a = mod(oa)
            act_b = neutral.expand(N, -1).clone()
            # [0:16] Standing | [16:32] v14m-m180 | [32:48] v10n | [48:64] 4A_Crawler
            act_b[16:32] = opp_v14m(ob[16:32])
            act_b[32:48] = opp_v10n(ob[32:48])
            act_b[48:64] = opp_cr(ob[48:64])

            obs, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
            observer.finish_control_step()
            counts = torch.as_tensor(observer.official.hits.copy(), device=device)
            ha = counts[:, 0] * active.float()
            hb = counts[:, 1] * active.float()
            sa += ha
            sb += hb

            if st >= 1520:  # Post-30s upright boxing kinematics!
                bp_a = env.scene["robot_A"].data.body_pos_w
                bp_b = env.scene["robot_B"].data.body_pos_w
                upz = oa[:, 983]
                m_up = active & (upz >= 0.70)
                if m_up.any():
                    diff_xy = bp_b[:, i_pelv, :2] - bp_a[:, i_pelv, :2]
                    dxy = diff_xy.norm(dim=-1).clamp_min(1e-5)
                    u_opp = diff_xy / dxy.unsqueeze(-1)
                    t_lat = torch.stack((-u_opp[:, 1], u_opp[:, 0]), dim=-1)
                    lw_lat = ((bp_a[:, i_lw, :2] - bp_a[:, i_pelv, :2]) * t_lat).sum(dim=-1).abs()
                    rw_lat = ((bp_a[:, i_rw, :2] - bp_a[:, i_pelv, :2]) * t_lat).sum(dim=-1).abs()
                    glat_sum += float((0.5 * (lw_lat + rw_lat))[m_up].sum().item())
                    glat_n += int(m_up.sum().item())

                if ha.sum() > 0:
                    p_core_b = 0.5 * (bp_b[:, i_pelv, :] + bp_b[:, i_torso, :])
                    d_core = torch.minimum(
                        (bp_a[:, i_lw, :] - p_core_b).norm(dim=-1),
                        (bp_a[:, i_rw, :] - p_core_b).norm(dim=-1),
                    )
                    hits_total += float(ha.sum().item())
                    hits_bullseye += float((ha * (d_core <= 0.30).float()).sum().item())

            ka = infos["robot_A"]["terminated"]
            kb = infos["robot_B"]["terminated"]
            for i in range(N):
                if not active[i]:
                    continue
                if ka[i] and not kb[i]:
                    outcome[i] = "ko_loss"; ko_t[i] = round(st * DT, 2); active[i] = False
                elif kb[i] and not ka[i]:
                    outcome[i] = "ko_win"; ko_t[i] = round(st * DT, 2); active[i] = False
                elif ka[i] and kb[i]:
                    outcome[i] = "draw"; ko_t[i] = round(st * DT, 2); active[i] = False
            if not active.any():
                break

    for i in range(N):
        if outcome[i] == "draw" and active[i]:
            if sa[i] > sb[i]: outcome[i] = "pts_win"
            elif sb[i] > sa[i]: outcome[i] = "pts_loss"

    shutil.rmtree(rt, ignore_errors=True)
    pins = eval_pins64(mod, opp_v2, opp_t32, device=device)["total64"]

    w = sum(1 for x in outcome if "win" in x)
    d = sum(1 for x in outcome if x == "draw")
    l = sum(1 for x in outcome if "loss" in x)
    kol = sum(1 for x in outcome if x == "ko_loss")
    post30_0hit_kol = sum(1 for i, x in enumerate(outcome) if x == "ko_loss" and ko_t[i] >= 30.2 and sb[i] == 0)

    res = {
        "name": args.name,
        "w64": w, "d64": d, "l64": l,
        "wr64": round(w / N, 4),
        "nl64": round((w + d) / N, 4),
        "kol64": kol,
        "post30_0hit_kol": post30_0hit_kol,
        "stand16": wdl_s(outcome[0:16]),
        "v14m16": wdl_s(outcome[16:32]),
        "v10n16": wdl_s(outcome[32:48]),
        "cr16": wdl_s(outcome[48:64]),
        "hits_stand_mean": round(float(sa[0:16].mean().item()), 1),
        "hits_v14m_mean": round(float(sa[16:32].mean().item()), 1),
        "hits_cr_mean": round(float(sa[48:64].mean().item()), 1),
        "glove_lat_m": round(glat_sum / max(glat_n, 1), 4),
        "bullseye_ratio": round(hits_bullseye / max(hits_total, 1.0), 4),
        "pins64_wr": pins["win_rate"],
        "pins64_nl": round((pins["win"] + pins["draw"]) / pins["n"], 4),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
