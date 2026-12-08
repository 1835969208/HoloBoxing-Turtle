"""Phase 2: Frozen Unified 32D Decoder + 3-Head Supervised / DAgger Distillation Warm-Start.

Modes:
  --mode fit_norm   : Compute shared 1095D normalizer across all 4 harvested SL datasets.
  --mode train_h1   : SL warm-start Head 1 (zero-sweep low-plank / fast-drop / crawl).
  --mode train_h2   : SL warm-start Head 2 (dual back-pin escape + emergency self-righting).
  --mode train_h3   : SL + v10n weight init + online DAgger distillation for Head 3 (prone->deepsquat + v10n straight-punch).
  --mode merge_eval : Merge all 3 heads into unified_sl_merged.pt and run 0-RL closed-loop smoke evaluation!
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing"),
]

from gate_geometry import compute_blindspot_free_gates
from holoboxing.data.common import write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import load_prior
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT
from train_fast_punch_v5_alternating import extract_v5_features
from train_fast_punch_v9_deepsquat import load_v9_policy
from unified_policy import UnifiedV9Policy, load_g1_neutral, load_unified_policy, make_boxing_env, save_unified_policy

SL_DIR = BASE / "data/unified-v9/harvest"
PRIOR_PT = BASE / "outputs/unified-v9/prior/best.pt"
OUT_DIR = BASE / "outputs/unified-v9/phase2_sl"
V10N_PT = BASE / "outputs/fast-punch-v1/rl-v10n-iron-straight-v10a/model_160.pt"
V10G_PT = BASE / "outputs/fast-punch-v1/rl-v10g-straight-lean-v10e/model_160.pt"
CRAWLER_4A_PT = BASE / "outputs/sweep-v1/rl-stage4a-mixed/model_512.pt"
V2C_PT = BASE / "outputs/fast-punch-v1/rl-v2c-full-roster/model_512.pt"


def load_sl_modal(modal_name: str, max_samples: int = 250000):
    d = SL_DIR / modal_name / "sl_pairs"
    files = sorted(d.glob("*.npz"))
    assert files, f"No SL .npz files in {d}"
    obs_list, act_list = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        o = torch.from_numpy(np.asarray(z["obs"], dtype=np.float32))
        a = torch.from_numpy(np.asarray(z["c225"], dtype=np.float32))
        if o.ndim == 2 and o.shape[1] == 1097 and a.shape[1] == 225 and len(o) == len(a):
            obs_list.append(o)
            act_list.append(a)
    obs = torch.cat(obs_list, dim=0)
    act = torch.cat(act_list, dim=0)
    if len(obs) > max_samples:
        idx = torch.randperm(len(obs))[:max_samples]
        obs, act = obs[idx], act[idx]
    return obs, act


def c225_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.reshape(-1, 5, 5, 9)
    t = target.reshape(-1, 5, 5, 9)
    # Weight pelvis + wrists 1.5x, ankles 1.0x
    w_pt = torch.tensor([1.5, 1.5, 1.5, 1.0, 1.0], device=pred.device).view(1, 1, 5, 1)
    pos_err = ((p[..., :3] - t[..., :3]) ** 2 * w_pt).mean()
    rot_err = ((p[..., 3:] - t[..., 3:]) ** 2 * w_pt).mean()
    return 10.0 * pos_err + 1.0 * rot_err


def fit_norm():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    obs_all = []
    for m in ("low_plank_crawl", "antipin_dual_escape", "prone_to_deepsquat", "v10n_deepsquat_punch"):
        o, _ = load_sl_modal(m, max_samples=60000)
        obs_all.append(o[:, :1095])
        print(f"[fit_norm] {m}: {len(o)} samples", flush=True)
    x = torch.cat(obs_all, dim=0)
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp_min(1e-3)
    inv_std = 1.0 / std
    torch.save({"obs_mean": mean, "obs_inv_std": inv_std, "n_samples": len(x)}, OUT_DIR / "norm_1095.pt")
    print(f"[fit_norm] Saved norm_1095.pt from {len(x)} samples (std min={std.min():.4f}, max={std.max():.2f})", flush=True)


def make_base_policy(device: str) -> UnifiedV9Policy:
    prior, _ = load_prior(PRIOR_PT, device=device, frozen=True)
    neutral = load_g1_neutral(device=device)
    nm = torch.load(OUT_DIR / "norm_1095.pt", map_location=device, weights_only=False)
    pol = UnifiedV9Policy(
        decoder=prior.decoder,
        neutral_ref=neutral,
        obs_mean=nm["obs_mean"],
        obs_inv_std=nm["obs_inv_std"],
    ).to(device)
    return pol, prior


def train_head1(device: str, epochs: int = 35, batch_size: int = 1024, lr: float = 1e-3):
    seed_everything(20261)
    pol, prior = make_base_policy(device)
    obs, act = load_sl_modal("low_plank_crawl", max_samples=220000)
    N = len(obs)
    print(f"[train_h1] {N} samples, epochs={epochs}", flush=True)

    # Pre-encode latent targets in chunks
    z_tgt = torch.empty((N, 32), dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, N, 4096):
            z_tgt[i : i + 4096] = prior.encode(act[i : i + 4096].to(device)).cpu()

    opt = torch.optim.AdamW(pol.h1_net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    obs_g, act_g, z_g = obs.to(device), act.to(device), z_tgt.to(device)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, device=device)
        tot_loss, tot_pos, steps = 0.0, 0.0, 0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ob, ac, zt = obs_g[idx], act_g[idx], z_g[idx]
            raw = pol.h1_net(pol.normalize_obs(ob))
            y_out, y_dec = pol.compose_head1_from_raw(raw)
            z_pred = raw[:, :32] * torch.rsqrt((raw[:, :32] ** 2).sum(dim=-1, keepdim=True) + 1e-12)
            l_lat = (1.0 - (z_pred * zt).sum(dim=-1)).mean()
            l_dec = c225_loss(y_dec, ac)
            l_out = c225_loss(y_out, ac)
            l_reg = 0.015 * (torch.tanh(raw[:, 32:122]) ** 2).mean()
            loss = l_out + 0.5 * l_dec + 0.4 * l_lat + l_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.h1_net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                pos_cm = 100.0 * (y_out - ac).reshape(-1, 25, 9)[..., :3].norm(dim=-1).mean().item()
            tot_loss += loss.item()
            tot_pos += pos_cm
            steps += 1
        sched.step()
        if ep in (1, 10, 20, epochs):
            print(f"[train_h1] ep={ep:02d}/{epochs} loss={tot_loss/steps:.4f} pos_err={tot_pos/steps:.2f}cm", flush=True)

    torch.save({"h1_net": pol.h1_net.state_dict(), "pos_err_cm": tot_pos / steps}, OUT_DIR / "head1_sl.pt")
    print("[train_h1] Saved head1_sl.pt", flush=True)


def train_head2(device: str, epochs: int = 40, batch_size: int = 1024, lr: float = 1e-3):
    seed_everything(20262)
    pol, prior = make_base_policy(device)
    o_ap, a_ap = load_sl_modal("antipin_dual_escape", max_samples=220000)
    o_su, a_su = load_sl_modal("prone_to_deepsquat", max_samples=35000)
    obs = torch.cat([o_ap, o_su], dim=0)
    act = torch.cat([a_ap, a_su], dim=0)
    N = len(obs)
    print(f"[train_h2] {N} samples (antipin={len(o_ap)}, standup_aux={len(o_su)}), epochs={epochs}", flush=True)

    z_tgt = torch.empty((N, 32), dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, N, 4096):
            z_tgt[i : i + 4096] = prior.encode(act[i : i + 4096].to(device)).cpu()

    opt = torch.optim.AdamW(pol.h2_net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    obs_g, act_g, z_g = obs.to(device), act.to(device), z_tgt.to(device)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, device=device)
        tot_loss, tot_pos, steps = 0.0, 0.0, 0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ob, ac, zt = obs_g[idx], act_g[idx], z_g[idx]
            raw = pol.h2_net(pol.normalize_obs(ob))
            y_out, y_dec = pol.compose_head2_from_raw(raw)
            z_pred = raw[:, :32] * torch.rsqrt((raw[:, :32] ** 2).sum(dim=-1, keepdim=True) + 1e-12)
            l_lat = (1.0 - (z_pred * zt).sum(dim=-1)).mean()
            l_out = c225_loss(y_out, ac)
            l_dec = c225_loss(y_dec, ac)
            l_reg = 0.008 * (torch.tanh(raw[:, 32:122]) ** 2).mean()
            loss = l_out + 0.35 * l_dec + 0.35 * l_lat + l_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.h2_net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                pos_cm = 100.0 * (y_out - ac).reshape(-1, 25, 9)[..., :3].norm(dim=-1).mean().item()
            tot_loss += loss.item()
            tot_pos += pos_cm
            steps += 1
        sched.step()
        if ep in (1, 10, 20, 30, epochs):
            print(f"[train_h2] ep={ep:02d}/{epochs} loss={tot_loss/steps:.4f} pos_err={tot_pos/steps:.2f}cm", flush=True)

    torch.save({"h2_net": pol.h2_net.state_dict(), "pos_err_cm": tot_pos / steps}, OUT_DIR / "head2_sl.pt")
    print("[train_h2] Saved head2_sl.pt", flush=True)


def train_head3(device: str, epochs: int = 32, dagger_rounds: int = 2, batch_size: int = 1024, lr: float = 8e-4):
    seed_everything(20263)
    pol, prior = make_base_policy(device)

    # 1) Warm-start h3_punch_net directly from v10n-m160!
    v10n = load_v9_policy(V10N_PT, device=device)
    v10g = load_v9_policy(V10G_PT, device=device)
    pol.h3_punch_net.load_state_dict(v10n.actor_net.state_dict())
    print("[train_h3] Warm-started h3_punch_net directly from v10n-m160!", flush=True)

    o_su, a_su = load_sl_modal("prone_to_deepsquat", max_samples=140000)
    o_pn, a_pn = load_sl_modal("v10n_deepsquat_punch", max_samples=160000)
    obs = torch.cat([o_su, o_pn], dim=0)
    act = torch.cat([a_su, a_pn], dim=0)
    print(f"[train_h3] Offline SL: {len(obs)} samples (standup={len(o_su)}, punch={len(o_pn)})", flush=True)

    # Stage A: Fit h3_net (latent + rise) + gentle co-adaptation of h3_punch_net on combined offline buffer
    def run_sl_epochs(obs_buf, act_buf, n_ep, lr_h3, lr_punch, tag):
        N = len(obs_buf)
        z_tgt = torch.empty((N, 32), dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, N, 4096):
                z_tgt[i : i + 4096] = prior.encode(act_buf[i : i + 4096].to(device)).cpu()
        opt = torch.optim.AdamW(
            [
                {"params": pol.h3_net.parameters(), "lr": lr_h3},
                {"params": pol.h3_punch_net.parameters(), "lr": lr_punch},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr_h3 * 0.08)
        obs_g, act_g, z_g = obs_buf.to(device), act_buf.to(device), z_tgt.to(device)
        for ep in range(1, n_ep + 1):
            perm = torch.randperm(N, device=device)
            tot_loss, tot_pos, steps = 0.0, 0.0, 0
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                ob, ac, zt = obs_g[idx], act_g[idx], z_g[idx]
                gates = compute_blindspot_free_gates(ob)
                info = extract_v5_features(ob)
                raw_h3 = pol.h3_net(pol.normalize_obs(ob))
                raw_p = pol.h3_punch_net(info["feat"])
                y_out, y_dec, g_sq = pol.compose_head3_from_raw(ob, raw_h3, raw_p, gates, info)
                z_pred = raw_h3[:, :32] * torch.rsqrt((raw_h3[:, :32] ** 2).sum(dim=-1, keepdim=True) + 1e-12)
                l_lat = (1.0 - (z_pred * zt).sum(dim=-1)).mean()
                l_out = c225_loss(y_out, ac)
                l_dec = c225_loss(y_dec, ac)
                l_reg = 0.01 * (torch.tanh(raw_h3[:, 32:122]) ** 2).mean()
                loss = l_out + 0.30 * l_dec + 0.30 * l_lat + l_reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(pol.h3_net.parameters()) + list(pol.h3_punch_net.parameters()), 2.0)
                opt.step()
                with torch.no_grad():
                    pos_cm = 100.0 * (y_out - ac).reshape(-1, 25, 9)[..., :3].norm(dim=-1).mean().item()
                tot_loss += loss.item()
                tot_pos += pos_cm
                steps += 1
            sched.step()
            if ep in (1, max(1, n_ep // 2), n_ep):
                print(f"[train_h3:{tag}] ep={ep:02d}/{n_ep} loss={tot_loss/steps:.4f} pos_err={tot_pos/steps:.2f}cm", flush=True)
        return tot_pos / steps

    pos_err = run_sl_epochs(obs, act, epochs, lr_h3=lr, lr_punch=lr * 0.25, tag="offline")

    # Stage B: Online DAgger rounds starting from real prone low-plank AND deep-squat encounters!
    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    env, neutral = make_boxing_env(32, 380, OUT_DIR / ".rt_h3_dag", seed=20263, device=device)
    i_pelv = BODY_NAMES.index("pelvis")
    i_torso = BODY_NAMES.index("torso_link")

    for rd in range(1, dagger_rounds + 1):
        pol.eval()
        obs_dict = env.reset()
        new_obs, new_act = [], []
        falls = 0
        with torch.no_grad():
            for st in range(360):
                obs_a = obs_dict["robot_A"]["task_policy"]
                obs_b = obs_dict["robot_B"]["task_policy"]

                # First 100 steps for envs 0..15: drop into prone low-plank; envs 16..31: start upright boxing
                if st < 100:
                    act_a = pol.forward_head(obs_a, 3)
                    act_a[:16] = opp_cr(obs_a[:16])
                else:
                    act_a = pol.forward_head(obs_a, 3)
                    # Teacher query: if pelvis < 0.42m use rise-blend(neutral, v10n); else v10n (or v10g vs crawler)
                    gates = compute_blindspot_free_gates(obs_a)
                    t_v10n = v10n(obs_a)
                    t_v10g = v10g(obs_a)
                    # Use v10g when opponent is low crawler (envs 24..31 or opp_pelv_h < 0.45)
                    is_opp_low = (gates["opp_pelv_above_ank_z"] < 0.45).float()
                    t_box = (1.0 - is_opp_low) * t_v10n + is_opp_low * t_v10g
                    rise_w = ((0.44 - gates["ego_pelv_h"]) / 0.10).clamp(0.0, 1.0)
                    t_c225 = (1.0 - 0.65 * rise_w) * t_box + (0.65 * rise_w) * neutral.expand(32, -1)
                    if st % 2 == 0:
                        new_obs.append(obs_a.cpu())
                        new_act.append(t_c225.cpu())

                act_b = neutral.expand(32, -1).clone()
                act_b[8:16] = opp_v2(obs_b[8:16])
                act_b[16:24] = opp_v2(obs_b[16:24])
                act_b[24:32] = opp_cr(obs_b[24:32])
                obs_dict, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
                if st >= 100 and infos["robot_A"]["terminated"].any():
                    falls += int(infos["robot_A"]["terminated"].sum().item())

        dag_o = torch.cat(new_obs, dim=0)
        dag_a = torch.cat(new_act, dim=0)
        print(f"[train_h3:DAgger r{rd}] collected={len(dag_o)}, fall_steps={falls}, end_ph={(env.scene['robot_A'].data.body_pos_w[:, i_pelv, 2] - float(env.physics.floor_height)).mean():.3f}m", flush=True)
        obs = torch.cat([obs, dag_o], dim=0)
        act = torch.cat([act, dag_a], dim=0)
        pol.train()
        pos_err = run_sl_epochs(obs, act, 10, lr_h3=lr * 0.4, lr_punch=lr * 0.15, tag=f"dagger_r{rd}")

    torch.save(
        {
            "h3_net": pol.h3_net.state_dict(),
            "h3_punch_net": pol.h3_punch_net.state_dict(),
            "pos_err_cm": pos_err,
        },
        OUT_DIR / "head3_sl.pt",
    )
    print("[train_h3] Saved head3_sl.pt", flush=True)


def merge_and_eval(device: str):
    pol, _ = make_base_policy(device)
    h1 = torch.load(OUT_DIR / "head1_sl.pt", map_location=device, weights_only=False)
    h2 = torch.load(OUT_DIR / "head2_sl.pt", map_location=device, weights_only=False)
    h3 = torch.load(OUT_DIR / "head3_sl.pt", map_location=device, weights_only=False)
    pol.h1_net.load_state_dict(h1["h1_net"])
    pol.h2_net.load_state_dict(h2["h2_net"])
    pol.h3_net.load_state_dict(h3["h3_net"])
    pol.h3_punch_net.load_state_dict(h3["h3_punch_net"])
    pol.eval()

    merged_path = OUT_DIR / "unified_sl_merged.pt"
    save_unified_policy(
        merged_path,
        pol,
        PRIOR_PT,
        meta={
            "stage": "phase2_sl_merged",
            "h1_pos_err_cm": h1["pos_err_cm"],
            "h2_pos_err_cm": h2["pos_err_cm"],
            "h3_pos_err_cm": h3["pos_err_cm"],
        },
    )

    # Quick 0-RL closed-loop smoke test across 16 envs (0->45s compressed: check drop + stand-up at t=30s!)
    opp_v2 = load_policy(V2C_PT).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_PT).to(device).eval()
    env, neutral = make_boxing_env(16, 3000, OUT_DIR / ".rt_merge_eval", seed=20269, device=device)
    obs_dict = env.reset()
    i_pelv = BODY_NAMES.index("pelvis")
    floor_h = float(env.physics.floor_height)
    ph_pre, ph_post = [], []
    falls = 0
    with torch.no_grad():
        for st in range(600):
            obs_a = obs_dict["robot_A"]["task_policy"].clone()
            obs_b = obs_dict["robot_B"]["task_policy"]
            obs_a[:, 1095] = 45.0 if st < 300 else 20.0
            act_a = pol(obs_a)
            act_b = neutral.expand(16, -1).clone()
            act_b[6:12] = opp_v2(obs_b[6:12])
            act_b[12:16] = opp_cr(obs_b[12:16])
            obs_dict, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
            ph = env.scene["robot_A"].data.body_pos_w[:, i_pelv, 2] - floor_h
            if infos["robot_A"]["terminated"].any():
                falls += int(infos["robot_A"]["terminated"].sum().item())
            if st == 299:
                ph_pre = ph.cpu().tolist()
            if st == 599:
                ph_post = ph.cpu().tolist()

    rep = {
        "merged_ckpt": str(merged_path),
        "h1_pos_err_cm": round(float(h1["pos_err_cm"]), 3),
        "h2_pos_err_cm": round(float(h2["pos_err_cm"]), 3),
        "h3_pos_err_cm": round(float(h3["pos_err_cm"]), 3),
        "smoke_0rl_pre30s_pelvis_h_mean": round(float(np.mean(ph_pre)), 4),
        "smoke_0rl_post30s_pelvis_h_mean": round(float(np.mean(ph_post)), 4),
        "smoke_0rl_ko_terms": falls,
    }
    write_json(OUT_DIR / "phase2_sl_report.json", rep)
    print("\n=== PHASE 2 SL MERGED REPORT ===", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fit_norm", "train_h1", "train_h2", "train_h3", "merge_eval"], required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mode == "fit_norm":
        fit_norm()
    elif args.mode == "train_h1":
        train_head1(device)
    elif args.mode == "train_h2":
        train_head2(device)
    elif args.mode == "train_h3":
        train_head3(device)
    elif args.mode == "merge_eval":
        merge_and_eval(device)


if __name__ == "__main__":
    main()
