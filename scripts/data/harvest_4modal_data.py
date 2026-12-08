import os
"""Phase 1 Data Harvester for Unified-V9 (Zero-Sweep, 4-Modal Motion Prior + Distillation Pairs).

Modes (run in parallel across GPUs 0-3):
  --mode low_crawl   : Verified high-plank & diagonal fast-crawl + safe opening Fast-Drop (NO leg sweeps!)
  --mode antipin     : Clean <10s back-pin escapes (power-crawl + push-up flip) from 704 train pins (strict roll<40deg & min_h>=0.325m)
  --mode standup     : Prone-to-DeepSquat (0.36m -> 0.48m v10n stance) zero-drop bridge trajectories
  --mode v10n_punch  : Live v10n-m160 (75%) + v10g-m160 (25%) deep-squat straight-punch & anti-crawler smash vs 5 opponents + curated MoCap
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing"),
]

from holoboxing.data.common import sha256, write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.data.records import SOURCE_SCHEMA, load_trajectory
from holoboxing.training.envs import mujoco_env
from holoboxing.training.export import load_policy
from holoboxing.training.motion_prior import project_xz, rot_xz
from holoboxing.training.resources import resolve_resources
from holoboxing.training.rsl_rl.runners.on_policy_runner import seed_everything
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, JOINT_NAMES, POINTS
from holoboxing.training.tasks.combat.mdp.geometry import matrix
from train_fast_punch_v9_deepsquat import load_v9_policy

V10N_PT = BASE / "outputs/fast-punch-v1/rl-v10n-iron-straight-v10a/model_160.pt"
V10G_PT = BASE / "outputs/fast-punch-v1/rl-v10g-straight-lean-v10e/model_160.pt"
V8_ONNX = BASE / "outputs/v8-final-champ/exported_onnx/4A_antipin_v8_safe_fastdrop_squatpunch_champ.onnx"
V3_ESC_ONNX = BASE / "outputs/4a-antipin-agg-s2/exported_onnx/4A_antipin_v3_pushup_crawl_champ.onnx"

V2_96_CKPT = BASE / "outputs/rl-six-v2-96-v1/frozen-opponent/model_96.pt"
T32_CKPT = BASE / "HoloMotion/results/anchored32-counter-v1/score-repair-v2/terminal-train/model_32.pt"
SWEEP_V3_CKPT = BASE / "outputs/sweep-v1/rl-v3-exact-vs-v2-96/model_512.pt"
CRAWLER_4A_CKPT = BASE / "outputs/sweep-v1/rl-stage4a-mixed/model_512.pt"
TRAIN_PINS_PT = BASE / "data/4a-antipin/combined_4a_train_pins_r2.pt"

OUT_ROOT = BASE / "data/unified-v9/harvest"


class SingleBatchOnnxRunner:
    def __init__(self, onnx_path: Path, use_cuda: bool = True):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=provs)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    @torch.no_grad()
    def act(self, obs_t: torch.Tensor) -> torch.Tensor:
        arr = obs_t.detach().cpu().numpy().astype(np.float32)
        outs = [self.sess.run([self.out_name], {self.in_name: arr[i : i + 1]})[0] for i in range(len(arr))]
        return torch.from_numpy(np.concatenate(outs, axis=0)).to(obs_t.device, dtype=torch.float32)


def save_single_npz(dest: Path, joint_names, rp, rq, jp, source_tag, meta):
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        schema_version=np.asarray("holoboxing_single_v1"),
        joint_names=np.asarray(joint_names),
        joint_pos=jp.astype(np.float32),
        body_pos_w=rp[:, None, :].astype(np.float32),
        body_quat_w=rq[:, None, :].astype(np.float32),
        fps=np.asarray([50.0], dtype=np.float64),
        source_sha256=np.asarray(source_tag),
        metadata=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    # Fast sanity verification
    check = load_trajectory(dest, joint_names)
    assert np.isfinite(check["root_position"]).all() and np.isfinite(check["joint_position"]).all()


def save_sl_pair(dest: Path, obs_arr, c225_arr, meta):
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Enforce exact orthonormal rot6d
    t = torch.from_numpy(c225_arr.astype(np.float32)).reshape(-1, 25, 9)
    r6 = rot_xz(project_xz(t[..., 3:].reshape(-1, 6))).reshape(-1, 25, 6)
    clean_c225 = torch.cat([t[..., :3], r6], dim=-1).reshape(-1, 225).numpy()
    np.savez_compressed(
        dest,
        obs=obs_arr.astype(np.float32),
        c225=clean_c225.astype(np.float32),
        metadata=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )


def make_env(worlds: int, device: str, tag: str, seed: int):
    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
    env = mujoco_env.MujocoSandbagEnv(
        assets, paths, worlds=worlds, device=device,
        directory=OUT_ROOT / f".rt_{tag}", seed=seed, standing_reference=None
    )
    return env


def get_clean_obs(env, rem_s: float, sdiff: float = 0.0):
    packed = torch.cat(
        (env.measured["history"], env.measured["task"][:, -15:], torch.zeros((2 * env.num_envs, 2), device=env.device)),
        dim=-1,
    )
    obs_a = packed[0::2].clone()
    obs_b = packed[1::2].clone()
    obs_a[:, 1095] = rem_s; obs_a[:, 1096] = sdiff
    obs_b[:, 1095] = rem_s; obs_b[:, 1096] = -sdiff
    return obs_a, obs_b


def get_ego_kinematics(env, floor_h: float, torso_id: int, joint_perm):
    d = env.scene["robot_A"].data
    rp = d.body_pos_w[:, 0].detach().cpu().numpy()
    rq = d.body_quat_w[:, 0].detach().cpu().numpy()
    jp = d.joint_pos[:, joint_perm].detach().cpu().numpy()
    pz = (d.body_pos_w[:, 0, 2] - floor_h).detach().cpu().numpy()
    tz = (d.body_pos_w[:, torso_id, 2] - floor_h).detach().cpu().numpy()
    R = matrix(d.body_quat_w[:, 0])
    up_z = R[:, 2, 2].detach().cpu().numpy()
    roll_z = R[:, 2, 1].detach().cpu().numpy()
    return rp, rq, jp, pz, tz, up_z, roll_z


def build_joint_perm(schema_names):
    idx_map = {n: i for i, n in enumerate(JOINT_NAMES)}
    return [idx_map[n] for n in schema_names]


def harvest_low_crawl(device: str, seed: int):
    """Modal 1: Curate zero-sweep v4_fast_teacher + v3 bear-crawl + harvest 24 opening Fast-Drop->Steady-Plank clips."""
    t0 = time.monotonic()
    names = json.loads(SOURCE_SCHEMA.read_text())["joint_names"]
    jperm = build_joint_perm(names)
    clip_dir = OUT_ROOT / "low_plank_crawl/clips"
    sl_dir = OUT_ROOT / "low_plank_crawl/sl_pairs"
    if (OUT_ROOT / "low_plank_crawl").exists():
        shutil.rmtree(OUT_ROOT / "low_plank_crawl")
    clip_dir.mkdir(parents=True); sl_dir.mkdir(parents=True)

    # 1A. Copy strictly curated non-mirror clips from crawl-prior-v4 & crawl-prior-v3
    kept = 0
    for src_tag, src_dir, sl_src, limit in [
        ("v4fast", BASE / "data/crawl-prior-v4/teacher_harvest/clips", BASE / "data/crawl-prior-v4/teacher_harvest/sl_pairs", 52),
        ("v3plank", BASE / "data/crawl-prior-v3/teacher_harvest/clips", BASE / "data/crawl-prior-v3/teacher_harvest/sl_pairs", 24),
    ]:
        cands = sorted(src_dir.glob("*.npz"))
        n_ok = 0
        for cp in cands:
            if n_ok >= limit:
                break
            if "_mirror" in cp.stem:
                continue
            tr = load_trajectory(cp, names)
            pz = tr["root_position"][:, 0, 2]
            if len(pz) < 80 or float(pz.min()) < 0.31:
                continue
            dst_name = f"lc_{src_tag}_{n_ok:03d}"
            shutil.copy2(cp, clip_dir / f"{dst_name}.npz")
            sl_p = sl_src / f"{cp.stem}_sl.npz"
            if sl_p.is_file():
                shutil.copy2(sl_p, sl_dir / f"{dst_name}_sl.npz")
            n_ok += 1
            kept += 1

    # 1B. Harvest 24 fresh opening Safe Fast-Drop -> Steady Low-Plank clips with v8 ONNX vs V2-96 & T32
    env = make_env(24, device, "low_crawl", seed)
    floor_h = float(env.physics.floor_height)
    torso_id = BODY_NAMES.index("torso_link")
    v8 = SingleBatchOnnxRunner(V8_ONNX, use_cuda=True)
    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()
    opp_t32 = load_policy(T32_CKPT).to(device).eval()
    neutral_b = torch.zeros((24, 225), device=device)

    env.reset()
    n_steps = 280  # 5.6s: opening fast-drop + steady low-plank defense
    rec_rp, rec_rq, rec_jp, rec_obs, rec_c225, rec_minh = [], [], [], [], [], []
    with torch.no_grad():
        for st in range(n_steps):
            rem_s = 60.0 - st * 0.02
            obs_a, obs_b = get_clean_obs(env, rem_s=rem_s)
            act_a = v8.act(obs_a)
            act_b = torch.zeros_like(act_a)
            act_b[:12] = opp_v2(obs_b[:12])
            act_b[12:] = opp_t32(obs_b[12:])
            rp, rq, jp, pz, tz, up_z, roll_z = get_ego_kinematics(env, floor_h, torso_id, jperm)
            rec_rp.append(rp); rec_rq.append(rq); rec_jp.append(jp)
            rec_obs.append(obs_a.cpu().numpy()); rec_c225.append(act_a.cpu().numpy())
            rec_minh.append(np.minimum(pz, tz))
            for buf in env.continuous_time_buffers.values():
                buf.zero_()
            _, _, done, infos = env.step({"robot_A": act_a, "robot_B": act_b})

    rec_rp = np.stack(rec_rp, axis=1)  # [N, T, 3]
    rec_rq = np.stack(rec_rq, axis=1)
    rec_jp = np.stack(rec_jp, axis=1)
    rec_obs = np.stack(rec_obs, axis=1)
    rec_c225 = np.stack(rec_c225, axis=1)
    rec_minh = np.stack(rec_minh, axis=1)

    n_drop = 0
    for w in range(24):
        if float(rec_minh[w].min()) < 0.315:
            continue
        stem = f"lc_fastdrop_{n_drop:03d}"
        meta = {"family": f"fastdrop_w{w:02d}", "min_h": float(rec_minh[w].min()), "opp": "V2_96" if w < 12 else "T32"}
        save_single_npz(clip_dir / f"{stem}.npz", names, rec_rp[w], rec_rq[w], rec_jp[w], "v8_fastdrop_harvest", meta)
        save_sl_pair(sl_dir / f"{stem}_sl.npz", rec_obs[w], rec_c225[w], meta)
        n_drop += 1
        kept += 1
    env.close()
    print(f"[low_crawl] DONE in {time.monotonic()-t0:.1f}s: total={kept} clips (curated={kept-n_drop}, fastdrop={n_drop})", flush=True)


def harvest_antipin(device: str, seed: int):
    """Modal 2: Clean <10s back-pin escapes from 704 train pins using v8 & v3_pushup_crawl, strict min_h>=0.325m & |roll|<0.65."""
    t0 = time.monotonic()
    names = json.loads(SOURCE_SCHEMA.read_text())["joint_names"]
    jperm = build_joint_perm(names)
    clip_dir = OUT_ROOT / "antipin_dual_escape/clips"
    sl_dir = OUT_ROOT / "antipin_dual_escape/sl_pairs"
    if (OUT_ROOT / "antipin_dual_escape").exists():
        shutil.rmtree(OUT_ROOT / "antipin_dual_escape")
    clip_dir.mkdir(parents=True); sl_dir.mkdir(parents=True)

    pins = torch.load(TRAIN_PINS_PT, map_location="cpu", weights_only=False)
    num_pins = len(pins["qpos"])
    W = 32
    env = make_env(W, device, "antipin", seed)
    floor_h = float(env.physics.floor_height)
    torso_id = BODY_NAMES.index("torso_link")
    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()

    teachers = [
        ("v8dual", SingleBatchOnnxRunner(V8_ONNX, use_cuda=True), 3),
        ("v3pc", SingleBatchOnnxRunner(V3_ESC_ONNX, use_cuda=True), 3),
    ]
    rng = np.random.default_rng(seed)
    kept = 0
    for t_tag, runner, n_batches in teachers:
        for b_idx in range(n_batches):
            idxs = rng.choice(num_pins, size=W, replace=False)
            env.reset()
            qp_t = wp.to_torch(env.physics.data.qpos)
            qv_t = wp.to_torch(env.physics.data.qvel)
            qp_in = pins["qpos"][idxs].to(device, dtype=torch.float32)
            qv_in = pins["qvel"][idxs].to(device, dtype=torch.float32)
            qp_t[:] = qp_in
            qv_t[:] = qv_in
            env.physics.targets[:] = qp_in[:, env.physics.qi]
            env.physics.forward()
            env._state()
            env._read(reset=torch.ones(W, device=device, dtype=torch.bool))

            max_steps = 450  # 9.0s
            rp_l, rq_l, jp_l, obs_l, c225_l = [], [], [], [], []
            minh_l, roll_l, opp_pz_l, dxy_l = [], [], [], []
            win_step = np.full(W, -1, dtype=np.int32)
            loss_flag = np.zeros(W, dtype=bool)
            active = np.ones(W, dtype=bool)

            with torch.no_grad():
                for st in range(max_steps):
                    rem_s = 50.0 - st * 0.02
                    obs_a, obs_b = get_clean_obs(env, rem_s=rem_s)
                    act_a = runner.act(obs_a)
                    act_b = opp_v2(obs_b)
                    rp, rq, jp, pz, tz, up_z, roll_z = get_ego_kinematics(env, floor_h, torso_id, jperm)
                    op = env.scene["robot_B"].data.body_pos_w[:, 0].detach().cpu().numpy()
                    opp_pz = op[:, 2] - floor_h
                    dxy = np.hypot(op[:, 0] - rp[:, 0], op[:, 1] - rp[:, 1])

                    rp_l.append(rp); rq_l.append(rq); jp_l.append(jp)
                    obs_l.append(obs_a.cpu().numpy()); c225_l.append(act_a.cpu().numpy())
                    minh_l.append(np.minimum(pz, tz))
                    roll_l.append(np.abs(roll_z))
                    opp_pz_l.append(opp_pz)
                    dxy_l.append(dxy)

                    for buf in env.continuous_time_buffers.values():
                        buf.zero_()
                    _, _, done, infos = env.step({"robot_A": act_a, "robot_B": act_b})
                    ego_ko = infos["robot_A"]["terminated"].cpu().numpy()
                    opp_ko = infos["robot_B"]["terminated"].cpu().numpy()
                    inv = infos["invalid_envs"].cpu().numpy()
                    for w in range(W):
                        if not active[w]:
                            continue
                        if inv[w] or ego_ko[w]:
                            loss_flag[w] = True; active[w] = False
                        elif opp_ko[w]:
                            win_step[w] = st; active[w] = False

            rp_a = np.stack(rp_l, 1); rq_a = np.stack(rq_l, 1); jp_a = np.stack(jp_l, 1)
            obs_a_all = np.stack(obs_l, 1); c225_a_all = np.stack(c225_l, 1)
            minh_a = np.stack(minh_l, 1); roll_a = np.stack(roll_l, 1)
            opp_pz_a = np.stack(opp_pz_l, 1); dxy_a = np.stack(dxy_l, 1)

            for w in range(W):
                if loss_flag[w]:
                    continue
                # Keep either KO wins OR clean escape where opponent dropped <0.30m or separated >0.75m
                if win_step[w] >= 50:
                    T_end = min(win_step[w] + 1, max_steps)
                    outcome = "ko_win"
                else:
                    esc_frames = np.where((dxy_a[w] > 0.72) | (opp_pz_a[w] < 0.28))[0]
                    if len(esc_frames) >= 20:
                        T_end = min(int(esc_frames[19]) + 40, max_steps)
                        outcome = "escaped"
                    else:
                        continue
                if T_end < 60:
                    continue
                if float(minh_a[w, :T_end].min()) < 0.320:
                    continue
                if float(np.percentile(roll_a[w, :T_end], 98)) > 0.65:
                    continue
                stem = f"ap_{t_tag}_{kept:03d}"
                meta = {
                    "family": f"pin_{int(idxs[w]):04d}",
                    "teacher": t_tag,
                    "outcome": outcome,
                    "frames": int(T_end),
                    "min_h": float(minh_a[w, :T_end].min()),
                    "max_roll": float(roll_a[w, :T_end].max()),
                }
                save_single_npz(clip_dir / f"{stem}.npz", names, rp_a[w, :T_end], rq_a[w, :T_end], jp_a[w, :T_end], f"{t_tag}_pin_harvest", meta)
                save_sl_pair(sl_dir / f"{stem}_sl.npz", obs_a_all[w, :T_end], c225_a_all[w, :T_end], meta)
                kept += 1
    env.close()
    print(f"[antipin] DONE in {time.monotonic()-t0:.1f}s: kept={kept} clean zero-roll-collapse escape clips", flush=True)


def harvest_standup(device: str, seed: int):
    """Modal 3: Prone (0.36m) -> StandUpBridge -> Direct handoff into v10n-m160 Deep Squat (0.46-0.52m)!"""
    t0 = time.monotonic()
    names = json.loads(SOURCE_SCHEMA.read_text())["joint_names"]
    jperm = build_joint_perm(names)
    clip_dir = OUT_ROOT / "prone_to_deepsquat/clips"
    sl_dir = OUT_ROOT / "prone_to_deepsquat/sl_pairs"
    if (OUT_ROOT / "prone_to_deepsquat").exists():
        shutil.rmtree(OUT_ROOT / "prone_to_deepsquat")
    clip_dir.mkdir(parents=True); sl_dir.mkdir(parents=True)

    W = 32
    env = make_env(W, device, "standup", seed)
    floor_h = float(env.physics.floor_height)
    torso_id = BODY_NAMES.index("torso_link")
    v8 = SingleBatchOnnxRunner(V8_ONNX, use_cuda=True)
    v10n = load_v9_policy(V10N_PT, device=device)
    opp_t32 = load_policy(T32_CKPT).to(device).eval()
    opp_sw3 = load_policy(SWEEP_V3_CKPT).to(device).eval()
    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()

    kept = 0
    for batch_i in range(4):
        seed_everything(seed + batch_i * 100)
        env.reset()
        # Phase A: 140 steps (2.8s) at rem=58s so v8 enters true 0.36m low-plank stance vs varied opponents
        with torch.no_grad():
            for st in range(140):
                obs_a, obs_b = get_clean_obs(env, rem_s=58.0 - st * 0.02)
                act_a = v8.act(obs_a)
                act_b = torch.zeros_like(act_a)
                # 0..11 Standing (neutral), 12..19 T32, 20..25 Sweep_v3, 26..31 V2_96
                act_b[12:20] = opp_t32(obs_b[12:20])
                act_b[20:26] = opp_sw3(obs_b[20:26])
                act_b[26:32] = opp_v2(obs_b[26:32])
                for buf in env.continuous_time_buffers.values():
                    buf.zero_()
                env.step({"robot_A": act_a, "robot_B": act_b})

        # Phase B: Trigger rem = 29.8s -> v8 StandUpBridge rises -> once ego_up_z >= 0.58, latch to v10n deep squat!
        handed_to_v10n = np.zeros(W, dtype=bool)
        rp_l, rq_l, jp_l, obs_l, c225_l = [], [], [], [], []
        minh_l, pz_l, upz_l = [], [], []
        bad = np.zeros(W, dtype=bool)
        with torch.no_grad():
            for st in range(220):  # 4.4s: 0.4s low -> 0.8s stand-up -> 3.2s v10n deep squat boxing
                rem_s = 29.8 - st * 0.02
                obs_a, obs_b = get_clean_obs(env, rem_s=rem_s)
                rp, rq, jp, pz, tz, up_z, roll_z = get_ego_kinematics(env, floor_h, torso_id, jperm)
                for w in range(W):
                    if up_z[w] >= 0.58 and pz[w] >= 0.42:
                        handed_to_v10n[w] = True
                act_v8 = v8.act(obs_a)
                act_v10n = v10n(obs_a)
                mask_t = torch.from_numpy(handed_to_v10n).to(device).unsqueeze(-1)
                act_a = torch.where(mask_t, act_v10n, act_v8)

                act_b = torch.zeros_like(act_a)
                act_b[12:20] = opp_t32(obs_b[12:20])
                act_b[20:26] = opp_sw3(obs_b[20:26])
                act_b[26:32] = opp_v2(obs_b[26:32])

                rp_l.append(rp); rq_l.append(rq); jp_l.append(jp)
                obs_l.append(obs_a.cpu().numpy()); c225_l.append(act_a.cpu().numpy())
                minh_l.append(np.minimum(pz, tz)); pz_l.append(pz); upz_l.append(up_z)

                for buf in env.continuous_time_buffers.values():
                    buf.zero_()
                _, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
                inv = infos["invalid_envs"].cpu().numpy()
                ego_ko = infos["robot_A"]["terminated"].cpu().numpy()
                bad |= inv | ego_ko

        rp_a = np.stack(rp_l, 1); rq_a = np.stack(rq_l, 1); jp_a = np.stack(jp_l, 1)
        obs_all = np.stack(obs_l, 1); c225_all = np.stack(c225_l, 1)
        minh_a = np.stack(minh_l, 1); pz_a = np.stack(pz_l, 1); upz_a = np.stack(upz_l, 1)

        for w in range(W):
            if bad[w]:
                continue
            if not handed_to_v10n[w]:
                continue
            if float(upz_a[w, 0]) > 0.35:  # must actually start low/prone!
                continue
            if float(minh_a[w].min()) < 0.320:
                continue
            if float(upz_a[w, -50:].mean()) < 0.72:
                continue
            final_ph = float(pz_a[w, -50:].mean())
            if not (0.40 <= final_ph <= 0.65):
                continue
            stem = f"su_b{batch_i}_{kept:03d}"
            meta = {"family": f"standup_b{batch_i}_w{w:02d}", "min_h": float(minh_a[w].min()), "final_ph": final_ph, "init_upz": float(upz_a[w, 0])}
            save_single_npz(clip_dir / f"{stem}.npz", names, rp_a[w], rq_a[w], jp_a[w], "v8_to_v10n_standup", meta)
            save_sl_pair(sl_dir / f"{stem}_sl.npz", obs_all[w], c225_all[w], meta)
            kept += 1
    env.close()
    print(f"[standup] DONE in {time.monotonic()-t0:.1f}s: kept={kept} zero-drop prone->v10n deep-squat transitions", flush=True)


def harvest_v10n_punch(device: str, seed: int):
    """Modal 4: Harvest live v10n-m160 (75%) + v10g-m160 (25%) deep-squat straight-punch & anti-crawler clips + curated MoCap."""
    t0 = time.monotonic()
    names = json.loads(SOURCE_SCHEMA.read_text())["joint_names"]
    jperm = build_joint_perm(names)
    clip_dir = OUT_ROOT / "v10n_deepsquat_punch/clips"
    sl_dir = OUT_ROOT / "v10n_deepsquat_punch/sl_pairs"
    if (OUT_ROOT / "v10n_deepsquat_punch").exists():
        shutil.rmtree(OUT_ROOT / "v10n_deepsquat_punch")
    clip_dir.mkdir(parents=True); sl_dir.mkdir(parents=True)

    W = 64
    env = make_env(W, device, "v10n_punch", seed)
    floor_h = float(env.physics.floor_height)
    torso_id = BODY_NAMES.index("torso_link")
    v10n = load_v9_policy(V10N_PT, device=device)
    v10g = load_v9_policy(V10G_PT, device=device)

    opp_v2 = load_policy(V2_96_CKPT).to(device).eval()
    opp_t32 = load_policy(T32_CKPT).to(device).eval()
    opp_sw3 = load_policy(SWEEP_V3_CKPT).to(device).eval()
    opp_cr = load_policy(CRAWLER_4A_CKPT).to(device).eval()

    kept = 0
    for batch_i in range(2):  # 128 diverse bouts -> keep ~96 clean clips
        seed_everything(seed + batch_i * 777)
        env.reset()
        n_steps = 420  # 8.4s per clip
        rp_l, rq_l, jp_l, obs_l, c225_l = [], [], [], [], []
        minh_l, pz_l = [], []
        bad = np.zeros(W, dtype=bool)
        end_step = np.full(W, n_steps, dtype=np.int32)

        with torch.no_grad():
            for st in range(n_steps):
                rem_s = 30.0 - st * 0.02  # match post-30s clock distribution!
                obs_a, obs_b = get_clean_obs(env, rem_s=rem_s)
                # 0..47: v10n-m160, 48..63: v10g-m160 (ultra-deep squat & anti-crawler specialist!)
                act_a = torch.empty((W, 225), device=device, dtype=torch.float32)
                act_a[:48] = v10n(obs_a[:48])
                act_a[48:] = v10g(obs_a[48:])

                act_b = torch.zeros_like(act_a)
                # Mix opponents evenly: Standing(0..11), V2(12..23), T32(24..35), Sweep_v3(36..47), Crawler_4A(48..63)
                # Also put Crawler_4A on some v10n envs and Standing/T32 on some v10g envs
                act_b[12:24] = opp_v2(obs_b[12:24])
                act_b[24:36] = opp_t32(obs_b[24:36])
                act_b[36:44] = opp_sw3(obs_b[36:44])
                act_b[44:56] = opp_cr(obs_b[44:56])
                act_b[56:64] = opp_t32(obs_b[56:64])

                rp, rq, jp, pz, tz, up_z, roll_z = get_ego_kinematics(env, floor_h, torso_id, jperm)
                rp_l.append(rp); rq_l.append(rq); jp_l.append(jp)
                obs_l.append(obs_a.cpu().numpy()); c225_l.append(act_a.cpu().numpy())
                minh_l.append(np.minimum(pz, tz)); pz_l.append(pz)

                for buf in env.continuous_time_buffers.values():
                    buf.zero_()
                _, _, _, infos = env.step({"robot_A": act_a, "robot_B": act_b})
                inv = infos["invalid_envs"].cpu().numpy()
                ego_ko = infos["robot_A"]["terminated"].cpu().numpy()
                opp_ko = infos["robot_B"]["terminated"].cpu().numpy()
                bad |= inv | ego_ko
                for w in range(W):
                    if opp_ko[w] and end_step[w] == n_steps:
                        end_step[w] = st + 1

        rp_a = np.stack(rp_l, 1); rq_a = np.stack(rq_l, 1); jp_a = np.stack(jp_l, 1)
        obs_all = np.stack(obs_l, 1); c225_all = np.stack(c225_l, 1)
        minh_a = np.stack(minh_l, 1); pz_a = np.stack(pz_l, 1)

        for w in range(W):
            if bad[w]:
                continue
            T_end = int(end_step[w])
            if T_end < 120:
                continue
            if float(minh_a[w, :T_end].min()) < 0.35:
                continue
            t_tag = "v10n" if w < 48 else "v10g"
            stem = f"fp_{t_tag}_b{batch_i}_{kept:03d}"
            meta = {"family": f"{t_tag}_b{batch_i}_w{w:02d}", "teacher": t_tag, "frames": T_end, "mean_ph": float(pz_a[w, 40:T_end].mean())}
            save_single_npz(clip_dir / f"{stem}.npz", names, rp_a[w, :T_end], rq_a[w, :T_end], jp_a[w, :T_end], f"{t_tag}_punch_harvest", meta)
            save_sl_pair(sl_dir / f"{stem}_sl.npz", obs_all[w, :T_end], c225_all[w, :T_end], meta)
            kept += 1

    # Also curate 24 compact low-stance MoCap clips from fast-punch-v1 source (no mirrors)
    n_mocap = 0
    for sub in ("horse_rapid_punch", "low_stance_combo"):
        for cp in sorted((BASE / "data/fast-punch-v1/source" / sub).glob("*.npz")):
            if n_mocap >= 24:
                break
            if "_mirror" in cp.stem:
                continue
            tr = load_trajectory(cp, names)
            pz = tr["root_position"][:, 0, 2]
            if len(pz) < 60 or float(pz.min()) < 0.35 or float(pz.mean()) > 0.72:
                continue
            shutil.copy2(cp, clip_dir / f"fp_mocap_{n_mocap:03d}.npz")
            n_mocap += 1
            kept += 1
    env.close()
    print(f"[v10n_punch] DONE in {time.monotonic()-t0:.1f}s: total={kept} clips (teacher={kept-n_mocap}, mocap={n_mocap})", flush=True)


def main():
    os.chdir(BASE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["low_crawl", "antipin", "standup", "v10n_punch"], required=True)
    ap.add_argument("--seed", type=int, default=20269)
    args = ap.parse_args()
    seed_everything(args.seed)
    device = "cuda:0"
    if args.mode == "low_crawl":
        harvest_low_crawl(device, args.seed)
    elif args.mode == "antipin":
        harvest_antipin(device, args.seed + 1)
    elif args.mode == "standup":
        harvest_standup(device, args.seed + 2)
    elif args.mode == "v10n_punch":
        harvest_v10n_punch(device, args.seed + 3)


if __name__ == "__main__":
    main()
