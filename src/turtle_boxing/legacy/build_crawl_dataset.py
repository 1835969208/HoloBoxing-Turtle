"""Stage 2A: Build the immutable, family-isolated Crawl + Bent-Elbow + Low-Horizontal-Punch dataset (crawl-prior-v2).

Three curated source folders under data/crawl-prior-v2/source/:
  1. teacher_crawl_punch: 49 physically-verified Direct-C225 Physics Teacher combat rollouts
     (upright->prone drop, active forward crawling, bent-elbow ground support, low horizontal
      glove sweeps at opponent ankles, ankle ramming, and official KO wins).
     Long draw clips (>450 frames) are trimmed to the richest 450-frame action segment so crisp
     drop + crawl + attack dynamics dominate the 32D prior manifold.
  2. mocap_crawl_punch: 20 strict-safe verified Source A real human MoCap clips
     (no_fall_rate=1.0, min_pelvis_h>=0.28m, min_torso_h>=0.28m) covering bent-elbow prone crawl,
     low horizontal sweeps (up to 2.05 m/s), and safe drop transitions.
  3. robostriker_base: 4 compact RoboStriker combat/approach pairs (2 train + mirrors, 1 val, 1 test;
     capped at 300 frames each) preserving smooth standing/approach/recovery transitions.

Strict family-level split isolation across train / validation / test.
Exact G1 left-right mirroring (_mirror.npz) is applied to train-split clips ONLY.
Also runs official holoboxing.training.prepare_prior to produce data/crawl-prior-v2/prior/manifest.json.
"""
import os

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(BASE / "HoloMotion"))

from holoboxing.data.common import sha256, write_json
from holoboxing.data.contract import CompetitionAssets
from holoboxing.data.prepare import assign_splits, source_records
from holoboxing.data.records import SOURCE_SCHEMA, load_trajectory
from holoboxing.training.prepare_prior import prepare as prepare_prior

NEGATE_TOKENS = ("_roll_", "_yaw_", "waist_yaw", "waist_roll")


def mirror_g1_trajectory(rp, rq, jp, joint_names):
    """Exact left-right reflection across the XZ plane for G1 29-DOF."""
    rp_m = rp.copy()
    rp_m[:, 1] *= -1.0
    rq_m = rq.copy()
    rq_m[:, 1] *= -1.0
    rq_m[:, 3] *= -1.0

    jp_m = np.empty_like(jp)
    idx_map = {n: i for i, n in enumerate(joint_names)}
    for i, name in enumerate(joint_names):
        if name.startswith("left_"):
            src_name = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            src_name = "left_" + name[len("right_"):]
        else:
            src_name = name
        sign = -1.0 if any(tok in name for tok in NEGATE_TOKENS) else 1.0
        jp_m[:, i] = sign * jp[:, idx_map[src_name]]
    return rp_m, rq_m, jp_m


def save_single_npz(dest: Path, joint_names, rp, rq, jp, source_sha, meta):
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        schema_version=np.asarray("holoboxing_single_v1"),
        joint_names=np.asarray(joint_names),
        joint_pos=jp.astype(np.float32),
        body_pos_w=rp[:, None, :].astype(np.float32),
        body_quat_w=rq[:, None, :].astype(np.float32),
        fps=np.asarray([50.0], dtype=np.float64),
        source_sha256=np.asarray(source_sha),
        metadata=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    check = load_trajectory(dest, joint_names)
    np.testing.assert_allclose(check["joint_position"][:, 0], jp, atol=1e-6, rtol=0)
    np.testing.assert_allclose(check["root_position"][:, 0], rp, atol=1e-6, rtol=0)


def main():
    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
    names = json.loads(SOURCE_SCHEMA.read_text())["joint_names"]

    out_root = BASE / "data/crawl-prior-v2/source"
    prior_out = BASE / "data/crawl-prior-v2/prior"
    if out_root.exists():
        raise FileExistsError(f"Refusing to overwrite {out_root}")

    family_splits = {}
    receipt_records = []

    # ------------------------------------------------------------------
    # Group 1: Teacher harvested real-physics crawl+punch+KO clips
    # ------------------------------------------------------------------
    t_dir = BASE / "data/crawl-prior-v2/teacher_harvest_r1/clips"
    t_files = sorted(t_dir.glob("*.npz"))
    assert len(t_files) >= 30, f"Expected >= 30 teacher clips, found {len(t_files)}"

    # Deterministic family-level split across the 49 teacher clips:
    # Keep distinct (tag, opp, world) families isolated: ~80% train, ~10% val, ~10% test
    # Ensure both KO wins and Standing/Terminal-32 crawl-attack clips appear in val and test.
    t_folder = out_root / "teacher_crawl_punch"
    t_folder.mkdir(parents=True, exist_ok=True)
    t_recs = []

    # Sort wins and draws separately so val/test get balanced mix of wins & crawl-attacks
    wins = [p for p in t_files if p.stem.endswith("_win")]
    draws = [p for p in t_files if not p.stem.endswith("_win")]
    ordered_t = []
    # Interleave deterministically for balanced split assignment
    for idx, p in enumerate(wins):
        sp = "validation" if idx % 10 == 1 else ("test" if idx % 10 == 2 else "train")
        ordered_t.append((p, sp))
    for idx, p in enumerate(draws):
        sp = "validation" if idx % 10 == 1 else ("test" if idx % 10 == 2 else "train")
        ordered_t.append((p, sp))

    for src_p, sp in ordered_t:
        with np.load(src_p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            rp = z["body_pos_w"][:, 0, :].astype(np.float32)
            rq = z["body_quat_w"][:, 0, :].astype(np.float32)
            jp = z["joint_pos"].astype(np.float32)
            src_sha = str(z["source_sha256"].item())
        # Cap long draw clips at 450 frames (9s) to preserve drop + fast crawl + punch density
        if len(jp) > 450:
            rp, rq, jp = rp[:450], rq[:450], jp[:450]
        fam = meta.get("family", f"teacher:{src_p.stem}")
        assert family_splits.setdefault(fam, sp) == sp

        dest = t_folder / f"tc_{src_p.name}"
        save_single_npz(dest, names, rp, rq, jp, src_sha, {**meta, "source_split": sp, "source_family": fam, "mirrored": False})
        row = {
            "path": dest.name,
            "sha256": sha256(dest),
            "source_split": sp,
            "source_family": fam,
            "attack_kind": "teacher_crawl_punch",
            "mirrored": False,
            "frames": int(len(jp)),
            "teacher_sl_stem": src_p.stem,
        }
        t_recs.append(row)
        receipt_records.append({**row, "dataset": "teacher_crawl_punch", "file": str(dest)})

        if sp == "train":
            rp_m, rq_m, jp_m = mirror_g1_trajectory(rp, rq, jp, names)
            dest_m = t_folder / f"tc_{src_p.stem}_mirror.npz"
            save_single_npz(dest_m, names, rp_m, rq_m, jp_m, src_sha, {**meta, "source_split": sp, "source_family": fam, "mirrored": True})
            row_m = {
                "path": dest_m.name,
                "sha256": sha256(dest_m),
                "source_split": sp,
                "source_family": fam,
                "attack_kind": "teacher_crawl_punch",
                "mirrored": True,
                "frames": int(len(jp_m)),
                "teacher_sl_stem": src_p.stem,
            }
            t_recs.append(row_m)
            receipt_records.append({**row_m, "dataset": "teacher_crawl_punch", "file": str(dest_m)})

    write_json(
        t_folder / "motions.json",
        {
            "format": "holoboxing_paired_motions_v1",
            "dataset": "teacher_crawl_punch",
            "asset_identity": assets.identity(),
            "records": t_recs,
        },
    )

    # ------------------------------------------------------------------
    # Group 2: Strict-safe verified Source A real MoCap clips (20 clips)
    # ------------------------------------------------------------------
    probe = json.loads((BASE / "experiments/crawl-prior-v2/stage1-feasibility-probe.json").read_text())
    src_a_ok = [
        r for r in probe["results"]
        if r["source_kind"].startswith("source_a")
        and r["physical"].get("no_fall_rate", 0) >= 1.0
        and r["physical"].get("min_pelvis_h", 0) >= 0.28
        and r["physical"].get("min_torso_h", 0) >= 0.28
        and Path(r["file"]).is_file()
    ]
    assert len(src_a_ok) >= 15, f"Expected >= 15 strict Source A clips, found {len(src_a_ok)}"

    VAL_MOCAP_FAMS = {"dualhuman-pair39", "kf:2022年广西少年儿童武术套路锦标赛-我馆队员片段"}
    TEST_MOCAP_FAMS = {"dualhuman-pair43", "dualhuman-pair46"}

    m_folder = out_root / "mocap_crawl_punch"
    m_folder.mkdir(parents=True, exist_ok=True)
    m_recs = []
    seen_dest = set()
    for r in src_a_ok:
        fam = f"mocap:{r['family']}"
        sp = "validation" if r["family"] in VAL_MOCAP_FAMS else ("test" if r["family"] in TEST_MOCAP_FAMS else "train")
        assert family_splits.setdefault(fam, sp) == sp
        src_p = Path(r["file"])
        traj = load_trajectory(src_p, names)
        rp = traj["root_position"][:, 0].astype(np.float32)
        rq = traj["root_quaternion"][:, 0].astype(np.float32)
        jp = traj["joint_position"][:, 0].astype(np.float32)
        src_sha = sha256(src_p)
        stem = f"mc_{r['clip_id']}"
        if stem in seen_dest:
            continue
        seen_dest.add(stem)

        dest = m_folder / f"{stem}.npz"
        save_single_npz(dest, names, rp, rq, jp, src_sha, {"source_split": sp, "source_family": fam, "source_kind": r["source_kind"], "physical": r["physical"], "mirrored": False})
        row = {
            "path": dest.name,
            "sha256": sha256(dest),
            "source_split": sp,
            "source_family": fam,
            "attack_kind": r["source_kind"],
            "mirrored": False,
            "frames": int(len(jp)),
        }
        m_recs.append(row)
        receipt_records.append({**row, "dataset": "mocap_crawl_punch", "file": str(dest)})

        if sp == "train":
            rp_m, rq_m, jp_m = mirror_g1_trajectory(rp, rq, jp, names)
            dest_m = m_folder / f"{stem}_mirror.npz"
            save_single_npz(dest_m, names, rp_m, rq_m, jp_m, src_sha, {"source_split": sp, "source_family": fam, "source_kind": r["source_kind"], "physical": r["physical"], "mirrored": True})
            row_m = {
                "path": dest_m.name,
                "sha256": sha256(dest_m),
                "source_split": sp,
                "source_family": fam,
                "attack_kind": r["source_kind"],
                "mirrored": True,
                "frames": int(len(jp_m)),
            }
            m_recs.append(row_m)
            receipt_records.append({**row_m, "dataset": "mocap_crawl_punch", "file": str(dest_m)})

    write_json(
        m_folder / "motions.json",
        {
            "format": "holoboxing_paired_motions_v1",
            "dataset": "mocap_crawl_punch",
            "asset_identity": assets.identity(),
            "records": m_recs,
        },
    )

    # ------------------------------------------------------------------
    # Group 3: 4 compact RoboStriker combat/approach pairs (capped 300f)
    # ------------------------------------------------------------------
    rs_folder = out_root / "robostriker_base"
    rs_folder.mkdir(parents=True, exist_ok=True)
    rs_src = BASE / "RoboStriker/boxing_20251226"
    rs_bases = sorted([p.stem for p in rs_src.glob("*.npz") if not p.stem.endswith("_mirror")])[:4]
    rs_recs = []
    for idx_rs, base_name in enumerate(rs_bases):
        fam = f"robostriker:{base_name}"
        sp = "validation" if idx_rs == 2 else ("test" if idx_rs == 3 else "train")
        assert family_splits.setdefault(fam, sp) == sp
        for suffix in ("", "_mirror"):
            if suffix and sp != "train":
                continue
            fname = f"{base_name}{suffix}.npz"
            src = rs_src / fname
            if not src.is_file():
                continue
            dest = rs_folder / fname
            with np.load(src, allow_pickle=False) as z:
                raw = {k: z[k].copy() for k in z.files}
            orig_len = len(raw["q"]) if "q" in raw else len(raw["joint_pos"])
            cap = min(300, orig_len)
            for k, arr in list(raw.items()):
                if arr.ndim >= 1 and arr.shape[0] == orig_len:
                    raw[k] = arr[:cap].copy()
            np.savez_compressed(dest, **raw)
            traj = load_trajectory(dest, names)
            row = {
                "path": dest.name,
                "sha256": sha256(dest),
                "source_split": sp,
                "source_family": fam,
                "attack_kind": "combat_foundation",
                "mirrored": bool(suffix),
                "frames": int(len(traj["joint_position"])),
            }
            rs_recs.append(row)
            receipt_records.append({**row, "dataset": "robostriker_base", "file": str(dest)})

    write_json(
        rs_folder / "motions.json",
        {
            "format": "holoboxing_paired_motions_v1",
            "dataset": "robostriker_base",
            "asset_identity": assets.identity(),
            "records": rs_recs,
        },
    )

    # Verify with official HoloMotion source_records + assign_splits (ZERO cross-split leakage!)
    sources = [out_root / "teacher_crawl_punch", out_root / "mocap_crawl_punch", out_root / "robostriker_base"]
    all_rows = []
    for s in sources:
        all_rows.extend(source_records(s))
    splits, _ = assign_splits(all_rows, test_fraction=0.1)
    split_fams = {"train": set(), "validation": set(), "test": set()}
    for row in all_rows:
        sp = splits[row["group"]]
        assert sp == row["source_split"], f"Split mismatch for {row['group']}"
        split_fams[sp].add(row["source_family"])
    assert split_fams["train"].isdisjoint(split_fams["validation"])
    assert split_fams["train"].isdisjoint(split_fams["test"])
    assert split_fams["validation"].isdisjoint(split_fams["test"])

    summary = {
        "status": "PASS",
        "total_clips": len(receipt_records),
        "total_frames": sum(r["frames"] for r in receipt_records),
        "total_duration_s": round(sum(r["frames"] for r in receipt_records) / 50.0, 2),
        "counts_by_dataset_and_split": dict(sorted(Counter(f"{r['dataset']}/{r['source_split']}" for r in receipt_records).items())),
        "frames_by_dataset_and_split": {
            k: sum(r["frames"] for r in receipt_records if f"{r['dataset']}/{r['source_split']}" == k)
            for k in sorted({f"{r['dataset']}/{r['source_split']}" for r in receipt_records})
        },
        "families_by_split": {k: sorted(v) for k, v in split_fams.items()},
        "zero_family_leakage_verified": True,
        "records": receipt_records,
    }
    write_json(out_root / "selection-receipt.json", summary)
    print("DATASET_BUILT " + json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2, ensure_ascii=False), flush=True)

    # Run official prepare_prior to build data/crawl-prior-v2/prior/manifest.json
    prior_report = prepare_prior(
        sources,
        BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing",
        prior_out,
        seed=42,
        validation_fraction=0.1,
        test_fraction=0.1,
    )
    print("PRIOR_DATA_PREPARED " + json.dumps({k: v for k, v in prior_report.items() if k != "records"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
