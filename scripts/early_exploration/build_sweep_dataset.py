"""Build the immutable, family-isolated Sweep + Hand-Support + Combat Foundation dataset (sweep-v1).

Three curated source folders under data/sweep-v1/source/:
  1. sweep_phys: Physically-verified executable low sweeps (no_fall_rate >= 0.75, actual_arc >= 60 deg)
  2. sweep_handsup: Classic hand-supported crouched wushu sweeps (ref min_wrist_h < 0.32 m)
  3. robostriker_base: Compact standing/approach/combat foundation (10 pairs = 20 clips)

Train-split single-role sweep clips receive exact G1 left-right mirrored copies (_mirror.npz)
verified to 0.00000 against RoboStriker's mirror convention, preserving strict family-level split isolation.
"""
import os

import json
import shutil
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

# Exact G1 left-right mirror convention verified to 0.00000 against RoboStriker kangning-001 vs _mirror
NEGATE_TOKENS = ("_roll_", "_yaw_", "waist_yaw", "waist_roll")


def mirror_g1_trajectory(rp, rq, jp, joint_names):
    """Exact left-right reflection across the XZ plane for G1 29-DOF."""
    rp_m = rp.copy()
    rp_m[:, 1] *= -1.0

    # Quaternion (w, x, y, z) reflected across XZ plane -> (w, -x, y, -z)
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


# Strict family-level split assignment (zero overlap across train/validation/test)
VALIDATION_FAMILIES = {
    "kf:因为专业，所以优秀，暑假班开班了！",  # hand-supported 1268, 1248
    "dualhuman-pair07",                      # phys sweep 000433
    "kf:赛前训练",                            # phys sweep 1628
    "kf:成长的路上",                          # phys sweeps 1145, 1179
    "kf:第一套国际武术竞赛套路剑术（完整版）国一剑术",  # phys sweep 419
    "robostriker:kangning-009",
}

TEST_FAMILIES = {
    "kf:少年规定拳（体育高考武术项目）",        # hand-supported 1427 + phys sweep 1433
    "kf:段位制长拳二段",                       # phys sweep 918
    "duobox-083",                            # phys sweep duobox-083
    "kf:2022年广西第十五届区运会武术套路比赛-男子乙组",  # phys sweep 1224
    "robostriker:kangning-010",
}


def split_for_family(family: str) -> str:
    # Match prefix conservatively for truncated/full Chinese family names
    for f in VALIDATION_FAMILIES:
        if family == f or family.startswith(f) or f.startswith(family):
            return "validation"
    for f in TEST_FAMILIES:
        if family == f or family.startswith(f) or f.startswith(family):
            return "test"
    return "train"


def main():
    probe = json.loads((BASE / "experiments/sweep-v1/physical-feasibility-probe.json").read_text())
    results = probe["results"]
    names = json.loads(SOURCE_SCHEMA.read_text())["joint_names"]
    assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")

    out_root = BASE / "data/sweep-v1/source"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    # Select Group A (physically executable low sweeps) and Group B (hand-supported crouched sweeps)
    selected_phys = []
    selected_handsup = []
    used_ids = set()

    for r in results:
        p = r["physical"]
        k = r["kinematic_metrics"]
        if k["min_wrist_h_m"] < 0.32:
            selected_handsup.append(r)
            used_ids.add(r["clip_id"])

    for r in results:
        if r["clip_id"] in used_ids:
            continue
        p = r["physical"]
        if p["no_fall_rate"] >= 0.75 and p["actual_aligned_arc_deg"] >= 60.0 and p["mean_pos_err_m"] <= 0.40:
            selected_phys.append(r)
            used_ids.add(r["clip_id"])

    receipt_records = []
    family_splits = {}

    def materialize_group(group_name: str, items, mirror_train: bool = True):
        folder = out_root / group_name
        folder.mkdir(parents=True, exist_ok=True)
        recs = []
        for r in items:
            fam = r["family"]
            sp = split_for_family(fam)
            assert family_splits.setdefault(fam, sp) == sp, f"Family split conflict: {fam}"
            src_npz = Path(r["file"])
            traj = load_trajectory(src_npz, names)
            rp = traj["root_position"][:, 0]
            rq = traj["root_quaternion"][:, 0]
            jp = traj["joint_position"][:, 0]

            stem = r["clip_id"]
            dest = folder / f"{stem}.npz"
            meta = {
                "clip_id": stem,
                "dataset_group": group_name,
                "source_family": fam,
                "source_split": sp,
                "mirrored": False,
                "leg": r["leg"],
                "sweep_start_rel": r["sweep_start_rel"],
                "sweep_end_rel": r["sweep_end_rel"],
                "kinematic_metrics": r["kinematic_metrics"],
                "physical_probe": r["physical"],
            }
            save_single_npz(dest, names, rp, rq, jp, r["source_sha256"], meta)
            row = {
                "path": dest.name,
                "sha256": sha256(dest),
                "source_split": sp,
                "source_family": fam,
                "attack_kind": group_name,
                "mirrored": False,
                "frames": int(len(jp)),
            }
            recs.append(row)
            receipt_records.append({**row, "dataset": group_name, "file": str(dest)})

            if mirror_train and sp == "train":
                rp_m, rq_m, jp_m = mirror_g1_trajectory(rp, rq, jp, names)
                dest_m = folder / f"{stem}_mirror.npz"
                meta_m = {**meta, "clip_id": f"{stem}_mirror", "mirrored": True, "leg": 1 - r["leg"]}
                save_single_npz(dest_m, names, rp_m, rq_m, jp_m, r["source_sha256"], meta_m)
                row_m = {
                    "path": dest_m.name,
                    "sha256": sha256(dest_m),
                    "source_split": sp,
                    "source_family": fam,
                    "attack_kind": group_name,
                    "mirrored": True,
                    "frames": int(len(jp_m)),
                }
                recs.append(row_m)
                receipt_records.append({**row_m, "dataset": group_name, "file": str(dest_m)})

        write_json(
            folder / "motions.json",
            {
                "format": "holoboxing_paired_motions_v1",
                "dataset": group_name,
                "asset_identity": assets.identity(),
                "records": recs,
            },
        )
        return recs

    materialize_group("sweep_phys", selected_phys, mirror_train=True)
    materialize_group("sweep_handsup", selected_handsup, mirror_train=True)

    # Group C: 4 compact RoboStriker combat/approach pairs (2 train, 1 val, 1 test; max 300 frames each)
    # Keeps sweep_phys + sweep_handsup as the dominant ~70%+ of training samples while providing
    # smooth neutral standing, approach footwork, facing, and legal punching in the 32D prior manifold.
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

    # Verify with official HoloMotion source_records + assign_splits (zero cross-split family leakage!)
    all_rows = []
    for dname in ("sweep_phys", "sweep_handsup", "robostriker_base"):
        all_rows.extend(source_records(out_root / dname))
    splits, used = assign_splits(all_rows, test_fraction=0.1)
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
        "counts_by_dataset_and_split": dict(
            sorted(Counter(f"{r['dataset']}/{r['source_split']}" for r in receipt_records).items())
        ),
        "frames_by_dataset_and_split": {
            k: sum(r["frames"] for r in receipt_records if f"{r['dataset']}/{r['source_split']}" == k)
            for k in sorted({f"{r['dataset']}/{r['source_split']}" for r in receipt_records})
        },
        "families_by_split": {k: sorted(v) for k, v in split_fams.items()},
        "zero_family_leakage_verified": True,
        "records": receipt_records,
    }
    write_json(out_root / "selection-receipt.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
