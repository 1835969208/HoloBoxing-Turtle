"""Full 297-Model Official Project Gauntlet for 4A_unified_v9_splay_v3_champ.onnx.
Uses the exact same outputs/unified-v9/all_models_gauntlet_manifest.json as v1 and v2-stable
for 100% apples-to-apples comparison across all 297 historical models.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
PY = str(BASE / "envs/holoboxing/bin/python")
CHAMP = "outputs/unified-v9/exported_onnx/4A_unified_v9_splay_v3_champ.onnx"
MANIFEST = BASE / "outputs/unified-v9/all_models_gauntlet_manifest.json"
LIVE_JSONL = BASE / "outputs/unified-v9/all_models_gauntlet_v3_live.jsonl"
OUT_JSONL = BASE / "outputs/unified-v9/all_models_gauntlet_v3_results.jsonl"
OUT_SUMMARY = BASE / "outputs/unified-v9/all_models_gauntlet_v3_summary.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def family_of(rel_path: str) -> str:
    parts = Path(rel_path).parts
    return "/".join(parts[:2]) if len(parts) >= 2 else parts[0]


def run_one(comp, idx: int, gpu_id: int, timeout_s: int, champ_sha: str):
    opp_rel = comp["path"]
    od = Path("/tmp/rt_g3_%03d_%d_%d" % (idx, gpu_id, os.getpid()))
    shutil.rmtree(od, ignore_errors=True)
    od.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.pop("OMP_NUM_THREADS", None)
    t0 = time.monotonic()
    rec = {
        "champ_sha": champ_sha,
        "opp_path": opp_rel,
        "opp_sha": comp["sha"],
        "family": family_of(opp_rel),
        "aliases": comp.get("aliases", []),
        "size_mb": comp.get("size_mb", 0.0),
    }
    try:
        p = subprocess.run(
            [PY, str(BASE / "scripts/unified_v9/run_official10.py"),
             "--red", str(BASE / CHAMP), "--blue", str(BASE / opp_rel), "--out-dir", str(od)],
            env=env, capture_output=True, text=True, timeout=timeout_s,
        )
        wall = round(time.monotonic() - t0, 1)
        mj_p = od / "match.json"
        if p.returncode != 0 or not mj_p.exists():
            rec.update({"status": "ERROR", "error": (p.stderr or p.stdout)[-400:], "wall_s": wall})
            return rec
        mj = json.loads(mj_p.read_text())
        s = mj["summary"]
        frames = mj.get("frames", [])
        sc = s["final_score"]
        hc = s["hit_count"]
        res = "WIN" if sc[0] > sc[1] else ("LOSS" if sc[1] > sc[0] else "DRAW")
        rec.update({
            "status": "OK",
            "result": res,
            "end_reason": s.get("end_reason", ""),
            "frames": len(frames),
            "duration_s": round(len(frames) * 0.02, 2),
            "score_30s": s.get("score_30s", [0, 0]),
            "final_score": sc,
            "hit_count": hc,
            "ko_count": s.get("ko_count", [0, 0]),
            "wall_s": wall,
        })
        return rec
    except subprocess.TimeoutExpired:
        rec.update({"status": "TIMEOUT", "wall_s": round(time.monotonic() - t0, 1)})
        return rec
    except Exception as e:
        rec.update({"status": "ERROR", "error": str(e)[:300], "wall_s": round(time.monotonic() - t0, 1)})
        return rec
    finally:
        shutil.rmtree(od, ignore_errors=True)


def run_batch(items, max_workers: int, timeout_s: int, label: str, t_global: float, champ_sha: str, fj):
    results = []
    done = 0
    if not items:
        return results
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_one, comp, idx, i % 8, timeout_s, champ_sha) for i, (idx, comp) in enumerate(items)]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            if r["status"] == "OK":
                fj.write(json.dumps(r) + "\n")
                fj.flush()
            done += 1
            if done % 15 == 0 or done == len(items):
                ok = [x for x in results if x["status"] == "OK"]
                w = sum(1 for x in ok if x["result"] == "WIN")
                d = sum(1 for x in ok if x["result"] == "DRAW")
                l = sum(1 for x in ok if x["result"] == "LOSS")
                to = sum(1 for x in results if x["status"] != "OK")
                print("[%s] %d/%d | %dW/%dD/%dL | ERR/TO=%d | %.1fs" % (
                    label, done, len(items), w, d, l, to, time.monotonic() - t_global
                ), flush=True)
    return results


def main():
    os.chdir(BASE)
    champ_sha = sha256_file(BASE / CHAMP)
    man = json.loads(MANIFEST.read_text())
    comps = man["competitors"]

    res_map = {}
    if LIVE_JSONL.exists():
        for line in LIVE_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("champ_sha") == champ_sha and r.get("status") == "OK":
                    res_map[r["opp_path"]] = r
    print(f"Gauntlet v3 (sha={champ_sha[:12]}): {len(comps)} total, {len(res_map)} resumed OK", flush=True)

    light = [(i, c) for i, c in enumerate(comps) if float(c.get("size_mb", 0)) < 15.0 and c["path"] not in res_map]
    heavy = [(i, c) for i, c in enumerate(comps) if float(c.get("size_mb", 0)) >= 15.0 and c["path"] not in res_map]
    print(f"Remaining: {len(light)} light (<15MB), {len(heavy)} heavy (>=15MB)", flush=True)

    t0 = time.monotonic()
    with open(LIVE_JSONL, "a") as fj:
        for r in run_batch(light, max_workers=10, timeout_s=600, label="LIGHT", t_global=t0, champ_sha=champ_sha, fj=fj):
            res_map[r["opp_path"]] = r
        for r in run_batch(heavy, max_workers=8, timeout_s=720, label="HEAVY", t_global=t0, champ_sha=champ_sha, fj=fj):
            res_map[r["opp_path"]] = r

        retries = [(i, c) for i, c in enumerate(comps) if res_map.get(c["path"], {}).get("status") != "OK"]
        if retries:
            print(f"Retrying {len(retries)} unfinished/timeouts at 6 workers (900s)...", flush=True)
            for r in run_batch(retries, max_workers=6, timeout_s=900, label="RETRY", t_global=t0, champ_sha=champ_sha, fj=fj):
                res_map[r["opp_path"]] = r

    ordered = [res_map[c["path"]] for c in comps]
    with open(OUT_JSONL, "w") as f:
        for r in ordered:
            f.write(json.dumps(r) + "\n")

    ok = [r for r in ordered if r["status"] == "OK"]
    errs = [r for r in ordered if r["status"] != "OK"]
    w = sum(1 for r in ok if r["result"] == "WIN")
    d = sum(1 for r in ok if r["result"] == "DRAW")
    l = sum(1 for r in ok if r["result"] == "LOSS")
    kow = sum(1 for r in ok if r["result"] == "WIN" and r["end_reason"] == "KO")
    kol = sum(1 for r in ok if r["result"] == "LOSS" and r["end_reason"] == "KO")

    light_ok = [r for r in ok if float(r.get("size_mb", 0)) < 15.0]
    heavy_ok = [r for r in ok if float(r.get("size_mb", 0)) >= 15.0]

    by_fam = defaultdict(lambda: {"n": 0, "W": 0, "D": 0, "L": 0, "KOW": 0, "KOL": 0})
    for r in ok:
        f = by_fam[r["family"]]
        f["n"] += 1
        f[r["result"][0]] += 1
        if r["result"] == "WIN" and r["end_reason"] == "KO":
            f["KOW"] += 1
        if r["result"] == "LOSS" and r["end_reason"] == "KO":
            f["KOL"] += 1

    summary = {
        "champ": CHAMP,
        "champ_sha256": champ_sha,
        "total_models": len(comps),
        "valid_bouts": len(ok),
        "errors": len(errs),
        "W": w, "D": d, "L": l,
        "win_rate": round(w / max(len(ok), 1), 4),
        "non_loss_rate": round((w + d) / max(len(ok), 1), 4),
        "ko_win": kow, "ko_loss": kol,
        "light_split": {
            "n": len(light_ok),
            "W": sum(r["result"] == "WIN" for r in light_ok),
            "D": sum(r["result"] == "DRAW" for r in light_ok),
            "L": sum(r["result"] == "LOSS" for r in light_ok),
        },
        "heavy_split": {
            "n": len(heavy_ok),
            "W": sum(r["result"] == "WIN" for r in heavy_ok),
            "D": sum(r["result"] == "DRAW" for r in heavy_ok),
            "L": sum(r["result"] == "LOSS" for r in heavy_ok),
        },
        "wall_s": round(time.monotonic() - t0, 1),
        "by_family": dict(sorted(by_fam.items(), key=lambda kv: (-kv[1]["n"], kv[0]))),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print("\n=== GAUNTLET V3 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_family"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
