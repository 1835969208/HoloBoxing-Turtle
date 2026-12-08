import json, os, shutil, sys, time
from pathlib import Path

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(BASE / "HoloMotion"))
from holoboxing.evaluation.match import evaluate_match

def main():
    red_onnx, blue_onnx, tmp_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.chdir(BASE)
    t0 = time.monotonic()
    try:
        rep = evaluate_match(
            red_onnx,
            blue_onnx,
            str(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing"),
            str(BASE / "HoloMotion/models/holomotion-v2"),
            tmp_dir,
        )
        s = rep["summary"]
        frs = rep.get("frames", [])
        if not frs and (Path(tmp_dir) / "match.json").exists():
            mj = json.loads((Path(tmp_dir) / "match.json").read_text())
            frs = mj.get("frames", [])
        sc30 = frs[min(1499, len(frs) - 1)].get("score", [0, 0]) if frs else [0, 0]
        w = s.get("winner")
        res = "DRAW" if w is None else ("WIN" if w == 0 else "LOSS")
        out = {
            "status": "OK",
            "result": res,
            "end_reason": s.get("end_reason"),
            "frames": len(frs),
            "duration_s": round(len(frs) / 50.0, 2),
            "score_30s": sc30,
            "final_score": s.get("final_score"),
            "hit_count": s.get("hit_count"),
            "ko_count": s.get("ko_count"),
            "wall_s": round(time.monotonic() - t0, 1),
        }
    except Exception as e:
        out = {"status": "ERROR", "result": "ERROR", "error": f"{type(e).__name__}: {e}", "wall_s": round(time.monotonic() - t0, 1)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("GAUNTLET_RESULT:" + json.dumps(out), flush=True)

if __name__ == "__main__":
    main()
