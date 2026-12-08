import argparse, json, os, sys
from pathlib import Path

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(BASE / "HoloMotion"))
from holoboxing.evaluation.match import evaluate_match

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", required=True)
    ap.add_argument("--blue", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.chdir(BASE)
    rep = evaluate_match(
        args.red,
        args.blue,
        str(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing"),
        str(BASE / "HoloMotion/models/holomotion-v2"),
        args.out_dir,
    )
    print(json.dumps(rep["summary"], indent=2), flush=True)

if __name__ == "__main__":
    main()
