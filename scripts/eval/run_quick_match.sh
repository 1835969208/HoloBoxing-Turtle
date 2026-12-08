#!/usr/bin/env bash
# Quick verification & 60s official match evaluation helper using HoloMotion CLI.
# Usage:
#   bash scripts/eval/run_quick_match.sh \
#     checkpoints/v6_unified_v9_splay_v3_champ.onnx \
#     checkpoints/v1_sweep_prototype.onnx \
#     outputs/quick_match_demo
set -euo pipefail

RED_MODEL="${1:-checkpoints/v6_unified_v9_splay_v3_champ.onnx}"
BLUE_MODEL="${2:-checkpoints/v1_sweep_prototype.onnx}"
OUT_DIR="${3:-outputs/quick_match}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../env_setup.sh"

mkdir -p "$OUT_DIR"

echo "=== [1/2] Validating Red Model Contract & Full-Chain Latency ==="
"$HOLOBOXING_PYTHON" -m holoboxing.evaluation.cli validate \
  --model "$RED_MODEL" \
  --full-chain \
  --benchmark \
  --output "$OUT_DIR/validate_red.json"

echo "=== [2/2] Running Official 60s Match (Red vs Blue) ==="
"$HOLOBOXING_PYTHON" -m holoboxing.evaluation.cli match \
  --red "$RED_MODEL" \
  --blue "$BLUE_MODEL" \
  --output "$OUT_DIR/match_result"

echo "Done! Results saved under: $OUT_DIR"
