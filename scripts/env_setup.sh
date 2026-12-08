#!/usr/bin/env bash
# Environment setup for HoloBoxing-Turtle training & evaluation.
# Usage:
#   export HOLOBOXING_ROOT=/path/to/your/workspace
#   export HOLOMOTION_ROOT=/path/to/your/HoloMotion
#   source scripts/env_setup.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HOLOBOXING_ROOT="${HOLOBOXING_ROOT:-$REPO_ROOT}"
export HOLOMOTION_ROOT="${HOLOMOTION_ROOT:-$HOLOBOXING_ROOT/HoloMotion}"
export HOLOBOXING_IMAGE="${HOLOBOXING_IMAGE:-horizonrobotics/holomotion:holoboxing-eval-v12-amd64}"
export HOLOBOXING_ASSETS="${HOLOBOXING_ASSETS:-$HOLOMOTION_ROOT/holoboxing/assets}"
export HOLOBOXING_LOWER="${HOLOBOXING_LOWER:-$HOLOMOTION_ROOT/models/holomotion-v2}"
export HOLOBOXING_PYTHON="${HOLOBOXING_PYTHON:-$(which python)}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

export PYTHONPATH="$HOLOMOTION_ROOT:$REPO_ROOT/src:$REPO_ROOT/src/turtle_boxing:$REPO_ROOT/src/turtle_boxing/contacts:$REPO_ROOT/src/turtle_boxing/legacy:$REPO_ROOT/scripts/data:$REPO_ROOT/scripts/train:$REPO_ROOT/scripts/export:$REPO_ROOT/scripts/eval:${PYTHONPATH:-}"

echo "[HoloBoxing-Turtle] HOLOBOXING_ROOT=$HOLOBOXING_ROOT"
echo "[HoloBoxing-Turtle] HOLOMOTION_ROOT=$HOLOMOTION_ROOT"
echo "[HoloBoxing-Turtle] HOLOBOXING_PYTHON=$HOLOBOXING_PYTHON"
