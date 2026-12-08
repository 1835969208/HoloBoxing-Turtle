"""Path resolution utilities for HoloBoxing-Turtle.

All paths are resolved via environment variables or repository-relative defaults,
eliminating machine-specific hardcoded paths.

Environment Variables:
    HOLOBOXING_ROOT: Root workspace directory containing HoloMotion/, outputs/, inputs/.
                     Defaults to the repository root.
    HOLOMOTION_ROOT: Path to the HorizonRobotics/HoloMotion repository checkout.
                     Defaults to ``<HOLOBOXING_ROOT>/HoloMotion``.
    HOLOBOXING_PYTHON: Python executable for subprocess evaluation workers.
                       Defaults to ``sys.executable``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def get_project_root() -> Path:
    return Path(os.environ.get("HOLOBOXING_ROOT", str(REPO_ROOT))).expanduser().resolve()


def get_holomotion_root() -> Path:
    default = get_project_root() / "HoloMotion"
    return Path(os.environ.get("HOLOMOTION_ROOT", str(default))).expanduser().resolve()


def get_python_executable() -> str:
    return os.environ.get("HOLOBOXING_PYTHON", sys.executable)


def setup_sys_path() -> Path:
    """Ensure HoloMotion, turtle_boxing modules, and pipeline directories are importable."""
    root = get_project_root()
    holo = get_holomotion_root()
    extra_dirs = [
        holo,
        REPO_ROOT / "src",
        REPO_ROOT / "src" / "turtle_boxing",
        REPO_ROOT / "src" / "turtle_boxing" / "contacts",
        REPO_ROOT / "src" / "turtle_boxing" / "legacy",
        REPO_ROOT / "scripts" / "data",
        REPO_ROOT / "scripts" / "train",
        REPO_ROOT / "scripts" / "export",
        REPO_ROOT / "scripts" / "eval",
    ]
    for p in reversed(extra_dirs):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return root
