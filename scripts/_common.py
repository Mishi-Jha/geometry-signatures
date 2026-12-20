"""Shared CLI plumbing for the experiment scripts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from geomsig.config import load_config, run_dirs  # noqa: E402
from geomsig.utils import get_logger, set_seed  # noqa: E402


def setup(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml", help="experiment YAML")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    return cfg, run_dirs(cfg), get_logger()
