"""Experiment configuration: YAML loading with simple inheritance and run-directory helpers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. A top-level ``base:`` key names a parent config (relative path)
    whose values are recursively overridden by this file."""
    path = Path(path)
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        path = candidate if candidate.exists() else path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base is not None:
        parent = load_config(path.parent / base)
        cfg = _deep_update(parent, cfg)
    cfg["_config_path"] = str(path)
    return cfg


def run_dirs(cfg: dict[str, Any]) -> dict[str, Path]:
    """Return (and create) the directories used by one experiment run.

    * ``data``    - large artefacts (activations); git-ignored.
    * ``results`` - small CSV/JSON outputs; committed.
    * ``figures`` - plots; committed.
    """
    run = cfg["run_name"]
    root = PROJECT_ROOT
    dirs = {
        "data": root / cfg["paths"]["data_dir"] / run,
        "results": root / cfg["paths"]["results_dir"] / run,
        "figures": root / cfg["paths"]["results_dir"] / run / "figures",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def save_config_snapshot(cfg: dict[str, Any], dest: Path) -> None:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(dest, "w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=False)
