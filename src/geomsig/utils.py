"""Small shared helpers: seeding, logging, JSON IO."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # torch is optional for the analysis stages
        pass


def get_logger(name: str = "geomsig") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def write_json(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def environment_info() -> dict[str, Any]:
    """Versions, platform and git commit, saved with every run for reproducibility."""
    import importlib
    import platform
    import subprocess

    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                            "processor": platform.processor(), "cpu_count": os.cpu_count()}
    for mod in ("numpy", "scipy", "pandas", "torch", "transformers", "datasets", "sklearn", "matplotlib"):
        try:
            info[mod] = importlib.import_module(mod).__version__
        except Exception:  # pragma: no cover - optional
            info[mod] = None
    try:
        root = Path(__file__).resolve().parents[2]
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        info["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                                                         cwd=root, text=True).strip())
    except Exception:
        info["git_commit"] = None
    return info
