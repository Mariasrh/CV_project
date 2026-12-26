"""Outils communs : graines, configuration, dossiers."""
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Fixe la graine dans Python, NumPy et PyTorch (exigence du guide)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dir(cfg: dict, seed: int) -> Path:
    """results/<nom de l'expérience>/seed<graine>/"""
    d = Path(cfg.get("results_dir", "results")) / cfg["name"] / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_config(cfg: dict, seed: int, out: Path) -> None:
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "seed": seed}, f, allow_unicode=True, sort_keys=False)
