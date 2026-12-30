"""Évaluation finale sur le TEST avec les poids choisis sur la validation.

    python -m src.evaluate --config configs/sugarbeets/unet_rnr.yaml --seed 17
    # Généralisation (E4) : mêmes poids, autre dataset, sans réentraînement
    python -m src.evaluate --config configs/sugarbeets/unet_rnr.yaml --seed 17 --eval-config configs/test_cwfid.yaml

Écrit metrics_<dataset>.json, confusion_<dataset>.csv, predictions_<dataset>/ (un masque par image)
et le temps d'inférence (ms par tuile) et la mémoire GPU maximale.
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .datasets import SegDataset, num_channels
from .infer import sliding_window
from .metrics import ConfusionMatrix
from .models import build_model, count_params
from .utils import load_config, run_dir


@torch.no_grad()
def time_inference(model, in_ch, device, tile=512, warmup=20, runs=100) -> float:
    """ms par tuile, batch 1, après échauffement (même protocole pour tous les modèles)."""
    x = torch.randn(1, in_ch, tile, tile, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--eval-config", default=None, help="autre dataset de test (généralisation)")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = {**cfg, **load_config(args.eval_config)} if args.eval_config else cfg
    out = run_dir(cfg, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_ch = num_channels(cfg["channels"])

    model = build_model(cfg["model"], in_ch, cfg.get("num_classes", 3), cfg.get("encoder"), cfg.get("pretrained", True)).to(device)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    model.eval()

    ds = SegDataset(root=ev["data_root"], dataset=ev["dataset"], split_file=ev["split_file"], split=args.split,
                    channels=cfg["channels"], tile=cfg["tile"], nir_stats=tuple(cfg.get("nir_stats", (0.5, 0.25))),
                    scale=cfg.get("scale", 1.0))
    dl = DataLoader(ds, batch_size=1, shuffle=False)
    pred_dir = out / f"predictions_{ev['dataset']}"
    pred_dir.mkdir(exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    cm = ConfusionMatrix(cfg.get("num_classes", 3))
    for x, y, sid in dl:
        logits = sliding_window(model, x.to(device), cfg.get("num_classes", 3), cfg["tile"], cfg["stride"])
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        cm.update(pred.ravel(), y.numpy().ravel())
        cv2.imwrite(str(pred_dir / f"{sid[0]}.png"), pred)

    res = cm.scores()
    res.update({
        "dataset": ev["dataset"], "split": args.split, "seed": args.seed, "params": count_params(model),
        # mesuré seulement sur GPU : un temps CPU ne serait pas comparable aux autres modèles
        "inference_ms_per_tile": time_inference(model, in_ch, device, cfg["tile"]) if device.type == "cuda" else None,
        "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    })
    (out / f"metrics_{ev['dataset']}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    np.savetxt(out / f"confusion_{ev['dataset']}.csv", cm.mat, fmt="%d", delimiter=",")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
