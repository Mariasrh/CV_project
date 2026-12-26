"""Entraînement de YOLO11-seg (Ultralytics) pour une graine.

    python -m src.yolo_train --config configs/sugarbeets/yolo11seg_rgb.yaml --seed 17

Prérequis : python scripts/masks_to_yolo.py ... (crée data.yaml à partir du MÊME splits.json).
Ultralytics choisit best.pt sur la VALIDATION (mAP des masques) et écrit results.csv par époque.
Différence de protocole à signaler dans le rapport : optimiseur, augmentations et perte propres à YOLO.
"""
import argparse
import shutil
import time

from ultralytics import YOLO

from .utils import load_config, run_dir, save_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(args.seed)
    out = run_dir(cfg, args.seed)
    save_config(cfg, args.seed, out)

    # yolo11n-seg.pt = poids pré-entraînés (COCO) ; yolo11n-seg.yaml = sans pré-entraînement (tests)
    weights = cfg.get("yolo_weights", "yolo11n-seg.pt")
    model = YOLO(weights if cfg.get("pretrained", True) else weights.replace(".pt", ".yaml"))
    t0 = time.time()
    model.train(
        data=cfg["yolo_data"], epochs=cfg["epochs"], imgsz=cfg.get("imgsz", 1024), batch=cfg["batch_size"],
        optimizer="AdamW", lr0=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4), cos_lr=True,
        patience=cfg.get("patience", 10), seed=args.seed, deterministic=True,
        project=str(out.resolve()), name="yolo", exist_ok=True, workers=cfg.get("workers", 2), verbose=False, plots=cfg.get("plots", True),
    )
    minutes = (time.time() - t0) / 60
    yolo_dir = out / "yolo"
    shutil.copy(yolo_dir / "weights" / "best.pt", out / "best.pt")
    shutil.copy(yolo_dir / "results.csv", out / "history.csv")  # historique par époque
    (out / "train_time.txt").write_text(f"train_minutes={minutes:.1f}\n")
    print(f"Terminé en {minutes:.1f} min -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
