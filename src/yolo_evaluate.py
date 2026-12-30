"""Évaluation de YOLO11-seg avec les MÊMES métriques que les autres modèles.

Les masques d'instances prédits sont fusionnés en une carte sémantique (0 sol, 1 culture, 2 adventice) :
les instances sont peintes par confiance croissante, la plus sûre l'emporte en cas de chevauchement.

    python -m src.yolo_evaluate --config configs/sugarbeets/yolo11seg_rnr.yaml --seed 17
    # Généralisation : mêmes poids, autre dataset, sans réentraînement
    python -m src.yolo_evaluate --config configs/sugarbeets/yolo11seg_rnr.yaml --seed 17 --eval-config configs/test_cwfid.yaml
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .datasets import load_sample
from .metrics import ConfusionMatrix
from .utils import load_config, run_dir


def to_semantic(result, shape) -> np.ndarray:
    sem = np.zeros(shape, np.uint8)
    if result.masks is None:
        return sem
    masks = result.masks.data.cpu().numpy()  # (N, h, w)
    cls = result.boxes.cls.cpu().numpy().astype(int)
    conf = result.boxes.conf.cpu().numpy()
    for i in np.argsort(conf):  # confiance croissante
        m = cv2.resize(masks[i], (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5
        sem[m] = cls[i] + 1  # YOLO 0 culture -> 1, 1 adventice -> 2
    return sem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--eval-config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, help="par défaut : seuil choisi sur la validation (seuil.json), sinon 0,25")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ev = {**cfg, **load_config(args.eval_config)} if args.eval_config else cfg
    out = run_dir(cfg, args.seed)
    if args.conf is None:  # écrit par scripts/seuil_yolo.py, à partir de la validation seulement
        chosen = out / "seuil.json"
        args.conf = json.loads(chosen.read_text())["conf"] if chosen.exists() else 0.25
    model = YOLO(str(out / "best.pt"))
    ids = json.loads(Path(ev["split_file"]).read_text())[args.split]
    pred_dir = out / f"predictions_{ev['dataset']}"
    pred_dir.mkdir(exist_ok=True)

    cm = ConfusionMatrix(3)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for sid in ids:
        x, y = load_sample(Path(ev["data_root"]), ev["dataset"], sid, cfg["channels"])
        img = (x * 255).round().astype(np.uint8)[:, :, ::-1]
        r = model.predict(img, imgsz=cfg.get("imgsz", 1024), conf=args.conf, retina_masks=True, verbose=False)[0]
        sem = to_semantic(r, y.shape)
        cm.update(sem.ravel(), y.ravel())
        cv2.imwrite(str(pred_dir / f"{sid}.png"), sem)

    # Temps d'inférence : même protocole que les autres modèles (tuile 512, batch 1, échauffement)
    ms = None  # mesuré seulement sur GPU, sinon le temps ne serait pas comparable
    if torch.cuda.is_available():
        tile = np.random.randint(0, 255, (512, 512, 3), np.uint8)
        for _ in range(20):
            model.predict(tile, imgsz=512, verbose=False)
        t = time.perf_counter()
        for _ in range(100):
            model.predict(tile, imgsz=512, verbose=False)
        ms = (time.perf_counter() - t) / 100 * 1000

    res = cm.scores()
    res.update({"dataset": ev["dataset"], "split": args.split, "seed": args.seed,
                "params": sum(p.numel() for p in model.model.parameters()),
                "inference_ms_per_tile": ms, "conf_threshold": args.conf,
                "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None})
    (out / f"metrics_{ev['dataset']}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    np.savetxt(out / f"confusion_{ev['dataset']}.csv", cm.mat, fmt="%d", delimiter=",")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
