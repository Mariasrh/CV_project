"""Convertit un dataset du projet (masques sémantiques 0/1/2) au format YOLO-seg (Ultralytics).

Chaque composante connexe de la classe culture ou adventice devient un polygone (une instance).
Classes YOLO : 0 = culture, 1 = adventice (le sol est le fond).
Utilise le MÊME splits/<dataset>.json que les autres modèles.

    python scripts/masks_to_yolo.py --dataset sugarbeets --root data/sugarbeets \
        --split splits/sugarbeets.json --channels rgb --out data/yolo_sugarbeets_rgb

Sortie : <out>/images/{train,val,test}/<id>.png, <out>/labels/{train,val,test}/<id>.txt, <out>/data.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import load_sample  # noqa: E402

MIN_AREA = 10  # pixels : on ignore le bruit d'annotation


def mask_to_polygons(mask: np.ndarray) -> list[tuple[int, np.ndarray]]:
    h, w = mask.shape
    out = []
    for sem_cls, yolo_cls in ((1, 0), (2, 1)):
        binary = (mask == sem_cls).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < MIN_AREA or len(c) < 3:
                continue
            c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float32)
            if len(c) < 3:
                continue
            c[:, 0] /= w
            c[:, 1] /= h
            out.append((yolo_cls, c.clip(0, 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--channels", default="rgb", choices=["rgb", "rnr"])  # YOLO attend 3 canaux
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    split, out = json.loads(Path(a.split).read_text()), Path(a.out)
    for name in ("train", "val", "test"):
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
        for sid in split[name]:
            x, mask = load_sample(Path(a.root), a.dataset, sid, a.channels)
            img = (x * 255).round().astype(np.uint8)[:, :, ::-1]  # RVB -> BGR pour cv2
            cv2.imwrite(str(out / "images" / name / f"{sid}.png"), img)
            lines = [f"{c} " + " ".join(f"{v:.6f}" for v in poly.ravel()) for c, poly in mask_to_polygons(mask)]
            (out / "labels" / name / f"{sid}.txt").write_text("\n".join(lines))
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
            "names": {0: "culture", 1: "adventice"}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    print("YOLO prêt :", {k: len(split[k]) for k in ("train", "val", "test")}, "->", out / "data.yaml")


if __name__ == "__main__":
    main()
