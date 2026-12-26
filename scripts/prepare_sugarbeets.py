"""Convertit les annotations Sugar Beets 2016 en masques 3 classes (0 sol, 1 betterave, 2 adventice).

À VÉRIFIER après téléchargement : les couleurs exactes des annotations de Bonn.
Par défaut : vert (0, 255, 0) = betterave ; toute autre couleur non noire = adventice
(toutes les espèces d'adventices sont regroupées en une seule classe).

Entrée  : <src>/rgb/*.png, <src>/nir/*.png, <src>/annotations/*.png (mêmes noms de fichiers)
Sortie  : <dst>/images/rgb, <dst>/images/nir, <dst>/masks

    python scripts/prepare_sugarbeets.py --src path/to/extracted --dst data/sugarbeets
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

CROP_RGB = (0, 255, 0)  # à ajuster selon la légende officielle


def convert(ann_bgr: np.ndarray) -> np.ndarray:
    rgb = ann_bgr[:, :, ::-1]
    mask = np.zeros(rgb.shape[:2], np.uint8)
    vegetation = rgb.max(axis=2) > 0
    crop = np.all(rgb == np.array(CROP_RGB, np.uint8), axis=2)
    mask[vegetation] = 2
    mask[crop] = 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    for sub in ("images/rgb", "images/nir", "masks"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for ann_path in sorted((src / "annotations").glob("*.png")):
        sid = ann_path.stem
        rgb, nir = src / "rgb" / f"{sid}.png", src / "nir" / f"{sid}.png"
        if not rgb.exists() or not nir.exists():
            continue  # nettoyage : on écarte les images incomplètes
        cv2.imwrite(str(dst / "masks" / f"{sid}.png"), convert(cv2.imread(str(ann_path), cv2.IMREAD_COLOR)))
        shutil.copy(rgb, dst / "images" / "rgb" / f"{sid}.png")
        shutil.copy(nir, dst / "images" / "nir" / f"{sid}.png")
        n += 1
    print("Sugar Beets prêt :", n, "images")


if __name__ == "__main__":
    main()
