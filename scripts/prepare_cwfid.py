"""Convertit CWFID (github.com/cwfid/dataset) au format du projet.

Entrée  : <src>/images/XXX_image.png, <src>/annotations/XXX_annotation.png, <src>/train_test_split.yaml
Sortie  : <dst>/images/XXX.png (canaux R, NIR, R inchangés), <dst>/masks/XXX.png (0 sol, 1 culture, 2 adventice)

Annotation officielle : canal 1 = 255 pour les adventices, canal 2 = 255 pour les cultures
(cv2 lit en BGR : canal 1 = index 2, canal 2 = index 1).

    python scripts/prepare_cwfid.py --src path/to/cwfid-dataset --dst data/cwfid
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "masks").mkdir(parents=True, exist_ok=True)
    for img_path in sorted((src / "images").glob("*_image.png")):
        sid = img_path.name.split("_")[0]
        ann = cv2.imread(str(src / "annotations" / f"{sid}_annotation.png"), cv2.IMREAD_COLOR)
        mask = np.zeros(ann.shape[:2], np.uint8)
        mask[ann[:, :, 1] > 127] = 1  # culture (carotte)
        mask[ann[:, :, 2] > 127] = 2  # adventice
        cv2.imwrite(str(dst / "masks" / f"{sid}.png"), mask)
        shutil.copy(img_path, dst / "images" / f"{sid}.png")
    shutil.copy(src / "train_test_split.yaml", dst / "train_test_split.yaml")
    print("CWFID prêt :", len(list((dst / 'masks').glob('*.png'))), "images")


if __name__ == "__main__":
    main()
