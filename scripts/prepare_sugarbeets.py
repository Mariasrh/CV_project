"""Convertit les annotations Sugar Beets 2016 en masques 3 classes (0 sol, 1 betterave, 2 adventice).

Couleurs des masques officiels `colorCleaned` : vert (0, 255, 0) = betterave, rouge (255, 0, 0) = adventice,
noir = sol (mêmes couleurs que la conversion publiée par Dataset Ninja). Toute autre couleur arrête le script.

Entrée  : <src>/**/CKA_<aammjj>/{images/rgb, images/nir, annotations/dlp/colorCleaned}/<nom>.png
Sortie  : <dst>/images/rgb, <dst>/images/nir, <dst>/masks, avec pour nom <aaaa-mm-jj>__<nom>.png
          (la date sert au découpage par journée ; dossier CKA_weeds sans date dans le nom : « weeds__<nom> »)

    python scripts/prepare_sugarbeets.py --src /content/sb_raw/extracted --dst data/sugarbeets
"""
import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

CROP_RGB, WEED_RGB = (0, 255, 0), (255, 0, 0)


def convert(ann_bgr: np.ndarray) -> np.ndarray:
    rgb = ann_bgr[:, :, ::-1]
    crop = np.all(rgb == np.array(CROP_RGB, np.uint8), axis=2)
    weed = np.all(rgb == np.array(WEED_RGB, np.uint8), axis=2)
    other = (rgb.max(axis=2) > 0) & ~crop & ~weed
    if other.any():
        raise ValueError(f"couleurs inattendues : {np.unique(rgb[other], axis=0)[:5].tolist()}")
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[crop] = 1
    mask[weed] = 2
    return mask


def day_of(folder: str, stem: str) -> str:
    m = re.search(r"\d{4}-\d{2}-\d{2}", stem)
    if m:
        return m.group(0)
    m = re.search(r"_(\d{2})(\d{2})(\d{2})$", folder)
    return f"20{m[1]}-{m[2]}-{m[3]}" if m else "weeds"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    for sub in ("images/rgb", "images/nir", "masks"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    for ann_path in sorted(src.glob("**/annotations/dlp/colorCleaned/*.png")):
        folder = ann_path.parents[3]
        rgb, nir = folder / "images/rgb" / ann_path.name, folder / "images/nir" / ann_path.name
        ann = cv2.imread(str(ann_path), cv2.IMREAD_COLOR)
        img = cv2.imread(str(rgb)) if rgb.exists() else None
        # nettoyage : on écarte les images incomplètes, illisibles ou de taille différente du masque
        if ann is None or img is None or not nir.exists() or img.shape[:2] != ann.shape[:2]:
            skipped += 1
            continue
        try:
            mask = convert(ann)
        except ValueError as e:
            raise SystemExit(f"{ann_path} : {e}")
        name = f"{day_of(folder.name, ann_path.stem)}__{ann_path.name}"
        cv2.imwrite(str(dst / "masks" / name), mask)
        shutil.copy(rgb, dst / "images" / "rgb" / name)
        shutil.copy(nir, dst / "images" / "nir" / name)
        n += 1
    print(f"Sugar Beets prêt : {n} images ({skipped} écartées)")
    if not n:
        raise SystemExit("Aucune image convertie : vérifier --src.")


if __name__ == "__main__":
    main()
