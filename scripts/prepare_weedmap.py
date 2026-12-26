"""Convertit les tuiles WeedMap RedEdge-M (cartes 000 à 004) au format du projet.

Source : https://projects.asl.ethz.ch/datasets/weedmap-2018/ (bundle « Tiles / RedEdge »).
À VÉRIFIER après téléchargement : les noms exacts des dossiers de canaux. Par défaut on cherche,
pour chaque carte XXX :
    <src>/XXX/tile/R/*.png, G/, B/, NIR/, RE/        (un PNG par canal et par tuile)
    <src>/XXX/groundtruth/XXX_<tuile>_GroundTruth_iMap.png   (0 fond, 1 culture, 2 adventice)
Ajustez CHANNEL_DIRS / GT_PATTERN si l'arborescence diffère.

Sortie : <dst>/images/rgb, images/nir, images/re, masks (id = XXX_<tuile>)

    python scripts/prepare_weedmap.py --src path/to/Tiles/RedEdge --dst data/weedmap
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

MAPS = ["000", "001", "002", "003", "004"]  # RedEdge-M uniquement (avec canal bleu)
CHANNEL_DIRS = {"R": "R", "G": "G", "B": "B", "NIR": "NIR", "RE": "RE"}
GT_PATTERN = "{map}_{tile}_GroundTruth_iMap.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    for sub in ("images/rgb", "images/nir", "images/re", "masks"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for m in MAPS:
        tile_dir = src / m / "tile"
        for r_path in sorted((tile_dir / CHANNEL_DIRS["R"]).glob("*.png")):
            tile = r_path.stem
            gt = src / m / "groundtruth" / GT_PATTERN.format(map=m, tile=tile)
            paths = {c: tile_dir / d / f"{tile}.png" for c, d in CHANNEL_DIRS.items()}
            if not gt.exists() or not all(p.exists() for p in paths.values()):
                continue  # nettoyage : tuile incomplète
            band = {c: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for c, p in paths.items()}
            mask = cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE)
            if mask.max() == 0 and band["R"].max() == 0:
                continue  # tuile entièrement noire (coin de l'orthomosaïque)
            sid = f"{m}_{tile}"
            cv2.imwrite(str(dst / "images/rgb" / f"{sid}.png"), np.dstack([band["B"], band["G"], band["R"]]))
            cv2.imwrite(str(dst / "images/nir" / f"{sid}.png"), band["NIR"])
            cv2.imwrite(str(dst / "images/re" / f"{sid}.png"), band["RE"])
            cv2.imwrite(str(dst / "masks" / f"{sid}.png"), np.clip(mask, 0, 2).astype(np.uint8))
            n += 1
    print("WeedMap prêt :", n, "tuiles")


if __name__ == "__main__":
    main()
