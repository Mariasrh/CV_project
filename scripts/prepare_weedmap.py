"""Convertit les tuiles WeedMap RedEdge-M (cartes 000 à 004, Rheinbach) au format du projet.

Entrée (archive officielle « Tiles / RedEdge ») :
    <src>/**/XXX/tile/{R,G,B,NIR,RE}/frameYYYY.png
    <src>/**/XXX/groundtruth/XXX_frameYYYY_GroundTruth_color.png   (noir = fond, vert = culture, rouge = adventice)
    <src>/**/XXX/mask/frameYYYY.png                                (255 = hors de la carte)

Piège : dans les fichiers « iMap », la culture est codée 10000 (16 bits) et non 1 comme l'indique la documentation.
On lit donc les masques en couleur, sans ambiguïté.

Sortie : <dst>/images/{rgb,nir,re}, <dst>/masks, id = XXX_frameYYYY (0 sol, 1 culture, 2 adventice, 255 hors carte).

    python scripts/prepare_weedmap.py --src <dossier extrait> --dst data/weedmap
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

MAPS = ["000", "001", "002", "003", "004"]  # RedEdge-M uniquement (betteraves, avec canal bleu)
BANDS = ["R", "G", "B", "NIR", "RE"]


def convert(color_bgr: np.ndarray, name: str = "") -> np.ndarray:
    b, g, r = (color_bgr[:, :, i] > 127 for i in range(3))
    crop, weed = g & ~r & ~b, r & ~g & ~b
    if ((b | g | r) & ~crop & ~weed).mean() > 0.001:
        raise SystemExit(f"{name} : couleurs inattendues dans le masque")
    mask = np.zeros(color_bgr.shape[:2], np.uint8)
    mask[crop], mask[weed] = 1, 2
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    for sub in ("images/rgb", "images/nir", "images/re", "masks"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    for m in MAPS:
        dirs = [d.parents[1] for d in src.glob(f"**/{m}/tile/R") if "__MACOSX" not in d.parts]
        if not dirs:
            raise SystemExit(f"Carte {m} introuvable dans {src}")
        root, count = dirs[0], 0
        for r_path in sorted((root / "tile/R").glob("*.png")):
            tile = r_path.stem
            gt = root / "groundtruth" / f"{m}_{tile}_GroundTruth_color.png"
            paths = {c: root / "tile" / c / f"{tile}.png" for c in BANDS}
            if not gt.exists() or not all(p.exists() for p in paths.values()):
                skipped += 1  # nettoyage : tuile incomplète
                continue
            band = {c: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for c, p in paths.items()}
            mask = convert(cv2.imread(str(gt), cv2.IMREAD_COLOR), gt.name)
            outside = cv2.imread(str(root / "mask" / f"{tile}.png"), cv2.IMREAD_GRAYSCALE)
            outside = outside == 255 if outside is not None else sum(b.astype(int) for b in band.values()) == 0
            mask[outside & (mask == 0)] = 255
            if (mask != 255).mean() < 0.05:
                skipped += 1  # tuile presque entièrement hors de la carte
                continue
            sid = f"{m}_{tile}"
            cv2.imwrite(str(dst / "images/rgb" / f"{sid}.png"), np.dstack([band["B"], band["G"], band["R"]]))
            cv2.imwrite(str(dst / "images/nir" / f"{sid}.png"), band["NIR"])
            cv2.imwrite(str(dst / "images/re" / f"{sid}.png"), band["RE"])
            cv2.imwrite(str(dst / "masks" / f"{sid}.png"), mask)
            count += 1
        print(f"  carte {m} : {count} tuiles")
        n += count
    print(f"WeedMap prêt : {n} tuiles ({skipped} écartées)")


if __name__ == "__main__":
    main()
