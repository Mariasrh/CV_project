"""Figures de la partie « données » du guide : images brutes avec annotations, puis augmentations.

    python scripts/data_figures.py --dataset sugarbeets --root data/sugarbeets --split splits/sugarbeets.json --out figures/donnees
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import load_sample, train_transforms  # noqa: E402


def overlay(img, mask):
    out = img.copy()
    out[mask == 1], out[mask == 2] = (0, 1, 0), (1, 0, 0)
    return 0.4 * img + 0.6 * out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--out", default="figures/donnees")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(0), np.random.seed(0)
    ids = json.loads(Path(a.split).read_text())["train"]

    def plants(sid):  # images qui contiennent les deux classes, si possible
        m = cv2.imread(str(Path(a.root) / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        return min((m == 1).sum(), (m == 2).sum())

    pool = [ids[i] for i in np.unique(np.linspace(0, len(ids) - 1, 40).astype(int))]
    chosen = sorted(sorted(pool, key=plants)[-3:])
    ch = "rnr" if a.dataset == "cwfid" else "rgb"
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for k, sid in enumerate(chosen):
        x, y = load_sample(Path(a.root), a.dataset, sid, ch)
        ax[0, k].imshow(x)
        ax[0, k].set_title(sid, fontsize=8)
        ax[1, k].imshow(overlay(x, y))
    fig.suptitle(f"{a.dataset}, entraînement : images brutes et annotations (vert = culture, rouge = adventice)")
    for v in ax.ravel():
        v.axis("off")
    plt.tight_layout()
    plt.savefig(out / f"{a.dataset}_annotations.png", dpi=150)
    plt.close()

    x, y = load_sample(Path(a.root), a.dataset, chosen[-1], ch)
    tf = train_transforms(a.tile)
    fig, ax = plt.subplots(1, 5, figsize=(18, 4))
    ax[0].imshow(overlay(x, y))
    ax[0].set_title("Avant (image entière)")
    for v in ax[1:]:
        o = tf(image=x, mask=y)
        v.imshow(np.clip(overlay(o["image"], o["mask"]), 0, 1))
        v.set_title("Après augmentation")
    for v in ax:
        v.axis("off")
    plt.tight_layout()
    plt.savefig(out / f"{a.dataset}_augmentations.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
