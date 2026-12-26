"""Tableau et diagramme en barres de la répartition des classes par ensemble (exigence du guide),
plus les fréquences à copier dans `class_freq` des configs (module B).

    python scripts/class_stats.py --split splits/sugarbeets.json --root data/sugarbeets --out results/class_stats
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["sol", "culture", "adventice"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/class_stats")
    a = ap.parse_args()
    split = json.loads(Path(a.split).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("train", "val", "test"):
        counts, with_class = np.zeros(3, np.int64), np.zeros(3, np.int64)
        for sid in split[name]:
            m = cv2.imread(str(Path(a.root) / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
            c = np.bincount(m.ravel(), minlength=3)[:3]
            counts += c
            with_class += (c > 0)
        freq = counts / counts.sum()
        rows.append({"ensemble": name, "images": len(split[name]),
                     **{f"pixels_{k}": int(v) for k, v in zip(CLASSES, counts)},
                     **{f"part_{k}_%": round(float(100 * f), 3) for k, f in zip(CLASSES, freq)},
                     **{f"images_avec_{k}": int(v) for k, v in zip(CLASSES, with_class)}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "class_stats.csv", index=False)
    print(df.to_string(index=False))
    train_freq = [r for r in rows if r["ensemble"] == "train"][0]
    print("class_freq pour les configs :", [round(float(train_freq[f"part_{k}_%"]) / 100, 5) for k in CLASSES])

    ax = df.set_index("ensemble")[[f"part_{k}_%" for k in CLASSES]].plot.bar(figsize=(7, 4))
    ax.set_ylabel("Part des pixels (%)")
    ax.set_xlabel("Ensemble")
    ax.set_title("Répartition des classes par ensemble")
    ax.legend(CLASSES)
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=200)


if __name__ == "__main__":
    main()
