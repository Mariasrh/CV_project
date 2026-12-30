"""Tableau récapitulatif et figures pour le rapport, à partir de results/.

    python scripts/make_figures.py --prefix cwfid_ --dataset cwfid --out figures/cwfid

Produit : summary.csv (moyenne ± écart-type par modèle), per_seed.csv, courbes d'apprentissage,
IoU par classe, matrices de confusion, mIoU en fonction du temps d'inférence, exemples de prédictions.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["sol", "culture", "adventice"]
COLORS = np.array([[60, 45, 30], [40, 170, 60], [220, 50, 50]], np.uint8)  # sol, culture, adventice (RVB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", default="cwfid_")
    ap.add_argument("--dataset", default="cwfid")
    ap.add_argument("--data-root", default="data/cwfid")
    ap.add_argument("--out", default="figures/cwfid")
    ap.add_argument("--only", nargs="*", help="noms des expériences à garder, sans le préfixe (ex. unet_rgb unetpp_rgb)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, runs = [], {}
    for mfile in sorted(Path(a.results).glob(f"{a.prefix}*/seed*/metrics_{a.dataset}.json")):
        m = json.loads(mfile.read_text())
        model = mfile.parent.parent.name.replace(a.prefix, "")
        if a.only and model not in a.only:
            continue
        rows.append({"modèle": model, **m})
        runs.setdefault(model, []).append(mfile.parent)
    if not rows:
        raise SystemExit("Aucun résultat trouvé.")
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    cols = ["mIoU", "mDice"] + [f"IoU_{c}" for c in CLASSES] + [f"F1_{c}" for c in CLASSES] + ["inference_ms_per_tile"]
    summ = df.groupby("modèle")[cols].agg(["mean", "std"]).round(4)
    summ["graines"] = df.groupby("modèle").size()
    summ["paramètres"] = df.groupby("modèle")["params"].first()
    summ.to_csv(out / "summary.csv")
    print(summ[["mIoU", "graines"]])
    models = list(summ.index)

    # 1. Courbes d'apprentissage (moyenne ± écart-type sur les graines)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for model in models:
        hs = [pd.read_csv(r / "history.csv") for r in runs[model]]
        key = "val_mIoU" if "val_mIoU" in hs[0] else None
        if key is None:  # YOLO : colonnes Ultralytics
            continue
        n = min(len(h) for h in hs)
        for col, axis in (("train_loss", ax[0]), (key, ax[1])):
            v = np.stack([h[col].values[:n] for h in hs])
            x = np.arange(1, n + 1)
            axis.plot(x, v.mean(0), label=model)
            axis.fill_between(x, v.mean(0) - v.std(0), v.mean(0) + v.std(0), alpha=0.2)
    ax[0].set(xlabel="Époque", ylabel="Perte d'entraînement", title="Perte (moyenne ± écart-type)")
    ax[1].set(xlabel="Époque", ylabel="mIoU de validation", title="mIoU de validation (moyenne ± écart-type)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(out / "courbes_apprentissage.png", dpi=200)
    plt.close()

    # 2. IoU par classe
    x = np.arange(len(CLASSES))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, model in enumerate(models):
        ax.bar(x + i * w, [summ.loc[model, (f"IoU_{c}", "mean")] for c in CLASSES], w,
               yerr=[summ.loc[model, (f"IoU_{c}", "std")] for c in CLASSES], label=model, capsize=3)
    ax.set_xticks(x + w * (len(models) - 1) / 2)
    ax.set_xticklabels(CLASSES)
    ax.set(ylabel="IoU (test)", title=f"IoU par classe – {a.dataset} (moyenne ± écart-type)", ylim=(0, 1))
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "iou_par_classe.png", dpi=200)
    plt.close()

    # 3. Matrices de confusion (somme des graines, normalisées par ligne)
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
    for axis, model in zip(np.atleast_1d(axes), models):
        cm = sum(np.loadtxt(r / f"confusion_{a.dataset}.csv", delimiter=",") for r in runs[model])
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        axis.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                axis.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black")
        axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
                 xlabel="Prédit", ylabel="Vrai", title=model)
    plt.tight_layout()
    plt.savefig(out / "matrices_confusion.png", dpi=200)
    plt.close()

    # 4. Performance en fonction du temps d'inférence
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in models:
        ax.errorbar(summ.loc[model, ("inference_ms_per_tile", "mean")], summ.loc[model, ("mIoU", "mean")],
                    yerr=summ.loc[model, ("mIoU", "std")], fmt="o", capsize=3)
        ax.annotate(model, (summ.loc[model, ("inference_ms_per_tile", "mean")], summ.loc[model, ("mIoU", "mean")]),
                    textcoords="offset points", xytext=(6, 4))
    ax.set(xlabel="Temps d'inférence (ms par tuile 512×512)", ylabel="mIoU (test)", title="Performance vs temps d'inférence")
    plt.tight_layout()
    plt.savefig(out / "miou_vs_temps.png", dpi=200)
    plt.close()

    # 5. Exemples : image, vérité terrain, prédiction de chaque modèle (graine 17)
    pred_dirs = {m: runs[m][0] / f"predictions_{a.dataset}" for m in models}
    ids = sorted(p.stem for p in next(iter(pred_dirs.values())).glob("*.png"))
    ids = [ids[i] for i in np.unique(np.linspace(0, len(ids) - 1, 3).astype(int))]  # réparties sur le test
    fig, axes = plt.subplots(len(ids), 2 + len(models), figsize=(3 * (2 + len(models)), 2.4 * len(ids)))
    axes = np.atleast_2d(axes)
    for r, sid in enumerate(ids):
        img_dir = Path(a.data_root) / "images"
        img_dir = img_dir / "rgb" if (img_dir / "rgb").exists() else img_dir  # Sugar Beets, WeedMap
        img = cv2.imread(str(img_dir / f"{sid}.png"))[:, :, ::-1]
        gt = cv2.imread(str(Path(a.data_root) / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        panels = [("Image", img), ("Vérité terrain", COLORS[gt])]
        for m in models:
            p = cv2.imread(str(pred_dirs[m] / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
            panels.append((m, COLORS[p]))
        for c, (title, im) in enumerate(panels):
            axes[r, c].imshow(im)
            axes[r, c].set_title(f"{title}" if r == 0 else "")
            axes[r, c].axis("off")
    fig.suptitle("Marron = sol, vert = culture, rouge = adventice")
    plt.tight_layout()
    plt.savefig(out / "exemples_predictions.png", dpi=150)
    plt.close()
    print("Figures dans", out)


if __name__ == "__main__":
    main()
