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

from noms import nom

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
    ap.add_argument("--temps-graines", type=int, nargs="*",
                    help="graines dont le temps d'inférence est gardé (à limiter à celles mesurées sur la même machine)")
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
    cols = ["mIoU", "mDice"] + [f"IoU_{c}" for c in CLASSES] + [f"F1_{c}" for c in CLASSES] + [f"precision_{c}" for c in CLASSES] + [f"recall_{c}" for c in CLASSES] + ["inference_ms_per_tile", "peak_gpu_mem_MB"]
    df[cols] = df[cols].astype(float)
    if a.temps_graines:
        df.loc[~df["seed"].isin(a.temps_graines), "inference_ms_per_tile"] = np.nan
    summ = df.groupby("modèle")[cols].agg(["mean", "std"]).round(4)
    summ[("graines", "")] = df.groupby("modèle").size()
    summ[("paramètres", "")] = df.groupby("modèle")["params"].first()
    summ.to_csv(out / "summary.csv")
    print(summ[["mIoU", "graines"]])
    models = list(summ.index)

    # 1. Courbes d'apprentissage : une ligne par modèle (perte, mIoU, taux d'apprentissage)
    semantic = [m for m in models if (runs[m][0] / "history.csv").exists()
                and "val_mIoU" in pd.read_csv(runs[m][0] / "history.csv").columns]
    if semantic:
        fig, axes = plt.subplots(len(semantic), 3, figsize=(15, 3.6 * len(semantic)), squeeze=False)
        for ax, model in zip(axes, semantic):
            hs = [pd.read_csv(r / "history.csv") for r in runs[model]]
            n = min(map(len, hs))  # époques communes à toutes les graines
            for axis, cols in ((ax[0], ("train_loss", "val_loss")), (ax[1], ("train_mIoU", "val_mIoU")), (ax[2], ("lr",))):
                for col, color in zip(cols, ("tab:blue", "tab:orange")):
                    for h in hs:
                        axis.plot(h["epoch"], h[col], color=color, alpha=0.25, lw=0.8)
                    v = np.stack([h[col].values[:n] for h in hs])
                    e = np.arange(1, n + 1)
                    axis.plot(e, v.mean(0), color=color, label={"t": "entraînement", "v": "validation", "l": "taux"}[col[0]])
                    axis.fill_between(e, v.mean(0) - v.std(0), v.mean(0) + v.std(0), color=color, alpha=0.2)
                for h in hs:  # époque retenue sur la validation
                    axis.axvline(h.loc[h["val_mIoU"].idxmax(), "epoch"], color="gray", ls=":", lw=1)
                axis.set_xlabel("Époque")
            ax[0].set(ylabel="Perte", title=f"{nom(model)} : perte")
            ax[1].set(ylabel="mIoU", title=f"{nom(model)} : mIoU", ylim=(0, 1))
            ax[2].set(ylabel="Taux d'apprentissage", title=f"{nom(model)} : taux d'apprentissage")
            ax[1].legend()
        fig.suptitle("Trait = moyenne des graines, bande = ± écart-type, pointillés = époque retenue")
        plt.tight_layout()
        plt.savefig(out / "courbes_apprentissage.png", dpi=200)
        plt.close()
    for model in models:  # YOLO : pertes et métrique propres à Ultralytics
        hs = [pd.read_csv(r / "history.csv").rename(columns=str.strip) for r in runs[model] if (r / "history.csv").exists()]
        if not hs or "train/seg_loss" not in hs[0]:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        for h in hs:
            ax[0].plot(h["epoch"], h["train/seg_loss"], color="tab:blue", label="entraînement")
            ax[0].plot(h["epoch"], h["val/seg_loss"], color="tab:orange", label="validation")
            ax[1].plot(h["epoch"], h["metrics/mAP50-95(M)"], color="tab:orange", label="validation")
        ax[0].set(xlabel="Époque", ylabel="Perte des masques", title=f"{nom(model)} : perte")
        ax[1].set(xlabel="Époque", ylabel="mAP50-95 des masques", title=f"{nom(model)} : mAP")
        ax[0].legend(*[x[:2] for x in ax[0].get_legend_handles_labels()])
        plt.tight_layout()
        plt.savefig(out / f"courbes_{model}.png", dpi=200)
        plt.close()

    # 2. IoU par classe
    x = np.arange(len(CLASSES))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, model in enumerate(models):
        ax.bar(x + i * w, [summ.loc[model, (f"IoU_{c}", "mean")] for c in CLASSES], w,
               yerr=[summ.loc[model, (f"IoU_{c}", "std")] for c in CLASSES], label=nom(model), capsize=3)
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
                 xlabel="Prédit", ylabel="Vrai", title=nom(model))
    plt.tight_layout()
    plt.savefig(out / "matrices_confusion.png", dpi=200)
    plt.close()

    # 4. Performance en fonction du temps d'inférence
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in models:
        ax.errorbar(summ.loc[model, ("inference_ms_per_tile", "mean")], summ.loc[model, ("mIoU", "mean")],
                    yerr=summ.loc[model, ("mIoU", "std")], fmt="o", capsize=3)
        ax.annotate(nom(model), (summ.loc[model, ("inference_ms_per_tile", "mean")], summ.loc[model, ("mIoU", "mean")]),
                    textcoords="offset points", xytext=(6, 4))
    ax.margins(x=0.25, y=0.15)
    ax.set(xlabel="Temps d'inférence (ms par tuile 512×512)", ylabel="mIoU (test)", title="Performance vs temps d'inférence")
    plt.tight_layout()
    plt.savefig(out / "miou_vs_temps.png", dpi=200)
    plt.close()

    # 5. Exemples du meilleur au pire (mIoU par image du meilleur modèle) et cartes d'erreurs
    pred_dirs = {m: runs[m][0] / f"predictions_{a.dataset}" for m in models}
    best = summ[("mIoU", "mean")].idxmax()

    def read(path, flag=cv2.IMREAD_GRAYSCALE):
        im = cv2.imread(str(path), flag)
        if im is None:
            raise FileNotFoundError(path)
        return im

    def image_miou(sid):
        gt, p = read(Path(a.data_root) / "masks" / f"{sid}.png"), read(pred_dirs[best] / f"{sid}.png")
        ok = gt < 3
        ious = [((p == c) & (gt == c)).sum() / ((p == c) | (gt == c))[ok].sum() for c in range(3) if (((p == c) | (gt == c)) & ok).any()]
        return float(np.mean(ious))

    ids = [p.stem for p in pred_dirs[best].glob("*.png")]
    ranking = pd.Series({i: image_miou(i) for i in ids}).sort_values(ascending=False)
    ranking.rename("mIoU").to_csv(out / f"miou_par_image_{best}.csv", index_label="image")
    ids = [ranking.index[i] for i in np.unique(np.linspace(0, len(ranking) - 1, 4).astype(int))]
    fig, axes = plt.subplots(len(ids), 3 + len(models), figsize=(3 * (3 + len(models)), 2.5 * len(ids)), squeeze=False)
    for r, sid in enumerate(ids):
        img_dir = Path(a.data_root) / "images"
        img_dir = img_dir / "rgb" if (img_dir / "rgb").exists() else img_dir  # Sugar Beets, WeedMap
        img = read(img_dir / f"{sid}.png", cv2.IMREAD_COLOR)[:, :, ::-1]
        gt = read(Path(a.data_root) / "masks" / f"{sid}.png")
        void = gt > 2
        colored = COLORS[np.where(void, 0, gt)]
        colored[void] = 0
        panels = [(f"Image (mIoU {ranking[sid]:.2f})", img), ("Vérité terrain", colored)]
        preds = {m: read(pred_dirs[m] / f"{sid}.png") for m in models}
        for m, p in preds.items():  # hors de la carte (WeedMap) : pixels ignorés, en noir
            shown = COLORS[p]
            shown[void] = 0
            panels.append((nom(m), shown))
        err, p = np.full((*gt.shape, 3), 235, np.uint8), preds[best]
        err[(gt == 0) & (p > 0)] = (240, 140, 0)               # faux positif : plante prédite sur du sol
        err[(gt > 0) & (p == 0)] = (30, 90, 220)               # faux négatif : plante manquée
        err[(gt > 0) & (p > 0) & (gt != p)] = (170, 30, 160)   # confusion culture / adventice
        err[void] = 0
        panels.append((f"Erreurs de {nom(best)}", err))
        for c, (title, im) in enumerate(panels):
            axes[r, c].imshow(im)
            axes[r, c].set_title(title if r == 0 or c == 0 else "", fontsize=9)
            axes[r, c].axis("off")
    fig.suptitle(f"{a.dataset}, test. Marron = sol, vert = culture, rouge = adventice. "
                 "Erreurs : orange = faux positif, bleu = faux négatif, violet = classes confondues")
    plt.tight_layout()
    plt.savefig(out / "exemples_predictions.png", dpi=150)
    plt.close()
    print("Figures dans", out)


if __name__ == "__main__":
    main()
