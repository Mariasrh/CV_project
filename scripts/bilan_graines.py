"""Tableaux et figures sur toutes les graines : scores moyens, stabilité, entraînement, plante/sol sur CWFID, robustesse et seuil YOLO.

    python scripts/bilan_graines.py        (lit results/ et figures/robustesse/robustesse.csv, écrit figures/bilan/)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noms import nom

OUT = Path("figures/bilan")
MAIN = ["yolo11seg_rnr", "unetpp_rnr", "unet_rnr", "deeplab_rnr", "segformer_rnr"]
ABL = ["unet_rgb_ce", "unet_rgbn_ce", "unet_rgb_wce", "unet_rgbn_wce"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, train = [], []
    for f in sorted(Path("results").glob("*/seed*/metrics_*.json")):
        ds, model = f.parent.parent.name.split("_", 1)
        test, m = f.stem.replace("metrics_", ""), json.loads(f.read_text())
        cm = np.loadtxt(f.with_name(f"confusion_{test}.csv"), delimiter=",")
        v = cm[1:, 1:].sum()
        rows.append({"entraîné sur": ds, "test": test, "modèle": model, "graine": int(f.parent.name[4:]), **m,
                     "IoU_plante": v / (cm.sum() - cm[0, 0]), "culture_vers_adventice": cm[1, 2] / cm[1].sum(),
                     "adventice_vers_culture": cm[2, 1] / cm[2].sum(), "adventice_vers_sol": cm[2, 0] / cm[2].sum()})
        if test == ds:
            t = dict(x.split("=") for x in (f.parent / "train_time.txt").read_text().split())
            train.append({"entraîné sur": ds, "modèle": model, "graine": rows[-1]["graine"], "époques": len(pd.read_csv(f.parent / "history.csv")), **t})
    df = pd.DataFrame(rows).drop(columns=["dataset", "split", "seed"], errors="ignore")
    df.to_csv(OUT / "scores_par_graine.csv", index=False)
    pd.DataFrame(train).to_csv(OUT / "entrainement.csv", index=False)
    cols = [c for c in df.columns if c not in ("entraîné sur", "test", "modèle", "graine")]
    df[cols] = df[cols].astype(float)
    g = df.groupby(["entraîné sur", "test", "modèle"])[cols].agg(["mean", "std"])
    g.to_csv(OUT / "scores_moyens.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)  # stabilité : une ligne par graine
    for ax, (ds, models, title) in zip(axes, (("sugarbeets", MAIN, "Sugar Beets : modèles"), ("weedmap", MAIN, "WeedMap : modèles"), ("sugarbeets", ABL, "Sugar Beets : ablation (U-Net)"))):
        p = df[(df["entraîné sur"] == ds) & (df["test"] == ds)].pivot(index="modèle", columns="graine", values="mIoU")
        p = p.reindex([m for m in models if m in p.index])
        for s in p:
            ax.plot(range(len(p)), p[s], "o-", label=f"graine {s}")
        ax.plot(range(len(p)), p.mean(axis=1), "k_", ms=22, mew=2, label="moyenne")
        ax.set_xticks(range(len(p)))
        ax.set_xticklabels([nom(m).replace(" + ", "\n+ ") for m in p.index], fontsize=8)
        ax.set(title=title, ylabel="mIoU (test)", ylim=(0.5, 0.85))
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "stabilite_graines.png", dpi=200)
    plt.close()

    r = Path("figures/robustesse/robustesse.csv")
    if r.exists():
        d = pd.read_csv(r)
        base = {"luminosité": 1.0}
        fig, axes = plt.subplots(1, d["perturbation"].nunique(), figsize=(18, 4), sharey=True)
        for ax, (k, q) in zip(axes, d.groupby("perturbation", sort=False)):
            for m, z in q.groupby("modèle"):
                z = z.sort_values("niveau")
                ax.plot(z["niveau"], z["mIoU"], "o-", label=nom(m))
            ax.axvline(next((v for b, v in base.items() if k.startswith(b)), 0), color="gray", ls=":", lw=1)
            ax.set(xlabel=k, title=k.split(" (")[0], ylim=(0, 1))
        axes[0].set_ylabel("mIoU")
        axes[0].legend(fontsize=8)
        fig.suptitle("Sugar Beets, 60 images de test, graine 42. Pointillés = image d'origine")
        plt.tight_layout()
        plt.savefig("figures/robustesse/robustesse.png", dpi=200)
        plt.close()

    y = sorted(Path("results").glob("sugarbeets_yolo11seg_rnr/seed*/seuils_validation.csv"))
    if y:
        d = pd.concat([pd.read_csv(f).assign(g=f.parent.name) for f in y])
        fig, ax = plt.subplots(figsize=(7, 4))
        for c, label in (("mIoU", "mIoU"), ("F1_culture", "F1 culture"), ("F1_adventice", "F1 adventice")):
            s = d.groupby("seuil")[c].agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3, label=label)
        ax.set(xlabel="Seuil de confiance", ylabel="Score (pixels)", ylim=(0, 1), title=f"YOLO11n-seg, validation de Sugar Beets ({len(y)} graines)")
        ax.legend()
        plt.tight_layout()
        plt.savefig("figures/yolo/f1_selon_seuil.png", dpi=200)
        plt.close()
        maps = pd.DataFrame([json.loads(f.with_name("map_test.json").read_text()) for f in y])
        maps.to_csv("figures/yolo/map_test.csv", index=False)
        pd.concat([pd.read_csv(f) for f in y]).to_csv("figures/yolo/seuils_validation.csv", index=False)
        print(maps.round(3).to_string(), [json.loads(f.with_name("seuil.json").read_text()) for f in y])
    show = ["mIoU", "IoU_sol", "IoU_culture", "IoU_adventice", "IoU_plante", "precision_culture", "recall_culture", "F1_culture", "precision_adventice", "recall_adventice", "F1_adventice",
            "culture_vers_adventice", "adventice_vers_culture", "adventice_vers_sol", "inference_ms_per_tile", "peak_gpu_mem_MB", "params"]
    with pd.option_context("display.width", 250):
        for c in show:
            print(c, "\n", g[c].round(3).to_string())
        print(df[df["test"] != "cwfid"].pivot_table(index=["entraîné sur", "modèle"], columns="graine", values=["mIoU", "IoU_adventice", "inference_ms_per_tile"]).round(3).to_string())
        print(pd.DataFrame(train).to_string())


if __name__ == "__main__":
    main()
