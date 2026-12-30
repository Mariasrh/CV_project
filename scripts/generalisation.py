"""Étude de généralisation (guide, partie 4) : mêmes poids évalués sur A puis sur CWFID, sans réentraînement.

A = Sugar Beets ou WeedMap (test), B = CWFID (test officiel sans l'image 028). Aucun seuil n'est ajusté sur B.

    python scripts/generalisation.py --save /content/drive/MyDrive/CV_project --out figures/generalisation

Écrit metrics_cwfid.json dans chaque dossier de résultats, puis generalisation.csv et generalisation.png.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from noms import nom

COLS = ["mIoU", "IoU_sol", "IoU_culture", "IoU_adventice", "mDice"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="dossier de sauvegarde (Google Drive) où recopier les résultats")
    ap.add_argument("--out", default="figures/generalisation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg_path in sorted(Path("results").glob("*_rnr/seed*/config.yaml")):
        run, cfg = cfg_path.parent, yaml.safe_load(cfg_path.read_text())
        if not (run / f"metrics_{cfg['dataset']}.json").exists():
            continue
        if not (run / "best.pt").exists() and not (run / "metrics_cwfid.json").exists():
            continue  # sans les poids, seuls les scores déjà calculés sont repris
        if not (run / "metrics_cwfid.json").exists():
            mod = "src.yolo_evaluate" if cfg["model"].startswith("yolo") else "src.evaluate"
            subprocess.run([sys.executable, "-m", mod, "--config", str(cfg_path), "--seed", str(cfg["seed"]),
                            "--eval-config", "configs/test_cwfid.yaml"], check=True, stdout=subprocess.DEVNULL)
            if a.save:
                shutil.copytree(run, Path(a.save) / "results" / run.relative_to("results"), dirs_exist_ok=True)
        for role, ds in (("A", cfg["dataset"]), ("B", "cwfid")):
            m = json.loads((run / f"metrics_{ds}.json").read_text())
            rows.append({"entraîné sur": cfg["dataset"], "modèle": cfg["name"].split("_", 1)[1].replace("_rnr", ""),
                         "graine": cfg["seed"], "test": role, **{c: m[c] for c in COLS}})
        print("évalué :", run, flush=True)
    if not rows:
        raise SystemExit("Aucun modèle *_rnr entraîné : lancer d'abord les notebooks 1 et 2.")
    df = pd.DataFrame(rows)
    df.to_csv(out / "generalisation_par_graine.csv", index=False)
    g = df.groupby(["entraîné sur", "modèle", "test"])[COLS].agg(["mean", "std"]).round(4)
    g.to_csv(out / "generalisation.csv")
    print(g["mIoU"].unstack("test"))
    keys = list(dict.fromkeys(zip(df["entraîné sur"], df["modèle"])))
    fig, axes = plt.subplots(1, 3, figsize=(19, 4), sharey=True)
    for ax, col in zip(axes, ("mIoU", "IoU_culture", "IoU_adventice")):
        for k, (role, label) in enumerate((("A", "A : dataset d'entraînement (test)"), ("B", "B : CWFID, sans réentraînement"))):
            mean = [g.loc[(*key, role), (col, "mean")] for key in keys]
            std = np.nan_to_num([g.loc[(*key, role), (col, "std")] for key in keys])
            ax.bar(np.arange(len(keys)) + 0.4 * k, mean, 0.4, yerr=std, capsize=3, label=label)
        ax.set_xticks(np.arange(len(keys)) + 0.2)
        ax.set_xticklabels([f"{nom(m)}\n{d}" for d, m in keys], fontsize=7)
        ax.set(title=f"{col} (moyenne ± écart-type)", ylim=(0, 1))
    axes[0].set_ylabel("IoU")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "generalisation.png", dpi=200)


if __name__ == "__main__":
    main()
