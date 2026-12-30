"""Performances selon le type d'image (guide, partie 5), à partir des prédictions déjà enregistrées (aucun GPU).

- petits, moyens et grands objets : tiers des surfaces des plantes du test, par classe. Une plante est « trouvée »
  si au moins la moitié de ses pixels reçoit la bonne classe (rappel par objet) ;
- scènes simples / complexes : moins ou plus d'objets annotés que la médiane du test ;
- éclairage : images plus sombres ou plus claires que la médiane du test (canal rouge) ;
- journée (Sugar Beets).

    python scripts/analyse_objets.py --prefix sugarbeets_ --dataset sugarbeets --out figures/analyse_sugarbeets
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noms import nom  # noqa: E402
from src.metrics import ConfusionMatrix  # noqa: E402

MIN_OBJ = 20  # pixels, comme dans class_stats.py
SIZES = ["petits", "moyens", "grands"]


def read(path, flag=cv2.IMREAD_GRAYSCALE):
    im = cv2.imread(str(path), flag)
    if im is None:
        raise FileNotFoundError(path)
    return im


def brightness(root, sid) -> float:
    d = root / "images"
    im = read((d / "rgb" if (d / "rgb").exists() else d) / f"{sid}.png", cv2.IMREAD_COLOR)[:, :, 2]
    return float(im[im > 0].mean()) if (im > 0).any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    root, out = Path(a.data_root or f"data/{a.dataset}"), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [p.parent for p in sorted(Path(a.results).glob(f"{a.prefix}*/seed*/metrics_{a.dataset}.json"))]
    runs = [r for r in runs if not a.only or r.parent.name.replace(a.prefix, "") in a.only]
    if not runs:
        raise SystemExit("Aucun résultat trouvé.")
    ids = sorted(p.stem for p in (runs[0] / f"predictions_{a.dataset}").glob("*.png"))

    gts, objs, scenes = {}, [], []
    for sid in ids:
        gt = gts[sid] = read(root / "masks" / f"{sid}.png")
        n = 0
        for c, name in ((1, "culture"), (2, "adventice")):
            _, lab, st, _ = cv2.connectedComponentsWithStats((gt == c).astype(np.uint8), connectivity=8)
            for k in range(1, len(st)):
                if st[k, cv2.CC_STAT_AREA] >= MIN_OBJ:
                    x, y, w, h, area = st[k]
                    objs.append({"image": sid, "classe": name, "c": c, "surface": int(area),
                                 "box": (y, y + h, x, x + w), "m": lab[y:y + h, x:x + w] == k})
                    n += 1
        scenes.append({"image": sid, "objets": n, "clarte": brightness(root, sid), "jour": sid.split("__")[0]})
    objs, scenes = pd.DataFrame(objs), pd.DataFrame(scenes).set_index("image")
    limits = {}
    for name, g in objs.groupby("classe"):
        q1, q2 = g["surface"].quantile([1 / 3, 2 / 3])
        limits[name] = (q1, q2)
        objs.loc[g.index, "taille"] = np.where(g["surface"] <= q1, SIZES[0], np.where(g["surface"] <= q2, SIZES[1], SIZES[2]))
    scenes["scène"] = np.where(scenes["objets"] > scenes["objets"].median(), "complexe", "simple")
    scenes["éclairage"] = np.where(scenes["clarte"] > scenes["clarte"].median(), "clair", "sombre")

    size_rows, scene_rows = [], []
    groups = ["scène", "éclairage"] + (["jour"] if scenes["jour"].nunique() < 10 else [])
    for run in runs:
        model, seed = run.parent.name.replace(a.prefix, ""), int(run.name[4:])
        preds = {s: read(run / f"predictions_{a.dataset}" / f"{s}.png") for s in ids}
        hit = [float((preds[o.image][o.box[0]:o.box[1], o.box[2]:o.box[3]][o.m] == o.c).mean()) >= 0.5 for o in objs.itertuples()]
        for (cl, t), g in objs.assign(hit=hit).groupby(["classe", "taille"]):
            size_rows.append({"modèle": model, "graine": seed, "classe": cl, "taille": t, "objets": len(g), "rappel_objets": g["hit"].mean()})
        for col in groups:
            for val, g in scenes.groupby(col):
                cm = ConfusionMatrix(3)
                for s in g.index:
                    cm.update(preds[s].ravel(), gts[s].ravel())
                sc = cm.scores()
                scene_rows.append({"modèle": model, "graine": seed, "critère": col, "groupe": val, "images": len(g),
                                   **{k: sc[k] for k in ("mIoU", "IoU_culture", "IoU_adventice")}})
    size, scene = pd.DataFrame(size_rows), pd.DataFrame(scene_rows)
    size.to_csv(out / "rappel_par_taille.csv", index=False)
    scene.to_csv(out / "scores_par_type_image.csv", index=False)
    (out / "limites_tailles.txt").write_text("".join(
        f"{c} : petits <= {q1:.0f} px < moyens <= {q2:.0f} px < grands\n" for c, (q1, q2) in limits.items()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, cl in zip(axes, ("culture", "adventice")):
        t = size[size["classe"] == cl].groupby(["taille", "modèle"])["rappel_objets"].agg(["mean", "std"])
        t["mean"].unstack().reindex(SIZES).rename(columns=nom).plot.bar(ax=ax, yerr=t["std"].unstack().reindex(SIZES).rename(columns=nom).fillna(0), capsize=2, rot=0)
        q1, q2 = limits[cl]
        ax.set(title=f"{cl} (petits ≤ {q1:.0f} px, grands > {q2:.0f} px)", xlabel="Taille des plantes",
               ylabel="Part des plantes trouvées", ylim=(0, 1))
        ax.legend(fontsize=7)
    fig.suptitle(f"{a.dataset}, test : rappel par objet selon la taille")
    plt.tight_layout()
    plt.savefig(out / "rappel_par_taille.png", dpi=200)
    plt.close()

    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4), squeeze=False, sharey=True)
    for ax, col in zip(axes[0], groups):
        t = scene[scene["critère"] == col].groupby(["groupe", "modèle"])["mIoU"].agg(["mean", "std"])
        t["mean"].unstack().rename(columns=nom).plot.bar(ax=ax, yerr=t["std"].unstack().rename(columns=nom).fillna(0), capsize=2, rot=0)
        ax.set(title=f"Selon : {col}", xlabel="", ylabel="mIoU", ylim=(0, 1))
        ax.legend(fontsize=7)
    fig.suptitle(f"{a.dataset}, test : mIoU selon le type d'image")
    plt.tight_layout()
    plt.savefig(out / "scores_par_type_image.png", dpi=200)
    plt.close()
    print(size.pivot_table(index=["classe", "taille"], columns="modèle", values="rappel_objets").round(3))
    print(scene.pivot_table(index=["critère", "groupe"], columns="modèle", values="mIoU").round(3))


if __name__ == "__main__":
    main()
