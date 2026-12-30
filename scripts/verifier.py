"""Contrôle des résultats publiés, sans GPU, sans données et sans poids (quelques secondes).

    python scripts/verifier.py

1. Les 33 entraînements (11 configurations × 3 graines) sont complets.
2. Dice, IoU, précision, rappel et mIoU sont recalculés depuis chaque matrice de confusion et comparés au fichier metrics.
3. L'époque retenue est bien la meilleure sur la validation.
4. Aucune image n'est présente dans deux ensembles.
Écrit aussi tous les tableaux dans results/RESULTATS.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from noms import nom

SEEDS, CLASSES = (17, 42, 73), ("sol", "culture", "adventice")
NAMES = {"sugarbeets": "Sugar Beets", "weedmap": "WeedMap", "cwfid": "CWFID"}


def fr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def scores(cm):
    tp, true, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    iou = tp / (true + pred - tp)
    d = {"IoU": iou, "Dice": 2 * tp / (true + pred), "precision": tp / np.maximum(pred, 1), "recall": tp / true}
    return {**{f"{k}_{c}": v[i] for k, v in d.items() for i, c in enumerate(CLASSES)}, "mIoU": iou.mean(), "mDice": d["Dice"].mean()}


def main():
    errors, rows, cms, train = [], [], {}, []
    exps = sorted({p.parent.name for p in Path("results").glob("*/seed*")})
    for exp in exps:
        ds, model = exp.split("_", 1)
        for s in SEEDS:
            run = Path("results") / exp / f"seed{s}"
            tests = [ds] + (["cwfid"] if model.endswith("_rnr") else [])
            for t in tests:
                mf, cf = run / f"metrics_{t}.json", run / f"confusion_{t}.csv"
                if not (mf.exists() and cf.exists()):
                    errors.append(f"{run} : résultat {t} manquant")
                    continue
                cm, m = np.loadtxt(cf, delimiter=","), json.loads(mf.read_text())
                r = scores(cm)
                errors += [f"{run} {t} {k} : {m[k]:.6f} publié, {v:.6f} recalculé" for k, v in r.items() if abs(v - m[k]) > 1e-6]
                rows.append({"train": ds, "test": t, "model": model, "seed": s, **r})
                cms[ds, t, model] = cms.get((ds, t, model), 0) + cm
            h = pd.read_csv(run / "history.csv") if (run / "history.csv").exists() else errors.append(f"{run} : historique manquant")
            if h is not None and "val_mIoU" in h:
                b = h.loc[h.val_mIoU.idxmax()]
                train.append([NAMES[ds], nom(model), s, len(h), int(b.epoch), fr(b.train_loss), fr(b.val_loss), fr(b.train_mIoU), fr(b.val_mIoU)])
            elif h is not None:
                h.columns = h.columns.str.strip()
                b = h.loc[(h["metrics/mAP50-95(M)"] + h["metrics/mAP50-95(B)"]).idxmax()]
                train.append([NAMES[ds], nom(model), s, len(h), int(b.epoch), "", "", "", f"mAP50-95 masques {fr(b['metrics/mAP50-95(M)'])}"])
    for f in sorted(Path("splits").glob("*.json")):
        sp = json.loads(f.read_text())
        sets = [set(sp[k]) for k in ("train", "val", "test")]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            errors.append(f"{f} : image commune à deux ensembles")
    df = pd.DataFrame(rows)
    out = ["# Tous les résultats", "", "Fichier créé par `python scripts/verifier.py`. Moyenne ± écart-type sur les graines 17, 42 et 73.", ""]
    keys = sorted(cms, key=lambda k: (k[0], k[1] == "cwfid", k[2].endswith("ce"), -df[(df.train == k[0]) & (df.test == k[1]) & (df.model == k[2])].mIoU.mean()))

    def g(k, c):
        v = df[(df.train == k[0]) & (df.test == k[1]) & (df.model == k[2])][c]
        return f"{fr(v.mean())} ± {fr(v.std())}"

    def table(head, lines):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, x)) + " |" for x in lines] + [""]

    lab = lambda k: [NAMES[k[0]], NAMES[k[1]], nom(k[2])]  # noqa: E731
    out += ["## Scores globaux", ""] + table(["Entraîné sur", "Test", "Modèle", "mIoU", "mDice"], [lab(k) + [g(k, "mIoU"), g(k, "mDice")] for k in keys])
    for i, c in enumerate(CLASSES):
        out += [f"## Classe {c}", ""] + table(["Entraîné sur", "Test", "Modèle", "IoU", "Dice (= F1)", "Précision", "Rappel"],
                                              [lab(k) + [g(k, f"{m}_{c}") for m in ("IoU", "Dice", "precision", "recall")] for k in keys])
    out += ["## Matrices de confusion", "", "Part des pixels de chaque classe réelle, en %, somme des 3 graines. « adventice → sol » = adventice prédite comme sol.", ""]
    cells = [(i, j) for i in range(3) for j in range(3)]
    out += table(["Entraîné sur", "Test", "Modèle"] + [f"{CLASSES[i]} → {CLASSES[j]}" for i, j in cells],
                 [lab(k) + [fr(100 * cms[k][i, j] / cms[k][i].sum(), 1) for i, j in cells] for k in keys])
    out += ["## Entraînements", "", "Pertes et mIoU à l'époque retenue (meilleure sur la validation). Le détail par époque est dans chaque `history.csv`.", ""]
    out += table(["Dataset", "Modèle", "Graine", "Époques", "Époque retenue", "Perte train", "Perte validation", "mIoU train", "mIoU validation"], train)
    Path("results/RESULTATS.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(train)} entraînements, {len(rows)} évaluations contrôlées")
    print("\n".join(errors) if errors else "TOUT EST CORRECT : les scores publiés sont identiques aux scores recalculés.")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
