"""Test d'un modèle déjà entraîné sur CWFID (20 images, GPU facultatif), puis comparaison avec le score publié.

    python scripts/tester.py --poids <dossier contenant des best.pt>

Les poids sont reconnus par leur chemin : .../<expérience>/seed<graine>/best.pt, par exemple
sugarbeets_yolo11seg_rnr/seed42/best.pt. Rien n'est modifié dans results/ : tout est écrit dans test_membres/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

COLORS = np.array([[0, 0, 0], [0, 170, 0], [220, 0, 0]], np.uint8)  # sol, culture, adventice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", required=True)
    ap.add_argument("--seuls", nargs="*", help="noms d'expériences à tester (par défaut : toutes)")
    ap.add_argument("--graine", type=int, help="une seule graine")
    ap.add_argument("--out", default="test_membres")
    a = ap.parse_args()
    if not Path("data/cwfid/masks").exists():
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/cwfid/dataset", t + "/cwfid"], check=True)
            subprocess.run([sys.executable, "scripts/prepare_cwfid.py", "--src", t + "/cwfid", "--dst", "data/cwfid"], check=True)
    ids = json.loads(Path("splits/cwfid.json").read_text())["test"]
    found, ok = 0, True
    for w in sorted(Path(a.poids).rglob("best.pt")):
        exp, seed = w.parents[1].name, w.parent.name
        ref = Path("results") / exp / seed
        if not (ref / "metrics_cwfid.json").exists() or (a.seuls and exp not in a.seuls) or (a.graine and seed != f"seed{a.graine}"):
            continue
        found += 1
        run = Path(a.out) / exp / seed
        run.mkdir(parents=True, exist_ok=True)
        cfg = {**yaml.safe_load((ref / "config.yaml").read_text()), "results_dir": a.out, "pretrained": False}
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if (ref / "seuil.json").exists():
            shutil.copy(ref / "seuil.json", run)
        (run / "best.pt").unlink(missing_ok=True)
        os.symlink(w.resolve(), run / "best.pt")
        mod = "src.yolo_evaluate" if cfg["model"].startswith("yolo") else "src.evaluate"
        subprocess.run([sys.executable, "-m", mod, "--config", str(run / "config.yaml"), "--seed", seed[4:],
                        "--eval-config", "configs/test_cwfid.yaml"], check=True, stdout=subprocess.DEVNULL)
        new, old = (json.loads((d / "metrics_cwfid.json").read_text()) for d in (run, ref))
        same = abs(new["mIoU"] - old["mIoU"]) < 0.005
        ok &= same
        print(f"\n{exp}, {seed} : mIoU {new['mIoU']:.3f} (publié {old['mIoU']:.3f}) {'OK' if same else 'DIFFÉRENT'}")
        print("   " + ", ".join(f"IoU {c} {new[f'IoU_{c}']:.3f} (publié {old[f'IoU_{c}']:.3f})" for c in ("sol", "culture", "adventice")))
        fig, ax = plt.subplots(3, 3, figsize=(12, 9))
        for row, sid in zip(ax, ids[::7]):
            img = cv2.imread(f"data/cwfid/images/{sid}.png")[:, :, ::-1]
            for x, im, t in zip(row, (img, COLORS[cv2.imread(f"data/cwfid/masks/{sid}.png", 0)],
                                      COLORS[cv2.imread(str(run / "predictions_cwfid" / f"{sid}.png"), 0)]),
                                (f"CWFID {sid}", "Vérité terrain", "Prédiction")):
                x.imshow(im)
                x.set_title(t)
                x.axis("off")
        fig.suptitle(f"{exp}, {seed} (vert = culture, rouge = adventice)")
        fig.tight_layout()
        fig.savefig(run / "exemples.png", dpi=90)
        plt.close(fig)
    if not found:
        raise SystemExit(f"Aucun best.pt reconnu dans {a.poids} : garder les dossiers <expérience>/seed<graine>/best.pt.")
    print(f"\n{found} modèle(s) testé(s) :", "scores publiés retrouvés." if ok else "au moins un score diffère du score publié.")


if __name__ == "__main__":
    main()
