"""Lance une liste d'expériences l'une après l'autre, avec sauvegarde et reprise.

Après chaque expérience, results/<nom>/seed<graine>/ (poids compris) est copié dans --save (Google Drive par
exemple). Si la session est coupée, relancer la même commande : ce qui est déjà sauvegardé est sauté.

    python scripts/run_queue.py --save /content/drive/MyDrive/CV_project --seeds 17 --epochs 25 \
        configs/sugarbeets/unet_rgb.yaml configs/sugarbeets/yolo11seg_rgb.yaml

--epochs, --patience et --val-images remplacent les valeurs des configs ; --class-stats lit les fréquences des
classes du train (perte pondérée). La config réellement utilisée est enregistrée dans results/.../config.yaml.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--save", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--val-images", type=int, help="nombre d'images de validation évaluées à chaque époque")
    ap.add_argument("--class-stats", help="class_stats.csv produit par scripts/class_stats.py")
    a = ap.parse_args()
    over = {k: v for k, v in (("epochs", a.epochs), ("patience", a.patience), ("val_images", a.val_images)) if v}
    if a.class_stats:
        row = pd.read_csv(a.class_stats).set_index("ensemble").loc["train"]
        over["class_freq"] = [float(row[f"part_{c}_%"]) / 100 for c in ("sol", "culture", "adventice")]
    failed = []
    for seed in a.seeds:  # une graine pour tous les modèles d'abord, puis la suivante
        for path in a.configs:
            cfg = {**yaml.safe_load(Path(path).read_text()), **over}
            rel = Path(cfg["name"]) / f"seed{seed}"
            run, saved = Path(cfg.get("results_dir", "results")) / rel, Path(a.save) / "results" / rel
            if (saved / "TERMINE").exists():
                print(f"--- {rel} : déjà fait, sauté", flush=True)
                if not run.exists():
                    shutil.copytree(saved, run)
                continue
            tmp = Path("data/_configs") / f"{cfg['name']}.yaml"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
            pre = "yolo_" if cfg["model"].startswith("yolo") else ""
            print(f"=== {rel}", flush=True)
            t = time.time()
            ok = all(subprocess.run([sys.executable, "-m", f"src.{pre}{step}", "--config", str(tmp), "--seed", str(seed)]).returncode == 0
                     for step in ("train", "evaluate"))
            if not ok:
                failed.append(str(rel))
                print(f"!!! {rel} : ÉCHEC, on passe au suivant", flush=True)
                continue
            shutil.copytree(run, saved, dirs_exist_ok=True)
            (saved / "TERMINE").touch()  # écrit en dernier : une copie interrompue n'est pas prise pour un succès
            print(f"=== {rel} : terminé et sauvegardé en {(time.time() - t) / 60:.0f} min", flush=True)
    if failed:
        raise SystemExit("Expériences en échec : " + ", ".join(failed))


if __name__ == "__main__":
    main()
