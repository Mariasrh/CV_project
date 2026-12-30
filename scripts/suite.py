"""Enchaîne ce qui reste du projet, sans surveillance. Une étape en échec n'arrête pas les suivantes ; bilan à la fin.

    python scripts/suite.py --mode sans_gpu --save <Google Drive>/CV_project
        Colab sans GPU, à partir des poids déjà sauvegardés : CWFID (sans réentraînement), Grad-CAM, seuil de YOLO, objets.
    python scripts/suite.py --mode kaggle --save /kaggle/working/CV_project_sauvegarde
        2 GPU T4 en parallèle : données, graines manquantes, puis toutes les analyses. Reprend si on relance.
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PY, LOG = sys.executable, []
SB, WM, AB = "configs/sugarbeets/{}_rnr.yaml", "configs/weedmap/{}_rnr.yaml", "configs/ablation/unet_{}.yaml"


def sh(name, cmd, gpu=None):
    t = time.time()
    print(f"##### {name}", flush=True)
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": str(gpu)} if gpu is not None else {})}
    ok = subprocess.run([str(c) for c in cmd], env=env).returncode == 0
    LOG.append((name, ok, (time.time() - t) / 60))
    print(f"##### {name} : {'OK' if ok else 'ÉCHEC'} ({LOG[-1][2]:.1f} min)", flush=True)
    return ok


def script(name, *args, gpu=None):
    return sh(f"{name} {' '.join(map(str, args))}"[:110], [PY, f"scripts/{name}.py", *args], gpu)


def parallel(*jobs):
    ts = [threading.Thread(target=j) for j in jobs]
    [t.start() for t in ts]
    [t.join() for t in ts]


def prepare(ds, raw, save, keep=True):
    """Données depuis la sauvegarde si elle existe, sinon téléchargement officiel."""
    tar = next(iter(sorted(save.glob(f"{ds}*.tar"))), None)
    if not (Path("data") / ds / "masks").exists():
        if tar:
            sh(f"données {ds} (sauvegarde)", ["tar", "xf", tar, "-C", "data"])
        else:
            extra = ["--max-images", 1000] if ds == "sugarbeets" else []
            script(f"download_{ds}", "--work", raw / ds, *extra)
            script(f"prepare_{ds}", "--src", raw / ds / "extracted", "--dst", f"data/{ds}")
            shutil.rmtree(raw / ds, ignore_errors=True)
    script("make_splits", "--dataset", ds, "--root", f"data/{ds}", "--out", f"splits/{ds}.json")
    script("class_stats", "--split", f"splits/{ds}.json", "--root", f"data/{ds}", "--out", f"results/class_stats_{ds}")


def prepare_cwfid(raw):
    if not Path("data/cwfid/masks").exists():
        sh("CWFID", ["git", "clone", "-q", "--depth", "1", "https://github.com/cwfid/dataset", raw / "cwfid"])
        script("prepare_cwfid", "--src", raw / "cwfid", "--dst", "data/cwfid")


def prepare_yolo():
    if not Path("data/yolo_sugarbeets_rnr/data.yaml").exists():
        script("masks_to_yolo", "--dataset", "sugarbeets", "--root", "data/sugarbeets", "--split", "splits/sugarbeets.json",
               "--channels", "rnr", "--out", "data/yolo_sugarbeets_rnr")


def queue(save, ds, seeds, configs, gpu):
    return script("run_queue", "--save", save, "--seeds", *seeds, "--epochs", 25, "--patience", 8,
                  "--val-images", 60 if ds == "sugarbeets" else 100,
                  "--class-stats", f"results/class_stats_{ds}/class_stats.csv", *configs, gpu=gpu)


def analyses(save, xai_seed, robust_seed=None):
    if any(Path("results").glob("sugarbeets_yolo*/seed*/best.pt")):
        script("seuil_yolo", "--save", save)
    script("generalisation", "--save", save)
    for run in sorted(Path("results").glob("*_rnr/seed*/best.pt")):
        if "yolo" not in str(run) and run.parent.name == f"seed{xai_seed}":
            script("xai", "--run", run.parent, "--images", 20)
    if robust_seed:
        script("robustesse", "--seed", robust_seed, "--images", 60)
    for ds in ("sugarbeets", "weedmap"):
        if any(Path("results").glob(f"{ds}_*_rnr/seed*/metrics_{ds}.json")):
            only = sorted({p.parents[1].name.replace(f"{ds}_", "") for p in Path("results").glob(f"{ds}_*_rnr/seed*/metrics_{ds}.json")})
            script("make_figures", "--prefix", f"{ds}_", "--dataset", ds, "--data-root", f"data/{ds}", "--out", f"figures/{ds}", "--only", *only)
            script("analyse_objets", "--prefix", f"{ds}_", "--dataset", ds, "--out", f"figures/analyse_{ds}", "--only", *only)
            script("make_figures", "--prefix", f"{ds}_", "--dataset", "cwfid", "--data-root", "data/cwfid", "--out", f"figures/cwfid_depuis_{ds}")
    ablation = [p.stem for p in sorted(Path("configs/ablation").glob("*.yaml"))]
    if any(Path("results").glob("sugarbeets_unet_*ce/seed*/metrics_sugarbeets.json")):
        script("make_figures", "--prefix", "sugarbeets_", "--dataset", "sugarbeets", "--data-root", "data/sugarbeets", "--out", "figures/ablation", "--only", *ablation)


def archive(save, name):
    """Tout sauf les poids."""
    z = Path(f"{name}.zip")
    z.unlink(missing_ok=True)
    if sh(f"archive {name}", ["zip", "-qr", z, "results", "figures", "splits", "-x", "*.pt"]):
        shutil.copy(z, save)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sans_gpu", "kaggle"], required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--raw", default="/tmp/raw")
    a = ap.parse_args()
    save, raw = Path(a.save), Path(a.raw)
    save.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    if (save / "results").exists():
        shutil.copytree(save / "results", "results", dirs_exist_ok=True)
    if a.mode == "sans_gpu":
        prepare("sugarbeets", raw, save)
        prepare_cwfid(raw)
        prepare_yolo()
        analyses(save, xai_seed=17)
        archive(save, "resultats_sugarbeets_cwfid_graine17")
    else:
        parallel(lambda: prepare("sugarbeets", raw, save), lambda: prepare("weedmap", raw, save), lambda: prepare_cwfid(raw))
        prepare_yolo()

        def gpu0():
            queue(save, "sugarbeets", [42, 73], [SB.format(m) for m in ("unet", "unetpp", "deeplab")], 0)
            queue(save, "sugarbeets", [42, 73], [AB.format(m) for m in ("rgb_ce", "rgbn_ce")], 0)

        def gpu1():
            queue(save, "weedmap", [17, 42, 73], [WM.format(m) for m in ("unetpp", "deeplab", "segformer")], 1)
            queue(save, "sugarbeets", [42, 73], [SB.format("yolo11seg")], 1)
            queue(save, "sugarbeets", [42, 73], [AB.format(m) for m in ("rgb_wce", "rgbn_wce")], 1)

        parallel(gpu0, gpu1)
        archive(save, "resultats_kaggle")  # une première fois, avant les analyses
        for ds in ("sugarbeets", "weedmap"):
            script("data_figures", "--dataset", ds, "--root", f"data/{ds}", "--split", f"splits/{ds}.json", "--out", "figures/donnees")
        analyses(save, xai_seed=42, robust_seed=42)
        for run in sorted(Path("results").glob("weedmap_*_rnr/seed17")):
            script("xai", "--run", run, "--images", 20)
        archive(save, "resultats_kaggle")
    print("\n##### BILAN")
    for name, ok, mn in LOG:
        print(f"{'OK   ' if ok else 'ÉCHEC'} {mn:6.1f} min  {name}")
    print("##### TERMINÉ :", "aucun échec" if all(o for _, o, _ in LOG) else "voir les ÉCHEC ci-dessus")


if __name__ == "__main__":
    main()
