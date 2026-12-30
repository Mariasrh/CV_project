"""YOLO : choix du seuil de confiance sur la VALIDATION, puis mAP et courbes PR / F1 sur le test (guide, partie 4).

Pour chaque graine : mIoU et F1 par classe (pixels) sur la validation pour chaque seuil -> seuil.json (meilleur mIoU).
Si le seuil diffère de celui déjà utilisé, le test (et CWFID s'il est présent) est réévalué avec ce seuil.

    python scripts/seuil_yolo.py --save /content/drive/MyDrive/CV_project
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import load_sample  # noqa: E402
from src.metrics import ConfusionMatrix  # noqa: E402

CONFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="sugarbeets_yolo11seg_rnr")
    ap.add_argument("--save", help="dossier de sauvegarde (Google Drive)")
    ap.add_argument("--out", default="figures/yolo")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, maps = [], []
    for run in sorted(Path("results").glob(f"{a.run_name}/seed*")):
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        if (run / "seuils_validation.csv").exists() and (run / "map_test.json").exists():
            rows += pd.read_csv(run / "seuils_validation.csv").to_dict("records")
            maps.append(json.loads((run / "map_test.json").read_text()))
            continue
        model, cms = YOLO(str(run / "best.pt")), {c: ConfusionMatrix(3) for c in CONFS}
        for sid in json.loads(Path(cfg["split_file"]).read_text())["val"]:
            x, y = load_sample(Path(cfg["data_root"]), cfg["dataset"], sid, cfg["channels"])
            img = (x * 255).round().astype(np.uint8)[:, :, ::-1]
            # NMS glouton : filtrer après coup équivaut à prédire avec un seuil plus haut
            r = model.predict(img, imgsz=cfg.get("imgsz", 1024), conf=min(CONFS), retina_masks=True, verbose=False)[0]
            if r.masks is None:
                masks, cls, conf = [], [], np.zeros(0)
            else:
                masks = [cv2.resize(m, y.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0.5 for m in r.masks.data.cpu().numpy()]
                cls, conf = r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
            for t, cm in cms.items():
                sem = np.zeros(y.shape, np.uint8)
                for i in np.argsort(conf):
                    if conf[i] > t:
                        sem[masks[i]] = cls[i] + 1
                cm.update(sem.ravel(), y.ravel())
        seed_rows = [{"graine": cfg["seed"], "seuil": t, **{k: cm.scores()[k] for k in ("mIoU", "F1_culture", "F1_adventice")}} for t, cm in cms.items()]
        best = max(seed_rows, key=lambda d: d["mIoU"])["seuil"]
        pd.DataFrame(seed_rows).to_csv(run / "seuils_validation.csv", index=False)
        (run / "seuil.json").write_text(json.dumps({"conf": best, "choisi_sur": "validation"}))
        rows += seed_rows
        for ds, extra in ((cfg["dataset"], []), ("cwfid", ["--eval-config", "configs/test_cwfid.yaml"])):
            f = run / f"metrics_{ds}.json"
            old = json.loads(f.read_text()) if f.exists() else {"conf_threshold": best}
            if old["conf_threshold"] != best:
                subprocess.run([sys.executable, "-m", "src.yolo_evaluate", "--config", str(run / "config.yaml"),
                                "--seed", str(cfg["seed"]), *extra], check=True, stdout=subprocess.DEVNULL)
                new = json.loads(f.read_text())
                for k in ("inference_ms_per_tile", "peak_gpu_mem_MB"):  # sans GPU : garder la mesure faite sur GPU
                    new[k] = new[k] if new[k] is not None else old[k]
                new["mIoU_seuil_0.25"] = old["mIoU"] if old["conf_threshold"] == 0.25 else None
                f.write_text(json.dumps(new, indent=2, ensure_ascii=False))
        v = model.val(data=cfg["yolo_data"], split="test", imgsz=cfg.get("imgsz", 1024), plots=True, verbose=False,
                      project=str(run.resolve()), name="yolo_test", exist_ok=True)
        m = {"graine": cfg["seed"], "mAP50_boites": float(v.box.map50), "mAP50-95_boites": float(v.box.map),
             "mAP50_masques": float(v.seg.map50), "mAP50-95_masques": float(v.seg.map)}
        for i, c in enumerate(v.seg.ap_class_index):
            m[f"mAP50_masques_{v.names[int(c)]}"] = float(v.seg.ap50[i])
        (run / "map_test.json").write_text(json.dumps(m, indent=2))
        maps.append(m)
        print(f"{run} : seuil {best}, {m}", flush=True)
        if a.save:
            shutil.copytree(run, Path(a.save) / "results" / run.relative_to("results"), dirs_exist_ok=True)
    if not rows:
        raise SystemExit("Aucun YOLO entraîné.")
    pd.DataFrame(maps).to_csv(out / "map_test.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "seuils_validation.csv", index=False)
    g = df.groupby("seuil")[["mIoU", "F1_culture", "F1_adventice"]].agg(["mean", "std"]).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ("mIoU", "F1_culture", "F1_adventice"):
        ax.errorbar(g.index, g[(k, "mean")], yerr=g[(k, "std")], fmt="o-", capsize=3, label=k)
    ax.axvline(g[("mIoU", "mean")].idxmax(), color="gray", ls=":", label="meilleur mIoU moyen")
    ax.set(xlabel="Seuil de confiance", ylabel="Score (pixels)", ylim=(0, 1), title="YOLO11n-seg : choix du seuil sur la validation")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "f1_selon_seuil.png", dpi=200)
    for f in ("MaskPR_curve.png", "MaskF1_curve.png"):
        src = next(iter(sorted(Path("results").glob(f"{a.run_name}/seed*/yolo_test/{f}"))), None)
        if src:
            shutil.copy(src, out / f"test_{f}")


if __name__ == "__main__":
    main()
