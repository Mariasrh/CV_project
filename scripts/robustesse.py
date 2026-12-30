"""Étude de robustesse (guide, partie 4) : mêmes poids et mêmes seuils, images du test perturbées.

Perturbations appliquées aux images brutes (0-255), avant la normalisation, identiques pour tous les modèles :
bruit gaussien (écart-type 5, 15, 30), flou gaussien (sigma 1, 2, 4), luminosité (x 0,4 à x 1,6), JPEG (qualité 50, 20, 10).
Les masques ne changent pas (aucune transformation géométrique). Le niveau 0 est l'image d'origine.

    python scripts/robustesse.py --prefix sugarbeets_ --dataset sugarbeets --images 60 --out figures/robustesse
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noms import nom  # noqa: E402
from src.datasets import normalize, num_channels, standardize  # noqa: E402
from src.infer import sliding_window  # noqa: E402
from src.metrics import ConfusionMatrix  # noqa: E402
from src.models import build_model  # noqa: E402

LEVELS = {
    "bruit gaussien (écart-type)": [0, 5, 15, 30],
    "flou gaussien (sigma, pixels)": [0, 1, 2, 4],
    "luminosité (facteur)": [0.4, 0.7, 1, 1.3, 1.6],
    "compression JPEG (100 - qualité)": [0, 50, 80, 90],
}
BASE = {"luminosité (facteur)": 1}  # niveau « image d'origine » (0 ailleurs)


def perturb(raw, kind, level, rng):
    """raw : uint8 (H, W, 2) = rouge, NIR."""
    if level == BASE.get(kind, 0):
        return raw
    if kind.startswith("bruit"):
        return np.clip(raw + rng.normal(0, level, raw.shape), 0, 255).round().astype(np.uint8)
    if kind.startswith("flou"):
        return cv2.GaussianBlur(raw, (0, 0), level)
    if kind.startswith("lumin"):
        return np.clip(raw.astype(np.float32) * level, 0, 255).round().astype(np.uint8)
    q = [cv2.IMWRITE_JPEG_QUALITY, 100 - level]
    return np.dstack([cv2.imdecode(cv2.imencode(".jpg", raw[:, :, i], q)[1], cv2.IMREAD_GRAYSCALE) for i in range(2)])


def load_model(run, device):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if cfg["model"].startswith("yolo"):
        from ultralytics import YOLO
        from src.yolo_evaluate import to_semantic
        net = YOLO(str(run / "best.pt"))
        conf = json.loads((run / f"metrics_{cfg['dataset']}.json").read_text())["conf_threshold"]

        def predict(x):
            img = (x * 255).round().astype(np.uint8)[:, :, ::-1]
            return to_semantic(net.predict(img, imgsz=cfg.get("imgsz", 1024), conf=conf, retina_masks=True, verbose=False)[0], x.shape[:2])
        return predict
    net = build_model(cfg["model"], num_channels(cfg["channels"]), 3, cfg.get("encoder"), False).to(device)
    net.load_state_dict(torch.load(run / "best.pt", map_location=device))
    net.eval()

    def predict(x):
        x = (x * 255).round() / 255  # même arrondi que le cache d'entraînement
        t = torch.from_numpy(normalize(x.astype(np.float32), "rnr").transpose(2, 0, 1).copy())[None].float().to(device)
        return sliding_window(net, t, 3, cfg["tile"], cfg["stride"]).argmax(1)[0].cpu().numpy()
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", default="sugarbeets_")
    ap.add_argument("--dataset", default="sugarbeets")
    ap.add_argument("--images", type=int, default=60, help="images du test, à intervalle régulier")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="figures/robustesse")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root, out = Path("data") / a.dataset, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [p.parent for p in sorted(Path(a.results).glob(f"{a.prefix}*_rnr/seed{a.seed}/best.pt"))]
    models = {r.parent.name.replace(a.prefix, "").replace("_rnr", ""): load_model(r, device) for r in runs}
    ids = json.loads(Path(f"splits/{a.dataset}.json").read_text())["test"]
    ids = [ids[i] for i in np.unique(np.linspace(0, len(ids) - 1, min(a.images, len(ids))).astype(int))]
    cms = {(k, v, m): ConfusionMatrix(3) for k, vs in LEVELS.items() for v in vs for m in models}
    for n, sid in enumerate(ids):
        red = cv2.imread(str(root / "images" / "rgb" / f"{sid}.png"), cv2.IMREAD_COLOR)[:, :, 2]
        nir = cv2.imread(str(root / "images" / "nir" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(root / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        raw, clean = np.dstack([red, nir]), None
        for kind, levels in LEVELS.items():
            for level in levels:
                is_base = level == BASE.get(kind, 0)
                if is_base and clean is not None:
                    preds = clean
                else:
                    p = perturb(raw, kind, level, np.random.default_rng(1000 + n)).astype(np.float32) / 255
                    x = standardize(np.dstack([p[:, :, 0], p[:, :, 1], p[:, :, 0]]))
                    preds = {m: f(x) for m, f in models.items()}
                    clean = preds if is_base else clean
                for m, p in preds.items():
                    cms[(kind, level, m)].update(p.ravel(), gt.ravel())
        if n % 10 == 0:
            print(f"{n + 1}/{len(ids)} images", flush=True)
    rows = []
    for (k, v, m), cm in cms.items():
        s, base = cm.scores(), cms[(k, BASE.get(k, 0), m)].scores()
        rows.append({"perturbation": k, "niveau": v, "modèle": m, **{c: s[c] for c in ("mIoU", "IoU_culture", "IoU_adventice")},
                     "baisse_mIoU": base["mIoU"] - s["mIoU"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "robustesse.csv", index=False)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(4.6 * len(LEVELS), 4), sharey=True)
    for ax, (k, levels) in zip(axes, LEVELS.items()):
        for m in models:
            d = df[(df["perturbation"] == k) & (df["modèle"] == m)].sort_values("niveau")
            ax.plot(d["niveau"], d["mIoU"], "o-", label=nom(m))
        ax.axvline(BASE.get(k, 0), color="gray", ls=":", lw=1)
        ax.set(xlabel=k, ylim=(0, 1), title=k.split(" (")[0])
    axes[0].set_ylabel("mIoU")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{a.dataset}, {len(ids)} images de test, graine {a.seed}. Pointillés = image d'origine")
    plt.tight_layout()
    plt.savefig(out / "robustesse.png", dpi=200)
    print(df.pivot_table(index=["perturbation", "niveau"], columns="modèle", values="mIoU").round(3))


if __name__ == "__main__":
    main()
