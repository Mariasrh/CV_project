"""Explicabilité (guide, partie 3) : Grad-CAM pour la segmentation, avec deux métriques quantitatives.

Couche expliquée : la dernière carte de caractéristiques avant la classification (sortie du décodeur ; fusion
des échelles pour SegFormer). Sortie expliquée, sommée sur les pixels où la classe est prédite :
  - marge (par défaut) : logit de la classe moins le plus fort logit des autres classes. C'est cet écart qui décide
    de la prédiction : ajouter la même valeur à tous les logits ne change rien au softmax, donc un logit seul peut
    être fort sur du sol sans que le modèle y voie une plante ;
  - logit : logit de la classe seul (Grad-CAM d'origine), gardé pour comparaison.
Métriques, sur la tuile de chaque image de test qui contient le plus de la classe :
  - localisation : part de l'énergie de la carte située dans le masque réel (à comparer à la part du masque) ;
  - fidélité : baisse de probabilité de la classe quand on efface les 10 % de blocs les plus chauds,
    comparée à la baisse quand on efface autant de blocs au hasard.
YOLO n'est pas couvert : sa sortie est une liste d'instances, pas une carte de classes.

    python scripts/xai.py --run results/sugarbeets_unet_rnr/seed17 --images 20 --out figures/xai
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
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import load_sample, normalize, num_channels  # noqa: E402
from src.models import build_model  # noqa: E402

CLASSES = {1: "culture", 2: "adventice"}
BLOCK = 16


def best_tile(y: np.ndarray, cls: int, t: int):
    """Coin de la tuile contenant le plus de pixels de la classe."""
    h, w = y.shape
    ys = sorted({*range(0, max(h - t, 0) + 1, t // 4), max(h - t, 0)})
    xs = sorted({*range(0, max(w - t, 0) + 1, t // 4), max(w - t, 0)})
    return max(((int((y[i:i + t, j:j + t] == cls).sum()), i, j) for i in ys for j in xs))


def drop(model, x, cls, region, score_blocks, p0, k):
    """Baisse de probabilité (sur les pixels prédits) après effacement des k blocs au score le plus haut."""
    keep = torch.ones_like(score_blocks).flatten()
    keep[score_blocks.flatten().topk(k).indices] = 0
    m = F.interpolate(keep.view(1, 1, *score_blocks.shape), size=x.shape[-2:], mode="nearest")
    with torch.no_grad():
        p = model(x * m).softmax(1)[0, cls][region].mean().item()  # 0 = moyenne après normalisation
    return p0 - p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--out", default="figures/xai")
    ap.add_argument("--cible", choices=["marge", "logit"], default="marge")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if cfg["model"].startswith("yolo"):
        raise SystemExit("YOLO n'est pas couvert par ce script.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"], num_channels(cfg["channels"]), 3, cfg.get("encoder"), False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.to(dev).eval()
    layer = model.net.decode_head.linear_fuse if cfg["model"] == "segformer" else model.decoder
    store = {}
    layer.register_forward_hook(lambda m, i, o: store.update(a=o))
    ids = json.loads(Path(cfg["split_file"]).read_text())["test"]
    ids = [ids[i] for i in np.unique(np.linspace(0, len(ids) - 1, a.images).astype(int))]
    rng, rows, shown = np.random.default_rng(0), [], {1: [], 2: []}
    for sid in ids:
        raw, y = load_sample(Path(cfg["data_root"]), cfg["dataset"], sid, cfg["channels"])
        t = min(cfg["tile"], *(32 * (s // 32) for s in y.shape))
        x_all = normalize(raw, cfg["channels"], tuple(cfg.get("nir_stats", (0.5, 0.25))))
        for cls, name in CLASSES.items():
            count, i, j = best_tile(y, cls, t)
            if count < 100:
                continue
            gt = y[i:i + t, j:j + t] == cls
            x = torch.from_numpy(x_all[i:i + t, j:j + t].transpose(2, 0, 1).copy())[None].float().to(dev)
            logits = model(x)
            region = logits[0].argmax(0) == cls
            if region.sum() < 50:
                rows.append({"image": sid, "classe": name, "détectée": False})
                continue
            score = logits[0, cls]
            if a.cible == "marge":
                score = score - logits[0, [c for c in range(logits.shape[1]) if c != cls]].amax(0)
            grad = torch.autograd.grad(score[region].sum(), store["a"])[0]
            cam = F.relu((grad.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True)).detach()
            cam = F.interpolate(cam, size=(t, t), mode="bilinear", align_corners=False)
            c = cam[0, 0].cpu().numpy()
            if c.max() <= 0:
                rows.append({"image": sid, "classe": name, "détectée": True, "carte_nulle": True})
                continue
            p0 = logits.softmax(1)[0, cls][region].mean().item()
            blocks = F.avg_pool2d(cam, BLOCK)[0, 0]
            k = max(1, blocks.numel() // 10)
            rand = torch.from_numpy(rng.random(tuple(blocks.shape), dtype=np.float32)).to(dev)
            rows.append({"image": sid, "classe": name, "détectée": True, "carte_nulle": False,
                         "localisation": float(c[gt].sum() / c.sum()), "part_du_masque": float(gt.mean()),
                         "baisse_top10": drop(model, x, cls, region, blocks, p0, k),
                         "baisse_hasard": drop(model, x, cls, region, rand, p0, k)})
            if len(shown[cls]) < 3:
                shown[cls].append((raw[i:i + t, j:j + t, :3], gt, c / c.max()))
    df, tag = pd.DataFrame(rows), f"{cfg['name']}_seed{cfg['seed']}" + ("_logit" if a.cible == "logit" else "")
    df.to_csv(out / f"xai_{tag}.csv", index=False)
    cols = [c for c in ("détectée", "localisation", "part_du_masque", "baisse_top10", "baisse_hasard") if c in df]
    print(tag)
    print(df.groupby("classe")[cols].mean().round(3).to_string())
    panels = [(CLASSES[c], *p) for c in CLASSES for p in shown[c]]
    if panels:
        fig, axes = plt.subplots(3, len(panels), figsize=(2.6 * len(panels), 8), squeeze=False)
        for col, (name, img, gt, cam) in enumerate(panels):
            for ax, im, kw in zip(axes[:, col], (img, gt, img), ({}, {"cmap": "gray"}, {})):
                ax.imshow(im, **kw)
                ax.axis("off")
            axes[2, col].imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
            axes[0, col].set_title(name)
        fig.suptitle(f"{tag} : image, masque réel, Grad-CAM (rouge = forte contribution)")
        plt.tight_layout()
        plt.savefig(out / f"xai_{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
