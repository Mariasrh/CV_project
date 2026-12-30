"""Entraînement d'un modèle pour une graine.

    python -m src.train --config configs/sugarbeets/unet_rnr.yaml --seed 17

Écrit dans results/<name>/seed<seed>/ : config.yaml, history.csv (une ligne par époque),
best.pt (meilleur mIoU de VALIDATION), train_time.txt.
"""
import argparse
import csv
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import SegDataset, num_channels
from .infer import sliding_window
from .losses import build_loss
from .metrics import CLASSES, ConfusionMatrix
from .models import build_model, count_params
from .utils import load_config, run_dir, save_config, set_seed


def evaluate_loader(model, loader, device, cfg, criterion) -> dict:
    """mIoU et perte sur images entières (fenêtre glissante)."""
    model.eval()
    cm, losses = ConfusionMatrix(cfg.get("num_classes", 3)), []
    for x, y, _ in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = sliding_window(model, x, cfg.get("num_classes", 3), cfg["tile"], cfg["stride"])
        losses.append(criterion(logits.float(), y.to(device)).item())
        cm.update(logits.argmax(1).cpu().numpy().ravel(), y.numpy().ravel())
    return {"loss": float(np.nanmean(losses)), **cm.scores()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)  # Python, NumPy, PyTorch
    out = run_dir(cfg, args.seed)
    save_config(cfg, args.seed, out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    common = dict(root=cfg["data_root"], dataset=cfg["dataset"], split_file=cfg["split_file"],
                  channels=cfg["channels"], tile=cfg["tile"], nir_stats=tuple(cfg.get("nir_stats", (0.5, 0.25))),
                  scale=cfg.get("scale", 1.0))
    train_ds = SegDataset(split="train", augment=cfg.get("augment", True), **common)
    val_ds = SegDataset(split="val", **common)
    if cfg.get("val_images"):  # validation plus rapide : images prises à intervalle régulier
        val_ds.ids = val_ds.ids[::max(1, -(-len(val_ds.ids) // cfg["val_images"]))]
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg.get("workers", 2),
                          drop_last=True, generator=g, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg.get("workers", 2))

    # Modèle et optimiseur réinitialisés à chaque essai
    model = build_model(cfg["model"], num_channels(cfg["channels"]), cfg.get("num_classes", 3),
                        cfg.get("encoder"), cfg.get("pretrained", True)).to(device)
    print(f"Paramètres : {count_params(model):,}")
    criterion = build_loss(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], epochs=cfg["epochs"],
                                                steps_per_epoch=len(train_dl),
                                                pct_start=max(0.1, 2 / (cfg["epochs"] * len(train_dl))))  # 10 % d'échauffement
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    fields = ["epoch", "lr", "train_loss", "val_loss", "train_mIoU", "val_mIoU"] + [f"val_IoU_{c}" for c in CLASSES]
    best, best_epoch, patience = -1.0, -1, cfg.get("patience", 10)
    t0 = time.time()
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            losses, train_cm = [], ConfusionMatrix(cfg.get("num_classes", 3))
            for x, y, _ in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
                train_cm.update(logits.argmax(1).cpu().numpy().ravel(), y.cpu().numpy().ravel())  # sur les tuiles augmentées
            val = evaluate_loader(model, val_dl, device, cfg, criterion)
            row = {"epoch": epoch, "lr": sched.get_last_lr()[0], "train_loss": float(np.mean(losses)),
                   "val_loss": val["loss"], "train_mIoU": train_cm.scores()["mIoU"],
                   "val_mIoU": val["mIoU"], **{f"val_IoU_{c}": val[f"IoU_{c}"] for c in CLASSES}}
            writer.writerow(row)
            f.flush()
            print(f"[{epoch}] loss={row['train_loss']:.4f} val_mIoU={val['mIoU']:.4f}")
            if val["mIoU"] > best:
                best, best_epoch = val["mIoU"], epoch
                torch.save(model.state_dict(), out / "best.pt")
            elif epoch - best_epoch >= patience:
                print(f"Arrêt anticipé : pas de progrès depuis {patience} époques.")
                break

    minutes = (time.time() - t0) / 60
    (out / "train_time.txt").write_text(
        f"train_minutes={minutes:.1f}\nbest_epoch={best_epoch}\nbest_val_mIoU={best:.4f}\n")
    print(f"Terminé en {minutes:.1f} min — meilleure époque {best_epoch} (val mIoU {best:.4f})")


if __name__ == "__main__":
    main()
