"""Chargement des images et des masques (3 classes : 0 sol, 1 culture, 2 adventice).

Arborescence attendue (voir README) :
    sugarbeets/images/rgb/<id>.png, sugarbeets/images/nir/<id>.png, sugarbeets/masks/<id>.png
    cwfid/images/<id>.png (canaux R, NIR, R), cwfid/masks/<id>.png
    weedmap/images/{rgb,nir,re}/<id>.png, weedmap/masks/<id>.png   (id = <carte>_<tuile>, ex. 000_frame0001)

Option `channels` :
    rgb  -> R, G, B         (3 canaux)
    rgbn -> R, G, B, NIR    (4 canaux, module A de l'ablation)
    rnr  -> R, NIR, R       (3 canaux, comme CWFID, pour la généralisation)
    ms   -> R, G, B, NIR, RE (5 canaux, WeedMap multispectral)
"""
import json
import os
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RNR_MEAN, RNR_STD = 0.3, 0.1  # voir standardize()


def num_channels(channels: str) -> int:
    return {"rgb": 3, "rgbn": 4, "rnr": 3, "ms": 5}[channels]


def standardize(x: np.ndarray) -> np.ndarray:
    """Normalisation par image et par canal (canaux rnr) : moyenne 0,3 et écart-type 0,1, puis coupure à [0, 1].

    Les trois datasets n'ont ni la même exposition ni le même contraste (NIR : 0,18 ± 0,04 sur Sugar Beets,
    0,31 ± 0,10 sur CWFID). Ce calcul n'utilise aucune étiquette et aucun réglage sur CWFID.
    """
    valid = x.max(axis=2) > 0  # hors zones noires (bord des cartes WeedMap)
    if not valid.any():
        return x
    v = x[valid]
    out = np.clip(RNR_MEAN + RNR_STD * (x - v.mean(0)) / (v.std(0) + 1e-6), 0, 1).astype(np.float32)
    out[~valid] = 0
    return out


def _read(path: Path, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_sample(root: Path, dataset: str, sample_id: str, channels: str):
    """Renvoie (image HxWxC float32 dans [0, 1], masque HxW uint8)."""
    root = Path(root)
    if dataset == "cwfid":
        img = _read(root / "images" / f"{sample_id}.png", cv2.IMREAD_COLOR)[:, :, ::-1]  # -> R, NIR, R
        if channels != "rnr":
            raise ValueError("CWFID ne contient que R et NIR : utiliser channels: rnr")
        x = standardize(img.astype(np.float32) / 255.0)
    else:  # sugarbeets ou weedmap (même arborescence images/rgb, images/nir)
        rgb = _read(root / "images" / "rgb" / f"{sample_id}.png", cv2.IMREAD_COLOR)[:, :, ::-1]
        r, g, b = [rgb[:, :, i].astype(np.float32) / 255.0 for i in range(3)]
        band = lambda n: _read(root / "images" / n / f"{sample_id}.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        if channels == "rgb":
            x = np.stack([r, g, b], axis=-1)
        elif channels == "rgbn":
            x = np.stack([r, g, b, band("nir")], -1)
        elif channels == "rnr":
            nir = band("nir")
            x = standardize(np.stack([r, nir, r], -1))
        else:  # ms (WeedMap RedEdge-M)
            x = np.stack([r, g, b, band("nir"), band("re")], -1)
    mask = _read(root / "masks" / f"{sample_id}.png", cv2.IMREAD_GRAYSCALE).astype(np.uint8)
    return x, mask


def load_cached(root: Path, dataset: str, sample_id: str, channels: str):
    """Comme load_sample, en uint8, avec une copie .npy locale : le décodage PNG et la normalisation par image
    ne sont faits qu'une fois (sinon le CPU, et non le GPU, limite la vitesse d'entraînement)."""
    path = Path("data/_cache") / f"{dataset}_{channels}" / f"{sample_id}.npy"
    if not path.exists():
        x, mask = load_sample(root, dataset, sample_id, channels)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, np.dstack([(x * 255).round().astype(np.uint8), mask]))
        tmp.replace(path)
    a = np.load(path, mmap_mode="r")  # seule la tuile recadrée est lue sur le disque
    return a[:, :, :-1], a[:, :, -1]


def normalize(x: np.ndarray, channels: str, nir_stats=(0.5, 0.25)) -> np.ndarray:
    """Moyenne / écart-type ImageNet pour R, G, B ; statistiques du train pour NIR (et RE).
    Canaux rnr : déjà normalisés par image dans load_sample, on revient à moyenne 0 et écart-type 1."""
    m_nir, s_nir = nir_stats
    if channels == "ms":
        mean, std = IMAGENET_MEAN + [m_nir, m_nir], IMAGENET_STD + [s_nir, s_nir]
    elif channels == "rgb":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif channels == "rgbn":
        mean, std = IMAGENET_MEAN + [m_nir], IMAGENET_STD + [s_nir]
    else:  # rnr
        mean, std = [RNR_MEAN] * 3, [RNR_STD] * 3
    return (x - np.array(mean, np.float32)) / np.array(std, np.float32)


def train_transforms(tile: int) -> A.Compose:
    """Augmentation appliquée UNIQUEMENT à l'entraînement."""
    return A.Compose([
        A.PadIfNeeded(tile, tile, border_mode=cv2.BORDER_REFLECT_101),
        A.RandomCrop(tile, tile),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=0.05, rotate=(-10, 10), p=0.3),
        A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
    ])


def no_aug_transforms(tile: int) -> A.Compose:
    """Variante sans augmentation (expérience E6) : seulement le recadrage."""
    return A.Compose([A.PadIfNeeded(tile, tile, border_mode=cv2.BORDER_REFLECT_101), A.RandomCrop(tile, tile)])


class SegDataset(Dataset):
    """`split` : 'train', 'val' ou 'test', lu dans le fichier splits/*.json commun."""

    def __init__(self, root, dataset, split_file, split, channels="rgb", tile=512,
                 augment=True, nir_stats=(0.5, 0.25), scale=1.0):
        with open(split_file, "r", encoding="utf-8") as f:
            self.ids = json.load(f)[split]
        self.root, self.dataset, self.channels = Path(root), dataset, channels
        self.split, self.nir_stats, self.scale, self.tile = split, nir_stats, scale, tile
        self.tf = (train_transforms(tile) if augment else no_aug_transforms(tile)) if split == "train" else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        x, y = load_cached(self.root, self.dataset, sid, self.channels)
        if self.scale != 1.0:  # expérience E7 : basse résolution
            h, w = y.shape
            size = (int(w * self.scale), int(h * self.scale))
            x, y = np.array(x), np.array(y)
            x = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
            y = cv2.resize(y, size, interpolation=cv2.INTER_NEAREST)
        if self.tf is not None:
            t = self.tile  # recadrage aléatoire avant le reste : évite de copier l'image entière
            h, w = y.shape
            i, j = (int(torch.randint(max(n - t, 0) + 1, (1,))) for n in (h, w))
            out = self.tf(image=np.array(x[i:i + t, j:j + t]), mask=np.array(y[i:i + t, j:j + t]))
            x, y = out["image"], out["mask"]
        x = normalize(np.asarray(x, np.float32) / 255.0, self.channels, self.nir_stats)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y.astype(np.int64)), sid
