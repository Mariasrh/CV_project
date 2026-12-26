"""Inférence par fenêtre glissante sur l'image entière (tuiles 512, pas 384)."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def sliding_window(model, x: torch.Tensor, num_classes: int = 3, tile: int = 512, stride: int = 384) -> torch.Tensor:
    """x : (1, C, H, W) normalisé. Renvoie les logits moyennés (1, K, H, W)."""
    _, _, h, w = x.shape
    ph, pw = max(tile - h, 0), max(tile - w, 0)
    x = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    H, W = x.shape[-2:]
    out = torch.zeros((1, num_classes, H, W), device=x.device)
    cnt = torch.zeros((1, 1, H, W), device=x.device)
    ys = list(range(0, max(H - tile, 0) + 1, stride))
    xs = list(range(0, max(W - tile, 0) + 1, stride))
    if ys[-1] != H - tile:
        ys.append(H - tile)
    if xs[-1] != W - tile:
        xs.append(W - tile)
    for y0 in ys:
        for x0 in xs:
            out[..., y0:y0 + tile, x0:x0 + tile] += model(x[..., y0:y0 + tile, x0:x0 + tile]).float()
            cnt[..., y0:y0 + tile, x0:x0 + tile] += 1
    return (out / cnt)[..., :h, :w]
