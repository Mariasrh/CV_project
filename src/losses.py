"""Pertes : entropie croisée (éventuellement pondérée) + Dice."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int = 3, eps: float = 1.0):
        super().__init__()
        self.num_classes, self.eps = num_classes, eps

    def forward(self, logits, target):
        probs = logits.softmax(1)
        onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        inter = (probs * onehot).sum((0, 2, 3))
        union = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
        return 1 - ((2 * inter + self.eps) / (union + self.eps)).mean()


def class_weights_from_freq(freq) -> torch.Tensor:
    """Poids inverses de la fréquence des pixels (module B), normalisés pour que la culture vaille 1."""
    w = 1.0 / torch.as_tensor(freq, dtype=torch.float32).clamp_min(1e-6)
    return w / w[1]


def build_loss(cfg: dict) -> nn.Module:
    kind = cfg.get("loss", "ce_dice")          # ce | ce_dice | wce_dice
    weights = None
    if kind.startswith("wce"):
        weights = class_weights_from_freq(cfg["class_freq"])  # fréquences calculées sur le train
    ce = nn.CrossEntropyLoss(weight=weights)
    dice = DiceLoss(cfg.get("num_classes", 3))

    class Combined(nn.Module):
        def __init__(self):
            super().__init__()
            self.ce, self.dice = ce, dice

        def forward(self, logits, target):
            loss = self.ce(logits, target)
            return loss + self.dice(logits, target) if kind != "ce" else loss

    return Combined()
