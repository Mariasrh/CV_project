"""Métriques à partir d'une matrice de confusion cumulée sur tous les pixels."""
import numpy as np

CLASSES = ["sol", "culture", "adventice"]


class ConfusionMatrix:
    def __init__(self, num_classes: int = 3):
        self.n = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)  # lignes = vérité, colonnes = prédiction

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        k = (target >= 0) & (target < self.n)
        self.mat += np.bincount(self.n * target[k].astype(int) + pred[k].astype(int),
                                minlength=self.n ** 2).reshape(self.n, self.n)

    def scores(self) -> dict:
        tp = np.diag(self.mat).astype(float)
        fp = self.mat.sum(0) - tp
        fn = self.mat.sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / np.maximum(tp + fn, 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        out = {"mIoU": float(iou.mean()), "mDice": float(dice.mean()),
               "pixel_acc": float(tp.sum() / max(self.mat.sum(), 1))}
        for i, c in enumerate(CLASSES[: self.n]):
            out.update({f"IoU_{c}": float(iou[i]), f"Dice_{c}": float(dice[i]),
                        f"precision_{c}": float(prec[i]), f"recall_{c}": float(rec[i]), f"F1_{c}": float(f1[i])})
        return out

    def normalized(self) -> np.ndarray:
        """Matrice normalisée par ligne (pour la figure de confusion)."""
        return self.mat / np.maximum(self.mat.sum(1, keepdims=True), 1)
