"""Construction des modèles de segmentation sémantique (YOLO11-seg a son propre pipeline : src/yolo_*.py)."""
import segmentation_models_pytorch as smp
import torch.nn as nn
import torch.nn.functional as F


class SegFormerWrapper(nn.Module):
    """SegFormer (Hugging Face) : sorties remises à la taille de l'image d'entrée."""

    def __init__(self, variant: str, in_channels: int, num_classes: int, pretrained: bool = True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:  # poids ImageNet de l'encodeur MiT
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                f"nvidia/mit-{variant}", num_labels=num_classes, num_channels=in_channels,
                ignore_mismatched_sizes=True)
        else:  # configuration par défaut = MiT-B0, poids aléatoires (tests rapides)
            self.net = SegformerForSemanticSegmentation(
                SegformerConfig(num_labels=num_classes, num_channels=in_channels))

    def forward(self, x):
        logits = self.net(pixel_values=x).logits  # 1/4 de la résolution
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(name: str, in_channels: int, num_classes: int = 3, encoder: str | None = None,
                pretrained: bool = True) -> nn.Module:
    name = name.lower()
    weights = "imagenet" if pretrained else None
    if name == "unet":
        return smp.Unet(encoder or "resnet34", encoder_weights=weights,
                        in_channels=in_channels, classes=num_classes)
    if name == "unetplusplus":
        return smp.UnetPlusPlus(encoder or "resnet34", encoder_weights=weights,
                                in_channels=in_channels, classes=num_classes)
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder or "resnet50", encoder_weights=weights,
                                 in_channels=in_channels, classes=num_classes)
    if name == "segformer":
        return SegFormerWrapper(encoder or "b0", in_channels, num_classes, pretrained)
    raise ValueError(f"Modèle inconnu : {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
