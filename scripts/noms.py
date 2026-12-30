"""Noms lisibles des modèles dans les figures."""
NOMS = {"unet_rnr": "U-Net", "unetpp_rnr": "U-Net++", "deeplab_rnr": "DeepLabV3+", "segformer_rnr": "SegFormer-B0",
        "yolo11seg_rnr": "YOLO11n-seg", "unet_rgb_ce": "RGB", "unet_rgbn_ce": "RGB + NIR",
        "unet_rgb_wce": "RGB + perte pondérée", "unet_rgbn_wce": "RGB + NIR + perte pondérée"}


def nom(m: str) -> str:
    return NOMS.get(m, NOMS.get(f"{m}_rnr", m))
