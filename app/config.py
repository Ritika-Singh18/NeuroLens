"""Settings. Everything can be overridden with environment variables or models/config.json."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))

DEFAULTS = {
    "img_size": 256,
    "seg_arch": "unet",            # "unet" (v1) or "resnet34unet"
    "seg_base": 8,                 # only used by "unet"
    "seg_file": "FINAL_segmenter_unet_b8.pt",
    "cls_file": "FINAL_classifier_resnet18.pt",
    "tta_flip": False,             # average the prediction with its left-right mirror
    "seg_threshold": 0.5,
    # How the image is scaled before the U-Net. "minmax01" = per-image (x-min)/(max-min).
    # Other options: "max01" (x/max), "pm1" (minmax01 mapped to [-1, 1]).
    "seg_norm": "minmax01",
    "crop_margin": 1.5,
    "crop_min": 48,
    "crop_out": 128,
    # How the crop is scaled before ResNet18. "imagenet" = replicate to 3 channels then ImageNet
    # mean/std. Other options: "01" (3 channels, 0..1) and "pm1" (3 channels, -1..1).
    "cls_norm": "imagenet",
    "class_names": ["meningioma", "glioma", "pituitary tumor"],
    "conf_high": 0.95,
    "conf_low": 0.80,
    # .mat files from the dataset are stored column-major; set true if the brain looks rotated.
    "mat_transpose": False,
    "demo": False,
    "torch_threads": 0,
}


def load_cfg() -> dict:
    cfg = dict(DEFAULTS)
    p = MODEL_DIR / "config.json"
    if p.exists():
        cfg.update(json.loads(p.read_text()))
    if os.getenv("SEG_ARCH"):
        cfg["seg_arch"] = os.environ["SEG_ARCH"]
    if os.getenv("TORCH_THREADS"):
        cfg["torch_threads"] = int(os.environ["TORCH_THREADS"])
    return cfg


def model_paths(cfg: dict) -> tuple[Path, Path]:
    """Checkpoint locations: SEG_PATH / CLS_PATH environment variables win, else file names from the config."""
    seg = Path(os.getenv("SEG_PATH") or MODEL_DIR / cfg["seg_file"])
    cls = Path(os.getenv("CLS_PATH") or MODEL_DIR / cfg["cls_file"])
    return seg, cls
