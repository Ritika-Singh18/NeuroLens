"""Reading uploads and the intensity scaling used before each model."""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BadUpload(ValueError):
    pass


@dataclass
class Upload:
    image: np.ndarray                      # 2D float32, original intensities
    truth_mask: np.ndarray | None = None   # 2D bool, only for dataset .mat files
    truth_label: int | None = None         # 0-based class index, only for .mat files
    source_pid: str | None = None


def _gray(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 3:
        if a.shape[2] in (3, 4):
            a = a[..., :3].mean(axis=2)
        else:
            raise BadUpload(f"Unsupported image shape {a.shape}.")
    if a.ndim != 2:
        raise BadUpload(f"Expected a 2D slice, got shape {a.shape}.")
    return a.astype(np.float32)


def read_upload(filename: str, data: bytes, mat_transpose: bool = False) -> Upload:
    name = filename.lower()
    try:
        if name.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
            im = Image.open(io.BytesIO(data))
            im.load()
            if im.mode in ("I;16", "I", "F"):
                return Upload(_gray(np.array(im)))
            return Upload(_gray(np.array(im.convert("L"))))
        if name.endswith(".npy"):
            return Upload(_gray(np.load(io.BytesIO(data), allow_pickle=False)))
        if name.endswith(".mat"):
            return _read_mat(data, mat_transpose)
    except BadUpload:
        raise
    except Exception as e:  # corrupt files, wrong format
        raise BadUpload(f"Could not read '{filename}': {e}") from e
    raise BadUpload("Unsupported file type. Use PNG, JPG, NPY or a dataset .mat file.")


def _read_mat(data: bytes, transpose: bool) -> Upload:
    import h5py

    with h5py.File(io.BytesIO(data), "r") as f:
        g = f["cjdata"]
        img = np.array(g["image"], dtype=np.float32)
        mask = np.array(g["tumorMask"]) > 0 if "tumorMask" in g else None
        label = int(np.array(g["label"]).squeeze()) - 1 if "label" in g else None
        pid = None
        if "PID" in g:
            pid = "".join(chr(int(c)) for c in np.array(g["PID"]).squeeze())
    if transpose:
        img = img.T
        mask = mask.T if mask is not None else None
    return Upload(_gray(img), mask, label, pid)


def resize2d(a: np.ndarray, size: int, mode: str = "bilinear") -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(t, size=(size, size), mode=mode, **kw)[0, 0].numpy()


def scale01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a, dtype=np.float32) if hi - lo < 1e-8 else ((a - lo) / (hi - lo)).astype(np.float32)


def seg_tensor(img256_raw: np.ndarray, mode: str) -> torch.Tensor:
    if mode == "minmax01":
        x = scale01(img256_raw)
    elif mode == "max01":
        mx = float(img256_raw.max())
        x = (img256_raw / mx).astype(np.float32) if mx > 0 else img256_raw.astype(np.float32)
    elif mode == "pm1":
        x = scale01(img256_raw) * 2 - 1
    else:
        raise ValueError(f"unknown seg_norm {mode!r}")
    return torch.from_numpy(x)[None, None]


def cls_tensor(crop01: np.ndarray, mode: str) -> torch.Tensor:
    t = torch.from_numpy(crop01.astype(np.float32))[None, None].repeat(1, 3, 1, 1)
    if mode == "imagenet":
        m = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        s = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return (t - m) / s
    if mode == "01":
        return t
    if mode == "pm1":
        return t * 2 - 1
    raise ValueError(f"unknown cls_norm {mode!r}")
