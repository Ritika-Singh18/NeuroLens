"""The full pipeline: preprocess -> U-Net -> largest blob -> crop -> ResNet18 -> report."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from . import preprocess as pp
from .models import build_classifier, build_segmenter, load_weights
from .report import confidence_band, make_report


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def largest_blob(mask: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def bbox_square_crop(img: np.ndarray, mask: np.ndarray, margin: float, min_side: int):
    """Square crop around the mask: side = margin * longer bbox edge (at least min_side), kept inside the image."""
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    size = img.shape[0]
    side = int(min(size, max(min_side, round(margin * max(y1 - y0, x1 - x0)))))
    top = int(np.clip(round((y0 + y1) / 2 - side / 2), 0, size - side))
    left = int(np.clip(round((x0 + x1) / 2 - side / 2), 0, size - side))
    return img[top:top + side, left:left + side], (top, left, side)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


class Pipeline:
    def __init__(self, cfg: dict, seg_path: Path, cls_path: Path):
        self.cfg = cfg
        if cfg.get("torch_threads"):
            torch.set_num_threads(int(cfg["torch_threads"]))
        self.seg, self.cls = build_segmenter(cfg), build_classifier(len(cfg["class_names"]))
        self.seg_match = load_weights(self.seg, seg_path)
        self.cls_match = load_weights(self.cls, cls_path)
        self.seg.eval()
        self.cls.eval()
        self.fingerprints = {"segmenter": sha256_file(seg_path), "classifier": sha256_file(cls_path)}
        self._lock = threading.Lock()

    @torch.inference_mode()
    def run(self, up: pp.Upload) -> dict:
        c = self.cfg
        n = c["img_size"]
        raw = pp.resize2d(up.image, n)
        view01 = pp.scale01(raw)                       # for display and for the crop
        with self._lock:
            x = pp.seg_tensor(raw, c["seg_norm"])
            prob = torch.sigmoid(self.seg(x))
            if c.get("tta_flip"):
                prob = (prob + torch.sigmoid(self.seg(x.flip(-1))).flip(-1)) / 2
            prob = prob[0, 0].numpy()
        mask = largest_blob(prob > c["seg_threshold"])
        out = {"view01": view01, "prob": prob, "mask": mask, "found": bool(mask.any()), "n_blobs": int(ndi.label(prob > c["seg_threshold"])[1])}
        out.update(type_idx=None, type_name=None, confidence=None, probs=None, crop=None, crop_box=None,
                   cx=None, cy=None, area_px=None, area_pct=None)
        if out["found"]:
            crop, box = bbox_square_crop(view01, mask, c["crop_margin"], c["crop_min"])
            crop = pp.resize2d(crop, c["crop_out"])
            with self._lock:
                p = torch.softmax(self.cls(pp.cls_tensor(crop, c["cls_norm"])), 1)[0].numpy()
            ys, xs = np.where(mask)
            out.update(type_idx=int(p.argmax()), type_name=c["class_names"][int(p.argmax())], confidence=float(p.max()),
                       probs={nm: float(v) for nm, v in zip(c["class_names"], p)}, crop=crop, crop_box=box,
                       cx=float(xs.mean()), cy=float(ys.mean()), area_px=int(mask.sum()),
                       area_pct=float(mask.sum() / (n * n) * 100))
        out["band"] = confidence_band(out["confidence"], c["conf_high"], c["conf_low"]) if out["found"] else None
        out["report"] = make_report(out["found"], out["type_name"], out["confidence"], out["cx"], out["cy"],
                                    out["area_px"], n, c["conf_high"], c["conf_low"])
        if up.truth_mask is not None:  # dataset files carry the expert mask and tumor type
            tm = pp.resize2d(up.truth_mask.astype(np.float32), n, "nearest") > 0.5
            out["truth"] = {"dice": dice(mask, tm), "type": c["class_names"][up.truth_label] if up.truth_label is not None else None,
                            "area_px": int(tm.sum())}
        return out


def render_overlay(view01: np.ndarray, mask: np.ndarray, box, scale: int = 2) -> Image.Image:
    base = Image.fromarray((view01 * 255).astype(np.uint8)).resize((view01.shape[1] * scale,) * 2, Image.BICUBIC).convert("RGB")
    arr = np.array(base, dtype=np.float32)
    if mask.any():
        m = np.kron(mask, np.ones((scale, scale), dtype=bool))
        edge = m & ~ndi.binary_erosion(m, iterations=2)
        arr[m] = arr[m] * 0.65 + np.array([235, 104, 52], dtype=np.float32) * 0.35
        arr[edge] = (255, 214, 10)
        if box is not None:
            t, l, s = (v * scale for v in box)
            arr[t:t + 2, l:l + s] = arr[t + s - 2:t + s, l:l + s] = (80, 190, 255)
            arr[t:t + s, l:l + 2] = arr[t:t + s, l + s - 2:l + s] = (80, 190, 255)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))
