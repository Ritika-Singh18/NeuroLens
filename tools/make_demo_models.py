"""Train tiny DEMO models on synthetic images so the app can be tried without your real checkpoints.

    python tools/make_demo_models.py            # writes models_demo/
    MODEL_DIR=models_demo SEG_PATH=models_demo/seg.pt CLS_PATH=models_demo/cls.pt uvicorn app.main:app

These models know nothing about real MRI. Never use their output for anything but testing the interface.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models import UNet, build_classifier  # noqa: E402

N = 256
rng = np.random.default_rng(0)
yy, xx = np.mgrid[:N, :N]


def synth(kind: int | None = None):
    """Fake 'slice': grey head ellipse + one bright lesion. kind 0 round/large, 1 ring, 2 small bright."""
    img = rng.normal(0.02, 0.01, (N, N)).astype(np.float32)
    head = ((xx - 128) / 100) ** 2 + ((yy - 128) / 115) ** 2 < 1
    img[head] = 0.35 + rng.normal(0, 0.04, head.sum())
    kind = int(rng.integers(3)) if kind is None else kind
    cx, cy = rng.integers(80, 176, 2)
    r = {0: rng.integers(22, 34), 1: rng.integers(20, 30), 2: rng.integers(8, 14)}[kind]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    m = d < r
    img[m] = 0.9 if kind != 1 else 0.7
    if kind == 1:
        img[d < r * 0.5] = 0.25
    img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    return img.astype(np.float32), m, kind


def crop128(img, m):
    ys, xs = np.where(m)
    side = int(max(48, round(1.5 * max(np.ptp(ys) + 1, np.ptp(xs) + 1))))
    top = int(np.clip((ys.min() + ys.max()) // 2 - side // 2, 0, N - side))
    left = int(np.clip((xs.min() + xs.max()) // 2 - side // 2, 0, N - side))
    c = torch.from_numpy(img[top:top + side, left:left + side])[None, None]
    return F.interpolate(c, size=(128, 128), mode="bilinear", align_corners=False)[0, 0]


def main(out: Path):
    out.mkdir(exist_ok=True)
    torch.manual_seed(0)
    seg = UNet(base=8)
    opt = torch.optim.Adam(seg.parameters(), 3e-3)
    for step in range(160):
        batch = [synth() for _ in range(8)]
        x = torch.from_numpy(np.stack([b[0] for b in batch]))[:, None]
        y = torch.from_numpy(np.stack([b[1] for b in batch]).astype(np.float32))[:, None]
        lo = seg(x)
        p = torch.sigmoid(lo)
        loss = F.binary_cross_entropy_with_logits(lo, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 40 == 0:
            print("seg step", step, round(loss.item(), 3), flush=True)
    torch.save({"model_state": seg.state_dict(), "note": "DEMO model on synthetic data"}, out / "seg.pt")

    cls = build_classifier(3)
    opt = torch.optim.AdamW(cls.parameters(), 1e-3)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    cls.train()
    for step in range(120):
        items = [synth(int(k)) for k in rng.integers(0, 3, 16)]
        x = torch.stack([crop128(i, m) for i, m, _ in items])[:, None].repeat(1, 3, 1, 1)
        y = torch.tensor([k for _, _, k in items])
        loss = F.cross_entropy(cls((x - mean) / std), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 40 == 0:
            print("cls step", step, round(loss.item(), 3), flush=True)
    torch.save(cls.state_dict(), out / "cls.pt")
    (out / "config.json").write_text(json.dumps({"demo": True, "class_names": ["class A (round)", "class B (ring)", "class C (small)"]}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "models_demo")
