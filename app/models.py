"""Model definitions and a forgiving checkpoint loader."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet18, resnet34


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Standard U-Net, channels base*[1,2,4,8,16]. base=8 gives exactly 486,409 parameters."""

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 8):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]
        self.pool = nn.MaxPool2d(2)
        self.enc1, self.enc2 = DoubleConv(in_ch, c[0]), DoubleConv(c[0], c[1])
        self.enc3, self.enc4 = DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])
        self.bott = DoubleConv(c[3], c[4])
        self.up4, self.dec4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2), DoubleConv(c[4], c[3])
        self.up3, self.dec3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2), DoubleConv(c[3], c[2])
        self.up2, self.dec2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2), DoubleConv(c[2], c[1])
        self.up1, self.dec1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2), DoubleConv(c[1], c[0])
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bott(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)  # logits


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al.): one importance value per pixel scales the skip features."""

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.wx = nn.Sequential(nn.Conv2d(f_l, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.wg(g) + self.wx(x)))


class AttUNet(UNet):
    """U-Net with attention gates on the four skip connections (492,161 parameters at base 8)."""

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 8):
        super().__init__(in_ch, out_ch, base)
        c = [base * 2 ** i for i in range(5)]
        self.a4 = AttentionGate(c[3], c[3], max(c[3] // 2, 1))
        self.a3 = AttentionGate(c[2], c[2], max(c[2] // 2, 1))
        self.a2 = AttentionGate(c[1], c[1], max(c[1] // 2, 1))
        self.a1 = AttentionGate(c[0], c[0], max(c[0] // 2, 1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bott(self.pool(e4))
        g4 = self.up4(b); d = self.dec4(torch.cat([g4, self.a4(g4, e4)], 1))
        g3 = self.up3(d); d = self.dec3(torch.cat([g3, self.a3(g3, e3)], 1))
        g2 = self.up2(d); d = self.dec2(torch.cat([g2, self.a2(g2, e2)], 1))
        g1 = self.up1(d); d = self.dec1(torch.cat([g1, self.a1(g1, e1)], 1))
        return self.head(d)  # logits


class _Up(nn.Module):
    def __init__(self, cin: int, skip: int, cout: int):
        super().__init__()
        self.conv = DoubleConv(cin + skip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class ResNet34UNet(nn.Module):
    """U-Net with a ResNet34 encoder (ImageNet-pretrained when training). Grayscale input scaled 0..1."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            self.conv1.weight.copy_(r.conv1.weight.sum(1, keepdim=True))
        self.bn1, self.relu, self.maxpool = r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up3, self.up2, self.up1, self.up0 = _Up(512, 256, 256), _Up(256, 128, 128), _Up(128, 64, 64), _Up(64, 64, 32)
        self.head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        z = (x - 0.449) / 0.226
        x0 = self.relu(self.bn1(self.conv1(z)))        # 1/2
        x1 = self.layer1(self.maxpool(x0))             # 1/4
        x2 = self.layer2(x1)                           # 1/8
        x3 = self.layer3(x2)                           # 1/16
        x4 = self.layer4(x3)                           # 1/32
        d = self.up0(self.up1(self.up2(self.up3(x4, x3), x2), x1), x0)
        return self.head(F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False))  # logits


def build_segmenter(cfg: dict) -> nn.Module:
    arch = cfg.get("seg_arch", "unet")
    if arch == "unet":
        return UNet(base=cfg["seg_base"])
    if arch == "attunet":
        return AttUNet(base=cfg["seg_base"])
    if arch == "resnet34unet":
        return ResNet34UNet(pretrained=False)
    raise ValueError(f"unknown seg_arch {arch!r}")


def build_classifier(num_classes: int = 3) -> nn.Module:
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


_WRAPPER_KEYS = ("model_state", "model_state_dict", "state_dict", "model", "net", "weights")


def extract_state_dict(obj) -> dict:
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict):
        for k in _WRAPPER_KEYS:
            if k in obj and isinstance(obj[k], (dict, nn.Module)):
                return extract_state_dict(obj[k])
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj
    raise RuntimeError(f"Could not find a state_dict in the checkpoint (type {type(obj).__name__}, "
                       f"keys {list(obj)[:10] if isinstance(obj, dict) else '-'}).")


def _strip(sd: dict) -> dict:
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_weights(model: nn.Module, path: Path) -> str:
    """Load a checkpoint into `model`. Returns how it matched: 'exact', 'by-order' or 'by-shape'.

    Exact names are tried first. If the names differ (for example the notebook called a layer
    something else) but the architecture is the same, tensors are matched by registration order,
    then by order inside each shape group. A genuine architecture mismatch raises an error.
    """
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # checkpoints that also hold numpy scalars, records, etc.
        obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = _strip(extract_state_dict(obj))
    try:
        model.load_state_dict(sd, strict=True)
        return "exact"
    except RuntimeError:
        pass
    target = model.state_dict()
    src_items, tgt_items = list(sd.items()), list(target.items())
    if [tuple(v.shape) for _, v in src_items] == [tuple(v.shape) for _, v in tgt_items]:
        model.load_state_dict({k: v for (k, _), (_, v) in zip(tgt_items, src_items)}, strict=True)
        return "by-order"
    groups_s, groups_t = defaultdict(list), defaultdict(list)
    for k, v in src_items:
        groups_s[tuple(v.shape)].append(v)
    for k, v in tgt_items:
        groups_t[tuple(v.shape)].append(k)
    if {s: len(g) for s, g in groups_s.items()} == {s: len(g) for s, g in groups_t.items()}:
        new = {}
        for shape, keys in groups_t.items():
            for k, v in zip(keys, groups_s[shape]):
                new[k] = v
        model.load_state_dict(new, strict=True)
        return "by-shape"
    missing = sorted(set(target) - set(sd))[:6]
    extra = sorted(set(sd) - set(target))[:6]
    raise RuntimeError(
        f"Checkpoint {path.name} does not match the architecture. Missing e.g. {missing}; unexpected e.g. {extra}. "
        "Run tools/inspect_checkpoint.py on this file and send the output.")
