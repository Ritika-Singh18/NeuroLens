# %% [markdown]
# # Brain tumor project: v2 training on Kaggle (free GPU)
#
# **What this notebook does** (in order): loads only the **train** and **validation** slices, writes the selection rules to a file
# *before* training, trains four segmentation candidates, repeats the winner with two more seeds, trains a classifier on
# predicted-mask crops, compares everything with the frozen v1 models, and exports a bundle for the app.
#
# **The test set is never opened here.** Run the one-time test evaluation separately, after v2 is frozen.
#
# **Before you run it**
# 1. Upload a private Kaggle *Dataset* containing the `.mat` files (any folder layout) and your `splits/train.csv` and `splits/val.csv` (do not upload `test.csv`).
# 2. In the notebook sidebar: *Add input* -> your dataset. *Session options*: Accelerator **GPU T4 x2** or **P100**, **Internet on** (needed to download ImageNet weights; if it is off, the notebook says so and trains from scratch, which is worse).
# 3. Set `MAT_TRANSPOSE` in the next cell to the value stored in your `models/config.json` (`mat_transpose`) after you ran `verify_on_validation.py`. It keeps slice orientation identical to v1.
# 4. *Run All* (or *Save Version -> Save & Run All* so it keeps running if you close the tab). Everything is saved to `/kaggle/working`; runs resume from their last epoch if the session restarts.

# %%
import os, sys, json, time, math, random, hashlib, datetime, itertools, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
from scipy import ndimage as ndi
from torchvision.models import ResNet34_Weights, resnet18, resnet34

SMOKE = os.environ.get("SMOKE") == "1"          # tiny CPU run used to test this notebook; leave unset on Kaggle
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IN_DIR = Path(os.environ.get("IN_DIR", "/kaggle/input"))
WORK = Path(os.environ.get("WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)

MAT_TRANSPOSE = False          # <- set to your models/config.json value
CFG = dict(
    img=256, crop_margin=1.5, crop_min=48, crop_out=128,
    seg_epochs=60, seg_bs=16, seg_lr=1e-3,
    cls_epochs=25, cls_bs=32, cls_lr=3e-4,
    seed=42, extra_seeds=[1, 2], cls_seeds=[42, 1, 2],
    class_names=["meningioma", "glioma", "pituitary tumor"],
)
if SMOKE:
    CFG.update(seg_epochs=2, cls_epochs=2, seg_bs=8, cls_bs=8, extra_seeds=[1], cls_seeds=[42, 1])
print("device:", DEV, "| torch", torch.__version__, "| smoke" if SMOKE else "")
if DEV == "cpu" and not SMOKE:
    print("WARNING: no GPU. In the sidebar choose Accelerator -> GPU, otherwise this will take hours.")

# v1 numbers (validation set, from the progress report) used only for comparison
V1 = dict(seg_dice=0.765, seg_iou=0.672, e2e_acc=0.914, e2e_macro_f1=0.926, oracle_acc=0.959, poor_wrong=44.1, rest_wrong=5.5)

# %% [markdown]
# ## 1. Model code (identical to `app/models.py`, so exported weights load in the app without changes)

# %%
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

def build_seg(spec, pretrained=True):
    if spec["arch"] == "unet":
        return UNet(base=spec["base"])
    try:
        return ResNet34UNet(pretrained=pretrained)
    except Exception as e:                       # no internet -> cannot download ImageNet weights
        print("!! Could not load pretrained ResNet34 weights (" + str(e)[:80] + "). Training that encoder from scratch.")
        return ResNet34UNet(pretrained=False)


def build_cls(pretrained=True):
    from torchvision.models import ResNet18_Weights
    try:
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    except Exception as e:
        print("!! Could not load pretrained ResNet18 weights (" + str(e)[:80] + "). Training from scratch.")
        m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 3)
    return m


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# %% [markdown]
# ## 2. Load train and validation slices (test is never read)

# %%
def _unzip_if_needed():
    """If the dataset was uploaded as a zip that Kaggle did not unpack, unpack it once into the working folder."""
    import zipfile
    out = WORK / "unzipped"
    if not out.exists():
        for z in IN_DIR.rglob("*.zip"):
            zipfile.ZipFile(z).extractall(out)
    return out


def find_mats():
    mats = {p.stem: p for p in IN_DIR.rglob("*.mat")}
    if not mats:
        mats = {p.stem: p for p in _unzip_if_needed().rglob("*.mat")}
    if not mats:
        raise SystemExit(f"No .mat files found under {IN_DIR}. Add your dataset in the sidebar (Add input).")
    return mats


def find_csv(name):
    hits = sorted(IN_DIR.rglob(f"{name}.csv")) or sorted(_unzip_if_needed().rglob(f"{name}.csv"))
    if not hits:
        raise SystemExit(f"{name}.csv not found under {IN_DIR}. Upload it inside your dataset.")
    return hits[0]


def pick_column(df, stems):
    for c in df.columns:
        vals = {Path(str(v)).stem for v in df[c]}
        if len(vals & stems) >= 0.95 * len(df):
            return c
    raise SystemExit(f"No column of {list(df.columns)} matches the .mat file names.")


def scale01(a):
    lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a, dtype=np.float32) if hi - lo < 1e-8 else ((a - lo) / (hi - lo)).astype(np.float32)


def rs(a, mode):
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(t, size=(CFG["img"],) * 2, mode=mode, **kw)[0, 0].numpy()


def read_mat(path):
    with h5py.File(path, "r") as f:
        g = f["cjdata"]
        img = np.array(g["image"], dtype=np.float32)
        msk = (np.array(g["tumorMask"]) > 0).astype(np.float32)
        lab = int(np.array(g["label"]).squeeze()) - 1
    if MAT_TRANSPOSE:
        img, msk = img.T, msk.T
    return scale01(rs(img, "bilinear")), (rs(msk, "nearest") > 0.5), lab


def load_split(name):
    cache = WORK / f"cache_{name}.npz"
    if cache.exists() and not SMOKE:
        z = np.load(cache)
        return z["X"], z["M"], z["y"]
    mats = find_mats()
    df = pd.read_csv(find_csv(name))
    col = pick_column(df, set(mats))
    X, M, y = [], [], []
    for v in df[col]:
        i, m, l = read_mat(mats[Path(str(v)).stem])
        X.append(i); M.append(m); y.append(l)
    X, M, y = np.stack(X).astype(np.float16), np.stack(M), np.array(y)
    if not SMOKE:
        np.savez(cache, X=X, M=M, y=y)
    print(f"{name}: {len(y)} slices from column '{col}', classes {np.bincount(y, minlength=3).tolist()}")
    return X, M, y


Xtr, Mtr, ytr = load_split("train")
Xva, Mva, yva = load_split("val")
assert len(Xtr) and len(Xva)
# quick visual check of orientation: the brain should look upright (like a normal axial scan)
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    for a, i in zip(ax, (0, len(Xtr) // 2, len(Xtr) - 1)):
        a.imshow(Xtr[i].astype(np.float32), cmap="gray"); a.contour(Mtr[i], colors="r", linewidths=.7); a.axis("off")
    fig.savefig(WORK / "orientation_check.png", dpi=80, bbox_inches="tight")
    if not SMOKE:
        plt.show()
except Exception as e:
    print("(orientation plot skipped:", e, ")")

gX = lambda a: torch.from_numpy(a.astype(np.float32))[:, None].to(DEV)
tXtr, tMtr = gX(Xtr), gX(Mtr)
tXva = gX(Xva)

# %% [markdown]
# ## 3. Selection rules, written down BEFORE any training
# The file is created once and never overwritten, so it is a timestamped record that the rules came first.

# %%
PROTOCOL = WORK / "PROTOCOL_v2.json"
if not PROTOCOL.exists():
    PROTOCOL.write_text(json.dumps({
        "written_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "data": "train and validation only; the test set is not loaded in this notebook",
        "stage1": "4 segmentation candidates, seed 42, same epochs; metric = best validation mean per-slice Dice (threshold 0.5)",
        "stage1_rule": "winner = highest Dice; if a candidate with fewer parameters is within 0.01 Dice of the highest, the smaller one wins",
        "stage2": "winner re-trained with extra seeds; report mean and std of best validation Dice; final segmenter = the seed with the highest validation Dice",
        "tta_rule": "use left-right flip averaging only if it raises validation Dice by at least 0.002",
        "threshold_rule": "threshold chosen from {0.4, 0.5, 0.6}; use a value other than 0.5 only if it raises validation Dice by at least 0.005",
        "classifier": "ResNet18 trained on crops with jitter, half from the final segmenter's predicted masks; metric = end-to-end validation macro-F1 (slices with no predicted tumor count as wrong); best epoch and best seed by that metric",
        "v2_replaces_v1_only_if": "end-to-end validation macro-F1 of v2 is higher than v1 (0.926); otherwise v1 stays",
        "config": CFG, "mat_transpose": MAT_TRANSPOSE,
    }, indent=1))
print(PROTOCOL.read_text()[:1500])

# %% [markdown]
# ## 4. Training utilities

# %%
def augment(x, m=None):
    """Random flip, rotation +-15 deg, scale +-10 %, shift +-5 %, brightness/contrast. Same geometry for the mask."""
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(15)
    s = 1 / (1 + (torch.rand(B, device=x.device) * 2 - 1) * 0.10)
    fl = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0)
    tx, ty = ((torch.rand(B, device=x.device) * 2 - 1) * 0.05 for _ in range(2))
    c, sn = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([c * fl, -sn, tx], 1), torch.stack([sn * fl, c, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    xo = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ct = 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.15
    br = (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.05
    xo = ((xo - 0.5) * ct + 0.5 + br).clamp(0, 1)
    if m is None:
        return xo
    return xo, (F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5).float()


def dice_loss(lo, y):
    p = torch.sigmoid(lo)
    i = (p * y).sum((1, 2, 3)); d = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return (1 - (2 * i + 1) / (d + 1)).mean()


def ftversky_loss(lo, y, a=0.3, b=0.7, g=0.75):
    p = torch.sigmoid(lo)
    tp = (p * y).sum((1, 2, 3)); fp = (p * (1 - y)).sum((1, 2, 3)); fn = ((1 - p) * y).sum((1, 2, 3))
    return ((1 - (tp + 1) / (tp + a * fp + b * fn + 1)) ** g).mean()


def seg_loss(kind, lo, y):
    bce = F.binary_cross_entropy_with_logits(lo, y)
    return bce + (dice_loss(lo, y) if kind == "bce_dice" else ftversky_loss(lo, y))


@torch.no_grad()
def predict_probs(model, X, tta=False, bs=32):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
            p = torch.sigmoid(model(x).float())
            if tta:
                p = (p + torch.sigmoid(model(x.flip(-1)).float()).flip(-1)) / 2
        out.append(p[:, 0].float().cpu())
    return torch.cat(out).numpy()


def slice_metrics(P, M, thr=0.5):
    pr = P > thr
    inter = (pr & M).sum((1, 2)).astype(np.float64)
    ps, ts = pr.sum((1, 2)), M.sum((1, 2))
    dice = np.where(ps + ts == 0, 1.0, 2 * inter / np.maximum(ps + ts, 1))
    iou = np.where(ps + ts == 0, 1.0, inter / np.maximum(ps + ts - inter, 1))
    return dice, iou


def train_seg(name, spec, seed):
    tag = f"{name}_s{seed}"
    last, best_p = WORK / f"seg_{tag}_last.pt", WORK / f"seg_{tag}_best.pt"
    set_seed(seed)
    model = build_seg(spec, pretrained=not SMOKE).to(DEV)
    E, bs = CFG["seg_epochs"], CFG["seg_bs"]
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["seg_lr"], weight_decay=1e-4)
    warm = 2
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, E - warm))) * 0.98 + 0.02)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    start, best, best_ep, log = 0, -1.0, -1, []
    if last.exists():
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, log = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["log"]
        print(f"[{tag}] resuming at epoch {start}")
    t0, N = time.time(), len(tXtr)
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    for ep in range(start, E):
        model.train(); perm = torch.randperm(N, generator=g).to(DEV); tl = 0.0; nb = 0
        for i in range(0, N - bs + 1, bs):
            idx = perm[i:i + bs]
            x, m = augment(tXtr[idx], tMtr[idx])
            with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
                loss = seg_loss(spec["loss"], model(x).float(), m)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        sched.step()
        d, io = slice_metrics(predict_probs(model, tXva), Mva)
        log.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), val_dice=float(d.mean()), val_iou=float(io.mean())))
        if d.mean() > best:
            best, best_ep = float(d.mean()), ep + 1
            torch.save(model.state_dict(), best_p)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best, best_ep=best_ep, log=log), last)
        if (ep + 1) % 5 == 0 or ep + 1 == E or SMOKE:
            print(f"[{tag}] epoch {ep + 1}/{E}  loss {tl / max(nb, 1):.3f}  val Dice {d.mean():.3f}  best {best:.3f} (epoch {best_ep})  {time.time() - t0:.0f}s")
    pd.DataFrame(log).to_csv(WORK / f"log_seg_{tag}.csv", index=False)
    return dict(name=name, seed=seed, params=n_params(model), best_dice=best, best_epoch=best_ep, ckpt=str(best_p), spec=spec)


# %% [markdown]
# ## 5. Stage 1: four segmentation candidates (seed 42)

# %%
CANDIDATES = {
    "unet16":     dict(arch="unet", base=16, loss="bce_dice"),
    "unet32":     dict(arch="unet", base=32, loss="bce_dice"),
    "r34unet":    dict(arch="resnet34unet", loss="bce_dice"),
    "r34unet_ft": dict(arch="resnet34unet", loss="bce_ftversky"),
}
stage1 = [train_seg(n, s, CFG["seed"]) for n, s in CANDIDATES.items()]
S1 = pd.DataFrame(stage1)[["name", "params", "best_dice", "best_epoch"]].sort_values("best_dice", ascending=False)
S1.to_csv(WORK / "stage1_candidates.csv", index=False)
print(S1.to_string(index=False))

top = max(stage1, key=lambda r: r["best_dice"])
close = [r for r in stage1 if top["best_dice"] - r["best_dice"] <= 0.01]
winner = min(close, key=lambda r: r["params"])          # rule: smaller model wins when within 0.01 Dice
print(f"\nWINNER (pre-registered rule): {winner['name']}  Dice {winner['best_dice']:.3f}  ({winner['params']:,} parameters)")

# %% [markdown]
# ## 6. Stage 2: more seeds for the winner (stability) and the choice of the final segmenter

# %%
runs = [winner] + [train_seg(winner["name"], winner["spec"], s) for s in CFG["extra_seeds"]]
dd = np.array([r["best_dice"] for r in runs])
print(f"{winner['name']} over {len(runs)} seeds: Dice {dd.mean():.3f} +- {dd.std():.3f}  (each: {np.round(dd, 3).tolist()})")
final_seg = max(runs, key=lambda r: r["best_dice"])
seg_model = build_seg(final_seg["spec"], pretrained=False).to(DEV)
seg_model.load_state_dict(torch.load(final_seg["ckpt"], map_location=DEV))

# TTA and threshold, decided by the written rules
P0 = predict_probs(seg_model, tXva, tta=False)
P1 = predict_probs(seg_model, tXva, tta=True)
d0, d1 = slice_metrics(P0, Mva)[0].mean(), slice_metrics(P1, Mva)[0].mean()
USE_TTA = bool(d1 - d0 >= 0.002)
P = P1 if USE_TTA else P0
print(f"flip TTA: {d0:.4f} -> {d1:.4f}  => use TTA: {USE_TTA}")
thr_scores = {t: slice_metrics(P, Mva, t)[0].mean() for t in (0.4, 0.5, 0.6)}
THR = max(thr_scores, key=thr_scores.get)
THR = THR if thr_scores[THR] - thr_scores[0.5] >= 0.005 else 0.5
print("threshold scores:", {k: round(float(v), 4) for k, v in thr_scores.items()}, "=> threshold", THR)
dice_v, iou_v = slice_metrics(P, Mva, THR)
print(f"FINAL SEGMENTER on validation: Dice {dice_v.mean():.3f}  IoU {iou_v.mean():.3f}   (v1: {V1['seg_dice']} / {V1['seg_iou']})")

# %% [markdown]
# ## 7. Classifier trained on crops like the ones the pipeline produces
# Half of the training crops come from the final segmenter's predicted masks, half from true masks, with random margin and shift.

# %%
def largest_bbox(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    ys, xs = np.where(lab == int(np.argmax(sizes)) + 1)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def box(bb, margin, shift=(0.0, 0.0)):
    """Square box (top, left, side) around bb, same rule as the app, optionally shifted by a fraction of its side."""
    S = CFG["img"]
    y0, y1, x0, x1 = bb
    side = int(min(S, max(CFG["crop_min"], round(margin * max(y1 - y0, x1 - x0)))))
    top = int(np.clip(round((y0 + y1) / 2 - side / 2 + shift[0] * side), 0, S - side))
    left = int(np.clip(round((x0 + x1) / 2 - side / 2 + shift[1] * side), 0, S - side))
    return top, left, side


def crop_batch(X, idx, boxes):
    o = CFG["crop_out"]
    return torch.cat([F.interpolate(X[i:i + 1, :, t:t + s, l:l + s], size=(o, o), mode="bilinear", align_corners=False) for i, (t, l, s) in zip(idx, boxes)])


IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
to_in = lambda c: (c.repeat(1, 3, 1, 1) - IM_MEAN) / IM_STD

bb_gt_tr = [largest_bbox(m) or (0, 1, 0, 1) for m in Mtr]
Ptr = predict_probs(seg_model, tXtr, tta=USE_TTA)
bb_pr_tr = [largest_bbox(p > THR) or g for p, g in zip(Ptr, bb_gt_tr)]
print("train slices where the final segmenter found nothing (GT box used instead):", sum(largest_bbox(p > THR) is None for p in Ptr))

pred_bb_va = [largest_bbox(p > THR) for p in P]                     # validation boxes from the final segmenter
gt_bb_va = [largest_bbox(m) for m in Mva]


@torch.no_grad()
def classify(model, X, bbs, margin=None):
    model.eval(); idx = [i for i, b in enumerate(bbs) if b is not None]
    pr = np.full((len(bbs), 3), np.nan, dtype=np.float32)
    for k in range(0, len(idx), 64):
        ii = idx[k:k + 64]
        c = crop_batch(X, ii, [box(bbs[i], margin or CFG["crop_margin"]) for i in ii])
        with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
            pr[ii] = torch.softmax(model(to_in(c)).float(), 1).cpu().numpy()
    return pr


def macro_f1(y, pred):
    f = []
    for c in range(3):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def e2e(model):
    pr = classify(model, tXva, pred_bb_va)
    pred = np.where(np.isnan(pr[:, 0]), -1, np.nan_to_num(pr).argmax(1))      # nothing found -> wrong
    return float((pred == yva).mean()), macro_f1(yva, pred), pr


def train_cls(seed):
    tag = f"cls_s{seed}"
    last, best_p = WORK / f"{tag}_last.pt", WORK / f"{tag}_best.pt"
    set_seed(seed)
    model = build_cls(pretrained=not SMOKE).to(DEV)
    E, bs = CFG["cls_epochs"], CFG["cls_bs"]
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["cls_lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    start, best, best_ep, log = 0, -1.0, -1, []
    if last.exists():
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, log = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["log"]
    rng = np.random.default_rng(seed); yt = torch.from_numpy(ytr).to(DEV); N = len(ytr); t0 = time.time()
    for ep in range(start, E):
        model.train(); perm = rng.permutation(N); tl = 0.0; nb = 0
        for i in range(0, N - bs + 1, bs):
            idx = perm[i:i + bs]
            boxes = []
            for j in idx:
                bb = bb_pr_tr[j] if rng.random() < 0.5 else bb_gt_tr[j]
                mg = rng.uniform(1.3, 1.8) if rng.random() < 0.7 else CFG["crop_margin"]
                boxes.append(box(bb, mg, rng.uniform(-0.08, 0.08, 2)))
            c = augment(crop_batch(tXtr, idx, boxes))
            with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
                loss = F.cross_entropy(model(to_in(c)).float(), yt[idx], weight=cw, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        sched.step()
        acc, f1, _ = e2e(model)
        log.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), val_e2e_acc=acc, val_e2e_macro_f1=f1))
        if f1 > best:
            best, best_ep = f1, ep + 1
            torch.save(model.state_dict(), best_p)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best, best_ep=best_ep, log=log), last)
        if (ep + 1) % 5 == 0 or ep + 1 == E or SMOKE:
            print(f"[{tag}] epoch {ep + 1}/{E}  loss {tl / max(nb, 1):.3f}  val e2e acc {acc:.3f} macro-F1 {f1:.3f}  best {best:.3f} (epoch {best_ep})  {time.time() - t0:.0f}s")
    pd.DataFrame(log).to_csv(WORK / f"log_{tag}.csv", index=False)
    return dict(seed=seed, best_macro_f1=best, best_epoch=best_ep, ckpt=str(best_p))


cls_runs = [train_cls(s) for s in CFG["cls_seeds"]]
ff = np.array([r["best_macro_f1"] for r in cls_runs])
print(f"classifier over {len(cls_runs)} seeds: end-to-end val macro-F1 {ff.mean():.3f} +- {ff.std():.3f}")
final_cls = max(cls_runs, key=lambda r: r["best_macro_f1"])
cls_model = build_cls(pretrained=False).to(DEV)
cls_model.load_state_dict(torch.load(final_cls["ckpt"], map_location=DEV))

# %% [markdown]
# ## 8. Final validation report: v2 against v1, and the error-propagation table

# %%
acc, f1, pr_pred = e2e(cls_model)
pr_gt = classify(cls_model, tXva, gt_bb_va)
oracle_acc = float((pr_gt.argmax(1) == yva).mean()); oracle_f1 = macro_f1(yva, pr_gt.argmax(1))
pred_lab = np.where(np.isnan(pr_pred[:, 0]), -1, np.nan_to_num(pr_pred).argmax(1))
wrong = pred_lab != yva
rows = []
for th in (0.1, 0.3, 0.5, 0.7):
    poor = dice_v < th
    rows.append(dict(threshold=th, n_poor=int(poor.sum()), poor_wrong_pct=round(100 * wrong[poor].mean(), 1) if poor.any() else None,
                     rest_wrong_pct=round(100 * wrong[~poor].mean(), 1)))
prop = pd.DataFrame(rows)
per_class_dice = {CFG["class_names"][c]: round(float(dice_v[yva == c].mean()), 3) for c in range(3)}
per_class_acc = {CFG["class_names"][c]: round(float((pred_lab[yva == c] == c).mean()), 3) for c in range(3)}

report = dict(
    segmenter=dict(name=final_seg["name"], params=final_seg["params"], seed=final_seg["seed"], tta_flip=USE_TTA, threshold=THR,
                   val_dice=round(float(dice_v.mean()), 4), val_iou=round(float(iou_v.mean()), 4), seed_dice_mean=round(float(dd.mean()), 4),
                   seed_dice_std=round(float(dd.std()), 4), dice_by_class=per_class_dice, slices_dice_below_0_3=int((dice_v < 0.3).sum()), n_val=int(len(dice_v))),
    classifier=dict(seed=final_cls["seed"], best_epoch=final_cls["best_epoch"], val_e2e_acc=round(acc, 4), val_e2e_macro_f1=round(f1, 4),
                    oracle_acc=round(oracle_acc, 4), oracle_macro_f1=round(oracle_f1, 4), acc_by_class=per_class_acc,
                    seed_f1_mean=round(float(ff.mean()), 4), seed_f1_std=round(float(ff.std()), 4)),
    propagation=prop.to_dict("records"), v1_reference=V1,
)
better = f1 > V1["e2e_macro_f1"]
report["v2_beats_v1_on_rule"] = bool(better)
print(json.dumps(report, indent=1))
print("\n" + ("v2 beats v1 on the pre-registered rule (end-to-end validation macro-F1)." if better else "v2 does NOT beat v1 on the rule: keep v1 in the app."))
print(prop.to_string(index=False))

# %% [markdown]
# ## 9. Export the bundle for the app

# %%
EXP = WORK / "export_v2"
EXP.mkdir(exist_ok=True)
torch.save({"model_state": seg_model.state_dict(), "meta": {"arch": final_seg["spec"]["arch"], "name": final_seg["name"]}}, EXP / "FINAL_segmenter_v2.pt")
torch.save(cls_model.state_dict(), EXP / "FINAL_classifier_v2.pt")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
app_cfg = dict(seg_arch=final_seg["spec"]["arch"], seg_base=final_seg["spec"].get("base", 8), seg_file="FINAL_segmenter_v2.pt", cls_file="FINAL_classifier_v2.pt",
               seg_norm="minmax01", cls_norm="imagenet", seg_threshold=THR, tta_flip=USE_TTA, mat_transpose=MAT_TRANSPOSE)
(EXP / "config.json").write_text(json.dumps(app_cfg, indent=1))
report["sha256"] = {"segmenter": sha(EXP / "FINAL_segmenter_v2.pt"), "classifier": sha(EXP / "FINAL_classifier_v2.pt")}
(EXP / "results_v2_validation.json").write_text(json.dumps(report, indent=1))
for f in ("PROTOCOL_v2.json", "stage1_candidates.csv"):
    (EXP / f).write_bytes((WORK / f).read_bytes())
for f in WORK.glob("log_*.csv"):
    (EXP / f.name).write_bytes(f.read_bytes())
import shutil
shutil.make_archive(str(WORK / "model_bundle_v2"), "zip", EXP)
print("Download", WORK / "model_bundle_v2.zip", "from the Output tab (right side).")
print("Files:", sorted(p.name for p in EXP.iterdir()))
print("\nNEXT: unzip next to your app (models/ folder, keep the v1 files), run verify_on_validation.py, and only then do the one-time test evaluation.")
