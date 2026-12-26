"""Full, paper-grade evaluation of the frozen models on one split (validation or test).

  python tools/final_eval.py --mat-dir "C:\\...\\brain_tumor_data" --csv splits/val.csv  --out eval_val
  python tools/final_eval.py --mat-dir "C:\\...\\brain_tumor_data" --csv splits/test.csv --out eval_test --open-test

Writes into --out:  results.json (all numbers), per_slice.csv, confusion_matrices.png, qualitative.png
It reports: Dice, IoU, HD95 (pixels, 256x256 image), class-wise Dice, confusion matrices, balanced accuracy,
per-class precision / recall / F1, macro-F1, paired oracle-vs-predicted ROI results (gap, downgrades, upgrades),
report-field correctness (type, area tolerance, location tolerance, schema validity, failure flag),
and group-level bootstrap 95% intervals (all slices of a sampled group are kept together).
The test split is only opened when --open-test is given: run it ONCE, after the models are frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app import preprocess as pp  # noqa: E402
from app.inference import Pipeline, bbox_square_crop, largest_blob  # noqa: E402

NAMES = ["meningioma", "glioma", "pituitary tumor"]
AREA_TOL, LOC_TOL_PX = 0.30, 20.0


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def surface(m):
    return m & ~ndi.binary_erosion(m)


def hd95(a, b):
    if not a.any() or not b.any():
        return float("nan")
    sa, sb = surface(a), surface(b)
    da = ndi.distance_transform_edt(~sb)[sa]
    db = ndi.distance_transform_edt(~sa)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def conf_mat(y, p, k=3):
    """rows = true class, columns = predicted class 0..k-1 plus a last column for 'no tumor found'."""
    cm = np.zeros((k, k + 1), dtype=int)
    for t, q in zip(y, p):
        cm[t, k if q < 0 else q] += 1
    return cm


def class_metrics(y, p, k=3):
    y, p = np.asarray(y), np.asarray(p)
    rec, prec, f1 = [], [], []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        rec.append(tp / (tp + fn) if tp + fn else np.nan)
        prec.append(tp / (tp + fp) if tp + fp else 0.0)
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)
    return dict(recall=rec, precision=prec, f1=f1, macro_f1=float(np.nanmean(f1)),
                balanced_acc=float(np.nanmean(rec)), acc=float((y == p).mean()))


SCHEMA = [r"^AUTOMATED ASSISTIVE REPORT", r"^Finding: ", r"^Machine-generated\. Must be reviewed"]
FOUND_LINES = [r"^Predicted type: (meningioma|glioma|pituitary tumor) \(model confidence \d+%\)$",
               r"^Location \(image coordinates, \d+x\d+\): centre x=\d+, y=\d+ -> ",
               r"^Estimated size: \d+ pixels \("]


def schema_ok(text: str, found: bool) -> bool:
    L = text.split("\n")
    if not (re.match(SCHEMA[0], L[0]) and re.match(SCHEMA[2], L[-1])):
        return False
    if found:
        return L[1] == "Finding: tumor region detected" and all(any(re.match(r, l) for l in L) for r in FOUND_LINES)
    return "no tumor region found" in L[1] and not any(l.startswith(("Predicted type", "Estimated size", "Location")) for l in L)


def run_slice(pipe, up, cfg):
    res = pipe.run(up)
    n = cfg["img_size"]
    tm = pp.resize2d(up.truth_mask.astype(np.float32), n, "nearest") > 0.5
    pm = res["mask"]
    out = dict(found=res["found"], dice=dice(pm, tm), iou=iou(pm, tm), hd95=hd95(pm, tm), area_true=int(tm.sum()), area_pred=int(pm.sum()),
               pred=res["type_idx"] if res["found"] else -1, conf=res["confidence"] or np.nan, report_schema_ok=schema_ok(res["report"], res["found"]))
    # oracle ROI: same crop rule, built from the expert mask; same frozen classifier
    crop, _ = bbox_square_crop(res["view01"], tm, cfg["crop_margin"], cfg["crop_min"])
    crop = pp.resize2d(crop, cfg["crop_out"])
    with torch.inference_mode():
        po = torch.softmax(pipe.cls(pp.cls_tensor(crop, cfg["cls_norm"])), 1)[0].numpy()
    out.update(oracle=int(po.argmax()), oracle_conf=float(po.max()))
    if res["found"] and tm.any():
        ty, tx = np.where(tm); py, px = np.where(pm)
        out["loc_err_px"] = float(np.hypot(ty.mean() - py.mean(), tx.mean() - px.mean()))
    else:
        out["loc_err_px"] = np.nan
    return out, res, tm


def boot(df, fn, groups, reps, rng):
    idx = {g: np.where(df["group"].values == g)[0] for g in groups}
    vals = []
    for _ in range(reps):
        pick = rng.choice(groups, len(groups), replace=True)
        vals.append(fn(df.iloc[np.concatenate([idx[g] for g in pick])]))
    v = np.array(vals, dtype=float)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat-dir", required=True, type=Path)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--column", default="file_id")
    ap.add_argument("--group-column", default="patient_group")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="only for a quick trial run")
    ap.add_argument("--open-test", action="store_true", help="required when the CSV is the test split; run once")
    a = ap.parse_args()
    if "test" in a.csv.name.lower() and not a.open_test:
        sys.exit("This looks like the TEST split. Add --open-test only when the models are frozen and you accept a single run.")
    a.out.mkdir(parents=True, exist_ok=True)

    sp = pd.read_csv(a.csv)
    if a.limit:
        sp = sp.sample(a.limit, random_state=0).reset_index(drop=True)
    cfg = config.load_cfg()
    seg_p, cls_p = config.model_paths(cfg)
    pipe = Pipeline(cfg, seg_p, cls_p)
    rows, store = [], {}
    for i, r in sp.iterrows():
        f = a.mat_dir / (Path(str(r[a.column])).stem + ".mat")
        up = pp.read_upload(f.name, f.read_bytes(), cfg["mat_transpose"])
        o, res, tm = run_slice(pipe, up, cfg)
        o.update(file=f.name, group=str(r[a.group_column]), y=int(up.truth_label))
        rows.append(o); store[f.name] = (res["view01"], tm, res["mask"])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(sp)}")
    df = pd.DataFrame(rows)
    df["e2e_ok"] = df.pred == df.y
    df["oracle_ok"] = df.oracle == df.y
    df["area_err"] = (df.area_pred - df.area_true).abs() / df.area_true.clip(lower=1)
    df["area_ok"] = df.found & (df.area_err <= AREA_TOL)
    df["loc_ok"] = df.found & (df.loc_err_px <= LOC_TOL_PX)
    df.to_csv(a.out / "per_slice.csv", index=False)

    groups = np.array(sorted(df.group.unique()))
    rng = np.random.default_rng(2026)

    def M(d):
        e, o = class_metrics(d.y, d.pred), class_metrics(d.y, d.oracle)
        return dict(dice=d.dice.mean(), iou=d.iou.mean(), hd95=np.nanmean(d.hd95), found=d.found.mean(),
                    e2e_acc=e["acc"], e2e_macro_f1=e["macro_f1"], e2e_bal_acc=e["balanced_acc"],
                    oracle_acc=o["acc"], oracle_macro_f1=o["macro_f1"], oracle_bal_acc=o["balanced_acc"],
                    gap=(d.oracle_ok.astype(int) - d.e2e_ok.astype(int)).mean(),
                    downgrade=((d.oracle_ok) & ~(d.e2e_ok)).mean(), upgrade=(~(d.oracle_ok) & (d.e2e_ok)).mean(),
                    class_field_error=1 - d.e2e_ok.mean(), area_violation=1 - d.area_ok.mean(), loc_violation=1 - d.loc_ok.mean(),
                    schema_violation=1 - d.report_schema_ok.mean())

    point = M(df)
    ci = {k: boot(df, lambda d, k=k: M(d)[k], groups, a.reps, rng) for k in point}
    res = dict(split_csv=a.csv.name, split_sha256=sha256(a.csv), n_slices=len(df), n_groups=int(len(groups)),
               metrics={k: dict(value=float(v), ci95_group_bootstrap=ci[k]) for k, v in point.items()},
               per_class={}, confusion_e2e=conf_mat(df.y, df.pred).tolist(), confusion_oracle=conf_mat(df.y, df.oracle).tolist(),
               e2e=class_metrics(df.y, df.pred), oracle=class_metrics(df.y, df.oracle),
               propagation={}, equal_weight_group_summary={}, low_dice_slices={},
               software=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__),
               models=pipe.fingerprints, config={k: cfg[k] for k in ("seg_arch", "seg_threshold", "tta_flip", "crop_margin", "crop_min", "crop_out", "seg_norm", "cls_norm", "mat_transpose")},
               bootstrap=dict(reps=a.reps, seed=2026, unit="group"))
    for c, nm in enumerate(NAMES):
        d = df[df.y == c]
        res["per_class"][nm] = dict(n_slices=len(d), n_groups=int(d.group.nunique()), dice=float(d.dice.mean()), iou=float(d.iou.mean()),
                                    hd95=float(np.nanmean(d.hd95)), e2e_recall=float(d.e2e_ok.mean()), oracle_recall=float(d.oracle_ok.mean()),
                                    dice_ci95=boot(d, lambda x: x.dice.mean(), np.array(sorted(d.group.unique())), a.reps, rng))
    for t in (0.1, 0.3, 0.5, 0.7):
        poor = df.dice < t
        res["propagation"][str(t)] = dict(n_poor=int(poor.sum()), wrong_on_poor=float(1 - df[poor].e2e_ok.mean()) if poor.any() else None,
                                          wrong_on_other=float(1 - df[~poor].e2e_ok.mean()))
    gm = df.groupby("group").agg(dice=("dice", "mean"), acc=("e2e_ok", "mean"), oracle=("oracle_ok", "mean"))
    res["equal_weight_group_summary"] = gm.mean().to_dict()
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    # ---- figures
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for k, (cm, ttl) in enumerate([(res["confusion_e2e"], "Predicted ROI (end-to-end)"), (res["confusion_oracle"], "Oracle ROI")]):
        cm = np.array(cm); ax[k].imshow(cm, cmap="Blues")
        ax[k].set_xticks(range(4)); ax[k].set_xticklabels(["Men", "Gli", "Pit", "None"]); ax[k].set_yticks(range(3)); ax[k].set_yticklabels(["Men", "Gli", "Pit"])
        ax[k].set_title(ttl, fontsize=9); ax[k].set_xlabel("Predicted"); ax[k].set_ylabel("True")
        for i in range(3):
            for j in range(4):
                ax[k].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(a.out / "confusion_matrices.png", dpi=200); plt.close()

    fig, ax = plt.subplots(3, 4, figsize=(11, 8.4))
    for c, nm in enumerate(NAMES):
        d = df[df.y == c].sort_values("dice")
        if d.empty:
            continue
        pick = [d.iloc[len(d) // 2], d.iloc[0]]          # a typical slice and the worst slice
        for j, (r, tag) in enumerate(zip(pick, ["typical", "worst"])):
            img, tm, pm = store[r.file]
            rgb = np.stack([img] * 3, -1)
            ov = rgb.copy()
            ov[tm & pm] = [0.2, 0.9, 0.2]; ov[pm & ~tm] = [0.95, 0.2, 0.2]; ov[tm & ~pm] = [0.2, 0.4, 0.95]
            ax[c, 2 * j].imshow(img, cmap="gray"); ax[c, 2 * j].set_title(f"{nm}: {tag}\n{r.file}", fontsize=8)
            ax[c, 2 * j + 1].imshow(0.55 * rgb + 0.45 * ov); ax[c, 2 * j + 1].set_title(f"Dice {r.dice:.2f}  (green=TP, red=FP, blue=FN)", fontsize=7)
            ax[c, 2 * j].axis("off"); ax[c, 2 * j + 1].axis("off")
    plt.tight_layout(); plt.savefig(a.out / "qualitative.png", dpi=200); plt.close()

    m = res["metrics"]
    print(f"\n{a.csv.name}: {len(df)} slices, {len(groups)} groups")
    for k in ("dice", "iou", "hd95", "e2e_acc", "e2e_macro_f1", "e2e_bal_acc", "oracle_acc", "oracle_macro_f1", "gap", "downgrade", "upgrade", "area_violation", "schema_violation"):
        print(f"  {k:18s} {m[k]['value']:.4f}   95% CI {m[k]['ci95_group_bootstrap'][0]:.4f} .. {m[k]['ci95_group_bootstrap'][1]:.4f}")
    print(f"\nSaved results.json, per_slice.csv, confusion_matrices.png, qualitative.png in {a.out}")


if __name__ == "__main__":
    main()
