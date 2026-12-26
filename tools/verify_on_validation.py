"""Check that the app reproduces your notebook's numbers on real validation slices, and pick the right input scaling.

Run on the laptop that has the dataset and your two FINAL checkpoints in models/:

  python tools/verify_on_validation.py --mat-dir "C:\\path\\to\\dataset\\folder_with_mat_files" --csv splits/val.csv

The CSV must have a column naming each slice's .mat file (use --column if it is not called "file").
It tries each input-scaling option, prints Dice / accuracy for each and writes the best one to models/config.json.
Expected on the full validation set (417 slices): Dice about 0.765, end-to-end accuracy about 0.914.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app import preprocess as pp  # noqa: E402
from app.inference import Pipeline  # noqa: E402


def evaluate(pipe: Pipeline, files: list[Path], cfg: dict):
    dices, correct, n_found = [], 0, 0
    for f in files:
        up = pp.read_upload(f.name, f.read_bytes(), cfg["mat_transpose"])
        res = pipe.run(up)
        dices.append(res["truth"]["dice"])
        n_found += res["found"]
        correct += int(res["found"] and res["type_idx"] == up.truth_label)
    return float(np.mean(dices)), correct / len(files), n_found / len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat-dir", required=True, type=Path)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--column", default="file")
    ap.add_argument("--limit", type=int, default=80, help="slices used for the option sweep (0 = all)")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--expect-dice", type=float, default=0.765, help="notebook value to compare with (v2: see results_v2_validation.json)")
    ap.add_argument("--expect-acc", type=float, default=0.914)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if a.column not in df.columns:
        sys.exit(f"Column '{a.column}' not found. Columns in {a.csv.name}: {list(df.columns)}. Re-run with --column NAME.")
    names = [Path(str(v)).stem + ".mat" for v in df[a.column]]
    files = [a.mat_dir / n for n in names]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} files not found in {a.mat_dir}, e.g. {missing[:3]}")
    rng = np.random.default_rng(0)
    sub = files if not a.limit or a.limit >= len(files) else [files[i] for i in rng.choice(len(files), a.limit, replace=False)]

    cfg = config.load_cfg()
    pipe = Pipeline(cfg, *config.model_paths(cfg))
    print(f"Checkpoints loaded: segmenter {pipe.seg_match}, classifier {pipe.cls_match}")

    print(f"\n1) Segmenter input scaling ({len(sub)} slices)")
    best = None
    for tr, sn in itertools.product([False, True], ["minmax01", "max01", "pm1"]):
        c = {**cfg, "mat_transpose": tr, "seg_norm": sn}
        pipe.cfg = c
        d, acc, found = evaluate(pipe, sub, c)
        print(f"   mat_transpose={tr!s:5}  seg_norm={sn:9}  Dice={d:.3f}  tumor found on {found:.0%}")
        if best is None or d > best[0]:
            best = (d, tr, sn)
    cfg.update(mat_transpose=best[1], seg_norm=best[2])

    print(f"\n2) Classifier input scaling (using mat_transpose={best[1]}, seg_norm={best[2]})")
    best_c = None
    for cn in ["imagenet", "01", "pm1"]:
        c = {**cfg, "cls_norm": cn}
        pipe.cfg = c
        d, acc, found = evaluate(pipe, sub, c)
        print(f"   cls_norm={cn:9}  end-to-end accuracy={acc:.3f}")
        if best_c is None or acc > best_c[0]:
            best_c = (acc, cn)
    cfg["cls_norm"] = best_c[1]

    pipe.cfg = cfg
    print(f"\n3) Final check with the chosen options on {len(files)} slices")
    d, acc, found = evaluate(pipe, files, cfg)
    print(f"   Dice={d:.3f} (notebook: {a.expect_dice})   end-to-end accuracy={acc:.3f} (notebook: {a.expect_acc})   tumor found on {found:.1%}")
    ok = abs(d - a.expect_dice) < 0.02 and abs(acc - a.expect_acc) < 0.02 if len(files) == 417 else None
    print("   MATCHES the notebook." if ok else ("   Does NOT match: send this output to your helper." if ok is False else "   (Not the full validation set, so only roughly comparable.)"))
    if not a.no_write:
        out = config.MODEL_DIR / "config.json"
        keep = json.loads(out.read_text()) if out.exists() else {}
        keep.update(mat_transpose=cfg["mat_transpose"], seg_norm=cfg["seg_norm"], cls_norm=cfg["cls_norm"])
        out.write_text(json.dumps(keep, indent=1))
        print(f"   Wrote {out}")


if __name__ == "__main__":
    main()
