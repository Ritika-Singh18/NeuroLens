"""Build an auditable dataset manifest and the evidence for the 'C' identifier pairs.

  python tools/make_manifest.py --mat-dir "C:\\...\\brain_tumor_data" --out manifest_audit

Writes: manifest.csv (one row per .mat file with SHA-256, label, PID, group), id_pairs.csv (the reconciled pairs and
their evidence), near_duplicates.csv (slice pairs from DIFFERENT groups whose 64x64 images correlate above 0.98).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def read(p: Path):
    with h5py.File(p, "r") as f:
        g = f["cjdata"]
        img = np.array(g["image"], dtype=np.float32)
        lab = int(np.array(g["label"]).squeeze())
        pid = "".join(chr(int(c)) for c in np.array(g["PID"]).squeeze())
        mask = np.array(g["tumorMask"]) > 0
    return img, lab, pid, mask


def small(img):
    t = torch.from_numpy(img)[None, None]
    s = F.interpolate(t, size=(64, 64), mode="area")[0, 0].numpy().ravel()
    s = s - s.mean()
    return s / (np.linalg.norm(s) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dup-threshold", type=float, default=0.98)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.mat_dir.glob("*.mat"), key=lambda p: (0, int(p.stem), "") if p.stem.isdigit() else (1, 0, p.stem))
    rows, vecs = [], []
    skipped = []
    for p in files:
        try:
            img, lab, pid, mask = read(p)
        except Exception as e:  # a .mat that is not a dataset slice (no 'cjdata' record)
            skipped.append((p.name, repr(e)[:80]))
            continue
        rows.append(dict(file=p.name, file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), label=lab, pid=pid, shape=f"{img.shape[0]}x{img.shape[1]}",
                         mask_px=int(mask.sum()), img_mean=float(img.mean()), img_std=float(img.std())))
        vecs.append(small(img))
    if skipped:
        print(f"WARNING: skipped {len(skipped)} file(s) without a readable 'cjdata' record:")
        for n, e in skipped[:15]:
            print("   ", n, e)
        pd.DataFrame(skipped, columns=["file", "error"]).to_csv(a.out / "skipped_files.csv", index=False)
    df = pd.DataFrame(rows)
    pids = set(df.pid)
    df["group"] = [p[:-1] if p.endswith("C") and p[:-1] in pids else p for p in df.pid]
    df.to_csv(a.out / "manifest.csv", index=False)
    print(f"{len(df)} slices, {df.pid.nunique()} patient identifiers, {df.group.nunique()} groups")

    V = np.stack(vecs)
    pair_rows = []
    for p in sorted(x for x in pids if x.endswith("C") and x[:-1] in pids):
        b = p[:-1]
        ia, ib = np.where(df.pid == p)[0], np.where(df.pid == b)[0]
        cross = V[ia] @ V[ib].T
        other = np.where(~df.pid.isin([p, b]))[0]
        base = (V[ia] @ V[other].T).max(1)
        pair_rows.append(dict(base_id=b, c_id=p, base_slices=len(ib), c_slices=len(ia), base_labels=sorted(set(df.label[ib])), c_labels=sorted(set(df.label[ia])),
                              same_label=set(df.label[ib]) == set(df.label[ia]), max_corr_between_pair=float(cross.max()),
                              median_best_corr_to_other_patients=float(np.median(base)),
                              mean_img_std_base=float(df.img_std[ib].mean()), mean_img_std_c=float(df.img_std[ia].mean())))
    pd.DataFrame(pair_rows).to_csv(a.out / "id_pairs.csv", index=False)
    print(pd.DataFrame(pair_rows).to_string(index=False))

    G = V @ V.T
    np.fill_diagonal(G, 0)
    ii, jj = np.where(np.triu(G) > a.dup_threshold)
    dup = [dict(file_a=df.file[i], group_a=df.group[i], file_b=df.file[j], group_b=df.group[j], corr=float(G[i, j])) for i, j in zip(ii, jj) if df.group[i] != df.group[j]]
    pd.DataFrame(dup, columns=["file_a", "group_a", "file_b", "group_b", "corr"]).to_csv(a.out / "near_duplicates.csv", index=False)
    print(f"near-duplicate slice pairs in different groups (corr > {a.dup_threshold}): {len(dup)}")


if __name__ == "__main__":
    main()
