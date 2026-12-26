#!/usr/bin/env python3
"""Join the frozen split onto the raw multimodal master -> training-ready parquet.

THE MISSING PIPELINE STEP. `build_master()` has lived in raw_multimodal_dataset.py
since the baseline was written but NOTHING EVER CALLED IT, so the obvious thing --
passing `activity_supervised_split.parquet` straight to `train_supervised.py
--master` -- looked like it worked and silently trained on nothing:

  * the frozen split carries `kepler`/`tess`/`lamost`/`apogee`/`galah` flags, but
    the dataset reads `has_kepler`/`has_tess`/... via `df.get(col, False)`;
  * the missing columns therefore defaulted to all-False, so every modality of
    every star was marked absent;
  * the split also lacks the path/id columns (`lamost_obsid`, `apogee_path`,
    `ra`/`dec`, `KID`, `galah_sobject_id`) needed to reach a file at all;
  * training ran 14 epochs on all-zero inputs, early-stopped, exited 0
    (171,421/171,421 stars with zero loadable modalities).

This script is that step, plus the availability report the run should have printed
the first time. The dataset now raises instead of defaulting when the has_*
columns are absent, so the silent path is closed.

Usage
-----
    python -m multimodal_alignment.baselines.build_training_master \\
        --split  .../activity_supervised_split.parquet \\
        --out    .../activity_training_master.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from multimodal_alignment.baselines.raw_multimodal_dataset import (
    SUPPORTED, build_master)
from util.paths import FAME_DATA

MASTER_RAW = f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="the frozen split parquet")
    ap.add_argument("--master-raw", default=MASTER_RAW)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold-col", default="fold_full")
    ap.add_argument("--min-modalities", type=int, default=1,
                    help="drop stars with fewer than this many available "
                         "modalities. 1 matches the alignment encoder's own "
                         "min1 requirement; 0 keeps everything.")
    args = ap.parse_args()

    for p in (args.split, args.master_raw):
        if not Path(p).exists():
            raise SystemExit(f"[fatal] missing input: {p}")

    out = build_master(args.split, args.master_raw, args.out,
                       fold_col=args.fold_col)

    df = pd.read_parquet(out)
    have = [m for m in SUPPORTED if f"has_{m}" in df.columns]
    cov = {m: float(df[f"has_{m}"].mean()) for m in have}
    n_mod = df[[f"has_{m}" for m in have]].sum(axis=1)

    print("\n[report] availability per modality:")
    for m, c in sorted(cov.items(), key=lambda kv: -kv[1]):
        print(f"    {m:8s} {c*100:6.2f}%   ({int(df['has_' + m].sum()):,} stars)")
    print(f"\n[report] modalities per star: mean={n_mod.mean():.2f}")
    print(df.assign(n=n_mod).groupby("n").size().to_string())

    n_empty = int((n_mod == 0).sum())
    if n_empty:
        print(f"\n[report] {n_empty:,}/{len(df):,} stars have ZERO modalities")
    if args.min_modalities > 0:
        keep = n_mod >= args.min_modalities
        if (~keep).any():
            df = df[keep].reset_index(drop=True)
            df.to_parquet(out, index=False)
            print(f"[report] dropped {int((~keep).sum()):,} stars with "
                  f"<{args.min_modalities} modalities -> {len(df):,} remain")

    if args.fold_col in df.columns:
        print(f"\n[report] {args.fold_col}:")
        print(df[args.fold_col].value_counts().to_string())

    # The whole point of this script is that an empty master must never again
    # reach a trainer and look like a successful run.
    if len(df) == 0 or n_mod.max() == 0:
        raise SystemExit("[fatal] no star has any available modality -- refusing "
                         "to write a master that would train on all-zero inputs")
    print(f"\n[report] wrote {out}")


if __name__ == "__main__":
    main()
