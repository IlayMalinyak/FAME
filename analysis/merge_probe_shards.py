#!/usr/bin/env python3
"""Merge the per-target / per-probe-seed shards of probe_naive_vs_adopted.

`cluster/probe_naive_vs_adopted.sbatch` splits the grid two ways: one array task
per target group (so a spot preemption redoes ~20 min, not ~5 h) and one whole
submission per PROBE seed (the readout seed -- it draws the held-out test fold
and the training subsamples). That leaves ~18 shard dirs named
`<tag>_seed<N>/`, each with its own `learning_curve_{raw,summary}.csv`.

This collapses them into ONE summary in the schema
`analysis/plot_lsmooth_probe_panels.py` consumes.

🚨 POOL WITH THE MEDIAN, NOT THE MEAN (`--stat`, default `median`)
------------------------------------------------------------------
`ridge_loocv` occasionally returns a catastrophic R2 on an ill-conditioned
subsample -- the zi_pca reference hits -438 on [Fe/H] at n=500 and -300 on
log g at n=500, and the no-smooth arm throws -1.2 excursions on activity out
to n=5000. Those are single draws, not the typical behaviour.

Averaging 30 draws therefore does NOT make the curve more reliable, it makes
it WORSE: one blow-up in 30 dragged pooled zi_pca on T_eff at n=1000 to -3.18
when 29 of the 30 draws sit at ~0.89. Every per-seed shard that "looks fine"
is fine by luck of which seed drew the bad subsample. So the pooled statistic
is the MEDIAN over draws and the error bar is 1.4826*MAD (a robust sigma, so
it still reads as +-1 sigma on a figure). `--stat mean` reproduces the naive
pooling if a like-for-like comparison against a single-seed shard is needed.

🔑 WHAT THE ERROR BAR MEANS HERE
--------------------------------
The per-shard `*_sd` columns are the spread over `--repeats` training
subsamples WITHIN one fixed test split, so a single shard reports no
test-split variance at all -- which is exactly the gap the plotter's own
docstring complains about. This script pools every (probe_seed, rep) draw
and takes the SD over all of them, so the bar covers subsample noise AND
test-split noise. It still does NOT cover encoder-initialisation noise; the
`seedtwin` column is the only handle on that.

⚠️ Shards are pooled by simple mean, so a target whose seeds did not all
finish is averaged over fewer draws. `n_seed` records how many, and any
target with fewer than the max is printed as a warning. As of 2026-08-04 the
five `bin_phys_*` channels are 2-seed (the seed-2 binarity task died with
`LinAlgError: SVD did not converge`) while everything else is 3-seed.

Only `*_seed<N>/` dirs are read. An un-suffixed `<tag>/` dir from an earlier
seedless submission is a bit-identical duplicate of seed 0 and would silently
double-weight that seed.

Usage
-----
    python analysis/merge_probe_shards.py <OUT_ROOT>
    # -> <OUT_ROOT>/learning_curve_summary_merged.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ENCODERS = ["control", "ablation", "seedtwin", "naive_vicreg", "naive_jepa"]
REFS = ["zi_pca", "catalog6", "sup_embed"]
KEY = ["target", "kind", "view", "dim", "n_train"]


def load_shards(root: str) -> pd.DataFrame:
    frames = []
    for d in sorted(glob.glob(os.path.join(root, "*_seed*"))):
        if not os.path.isdir(d):   # e.g. a stray *_seed*.csv sitting in OUT_ROOT
            continue
        f = os.path.join(d, "learning_curve_raw.csv")
        if not os.path.exists(f):
            print(f"[skip] no raw csv: {os.path.basename(d)}", file=sys.stderr)
            continue
        df = pd.read_csv(f)
        df["probe_seed"] = int(os.path.basename(d).rsplit("seed", 1)[1])
        frames.append(df)
    if not frames:
        raise SystemExit(f"no *_seed*/learning_curve_raw.csv under {root}")
    return pd.concat(frames, ignore_index=True)


def _robust_sd(x: pd.Series) -> float:
    """1.4826 * MAD -- the sigma a Gaussian with this MAD would have."""
    v = x.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def merge(raw: pd.DataFrame, stat: str = "median") -> pd.DataFrame:
    cols = [c for c in ENCODERS + REFS if c in raw.columns]

    # Paired deltas: the encoders share a test split AND the same subsamples,
    # so differencing per draw cancels most of the split noise. Differencing
    # the pooled statistics instead throws that pairing away.
    for c in cols:
        if c != "control":
            raw[f"delta_{c}"] = raw["control"] - raw[c]
    dcols = [f"delta_{c}" for c in cols if c != "control"]
    allc = cols + dcols

    ctr = "median" if stat == "median" else "mean"
    spread = _robust_sd if stat == "median" else "std"

    g = raw.groupby(KEY, dropna=False)
    out = g.agg(
        n_labelled=("n_labelled", "first"),
        n_test=("n_test", "mean"),
        n_draw=("control", "size"),
        n_seed=("probe_seed", "nunique"),
        **{c: (c, ctr) for c in allc},
        **{f"{c}_sd": (c, spread) for c in allc},
    ).reset_index()

    # How often the ridge blew up, so the caption can say it out loud rather
    # than letting the median quietly hide it.
    bad = (raw[cols] < -1.0).to_numpy().sum()
    tot = raw[cols].size
    print(f"[merge] pooled by {ctr}; {bad}/{tot} draws ({100*bad/tot:.2f}%) "
          f"returned R2 < -1 and are suppressed by the median",
          file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="OUT_ROOT holding the <tag>_seed<N>/ shards")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stat", choices=["median", "mean"], default="median",
                    help="pooling statistic over (probe_seed, rep) draws. "
                         "median (default) + 1.4826*MAD; see the module "
                         "docstring for why the mean is the wrong choice here.")
    args = ap.parse_args()

    raw = load_shards(args.root)
    out = merge(raw, stat=args.stat)

    nmax = out.n_seed.max()
    short = out[out.n_seed < nmax].target.unique()
    if len(short):
        print(f"[WARN] fewer than {nmax} probe seeds for: {', '.join(sorted(short))}",
              file=sys.stderr)
    print(f"[merge] {raw.probe_seed.nunique()} probe seeds, "
          f"{out.target.nunique()} targets, {len(out)} rows")

    dest = args.out or os.path.join(args.root, "learning_curve_summary_merged.csv")
    out.to_csv(dest, index=False)
    print(f"[wrote] {dest}")


if __name__ == "__main__":
    main()
