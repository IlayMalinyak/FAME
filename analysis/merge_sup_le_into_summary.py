#!/usr/bin/env python3
"""Inject the Design-B end-to-end supervised arm into a probe summary CSV.

`analysis/plot_lsmooth_probe_panels.py` draws one figure from ONE summary CSV
whose columns are the arms (`control`, `ablation`, `zi_pca`, `naive_vicreg`,
`sup_embed`, ...). This adds `sup_e2e` / `sup_e2e_sd` to that schema so the
supervised curves can go on the ladder figure beside the encoders, using the
same `--show-*` pattern as every other optional arm.

WHY THIS IS A SEPARATE STEP rather than something the plotter globs for: the
supervised results live one directory per (target, protocol), and the protocol
is in the path on purpose -- `activity_paired_step20000_e50_p60/` next to the
p40 and the epoch-patience pilot. Which protocol a figure was built from is a
fact about the figure and has to be chosen explicitly, once, here. A glob would
pick whichever rule sorted last.

🔑 sup_e2e IS VIEW-INDEPENDENT AND IS BROADCAST ACROSS VIEWS ON PURPOSE.
`supervised_le_raw.csv` has no `view` column: the supervised model ends in its
own regression head, so there is exactly one R2 per (target, n, rep). "Views"
(full_latent1536 / shared+resid256 / shared64) are slices of the FROZEN LATENT
that only the ridge readout has. The same supervised number is therefore
correct against every view -- but note the comparison it enters changes with
the view, and so does the crossover: measured on activity at p40 it moves
full_latent1536 ~12k, shared+resid256 ~3.5k, shared64 ~1.7k. Pick the view on
principle, never on which crossover reads best.

🚨 THE ERROR BARS ON THE TWO ARMS DO NOT MEAN THE SAME THING.
The encoder columns in a merged probe summary are pooled over
(probe_seed, rep) -- 3 seeds x 10 repeats = 30 draws spanning three different
TEST folds. This sweep pairs against probe SEED 0 ONLY, reps 0-2, and is scored
on seed 0's test fold. So `sup_e2e_sd` covers 3 draws within one test split
while `control_sd` covers 30 across three. Same STARS, different spread. The
caption has to say so; the script prints the counts it actually pooled.

Pooling is MEDIAN + 1.4826*MAD, matching analysis/merge_probe_shards.py -- see
its header for why the mean is actively wrong on these curves.

Usage
-----
    python analysis/merge_sup_le_into_summary.py \\
        --summary  <...>/probe_naive_vs_adopted/learning_curve_summary_merged.csv \\
        --proto    step20000_e50_p60 \\
        --out      <...>/probe_naive_vs_adopted/learning_curve_summary_with_sup.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / "multimodal_alignment" / "logs" / "supervised_label_efficiency"

# The six panels of the ladder figure. teff/logg/feh were drawn as one
# `catalog` stream but each gets its own supervised run dir, so this is a flat
# list of TARGETS, not of streams.
TARGETS = ["age", "activity", "vsini", "teff", "logg", "feh"]


def _robust_sd(x: pd.Series) -> float:
    x = x.dropna().to_numpy()
    if len(x) < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def pool(sweep: Path, proto: str, targets: list[str],
         drop_mods: str = "") -> pd.DataFrame:
    out, missing = [], []
    for t in targets:
        root = sweep / f"{t}_paired_{proto}{('_no' + drop_mods) if drop_mods else ''}"
        raw = root / "supervised_le_raw.csv"
        if not raw.exists():
            missing.append(f"{t}  ({raw})")
            continue
        d = pd.read_csv(raw)
        if "sup_e2e" not in d.columns:
            missing.append(f"{t}  (no sup_e2e column in {raw})")
            continue
        g = (d.groupby("n_train")["sup_e2e"]
               .agg(sup_e2e="median", sup_e2e_sd=_robust_sd, n_rep_sup="count")
               .reset_index())
        g["target"] = t
        out.append(g)
        print(f"[sup] {t:9s} {len(g):2d} n-values, "
              f"{int(g.n_rep_sup.min())}-{int(g.n_rep_sup.max())} reps each  <- {root.name}")
    if missing:
        print("[sup] ⚠️  no supervised results for:")
        for m in missing:
            print(f"[sup]      {m}")
    if not out:
        raise SystemExit("[fatal] no supervised runs found -- wrong --proto?")
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True,
                    help="probe summary to augment (normally the MERGED "
                         "probe_naive_vs_adopted csv -- the plain lsmooth_probe "
                         "one has no naive_vicreg column)")
    ap.add_argument("--sweep", default=str(SWEEP))
    ap.add_argument("--proto", default="step20000_e50_p60",
                    help="stopping protocol = the run-dir suffix. This CHOOSES "
                         "which rule the figure reports; it is not a detail.")
    ap.add_argument("--drop-mods", default="",
                    help="matches the _no<mods> run-dir suffix, e.g. lamost")
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    sup = pool(Path(args.sweep), args.proto, targets, args.drop_mods)

    d = pd.read_csv(args.summary)
    for c in ("sup_e2e", "sup_e2e_sd", "n_rep_sup"):
        if c in d.columns:
            d = d.drop(columns=[c])
    # Broadcast across views: `sup` has no view column, so this left-join hits
    # every view row of a (target, n_train) with the same supervised number.
    merged = d.merge(sup, on=["target", "n_train"], how="left")
    if len(merged) != len(d):
        raise SystemExit(f"[fatal] join changed row count {len(d)} -> "
                         f"{len(merged)}; duplicate (target, n_train) in the "
                         f"supervised frame")

    # A supervised point with no encoder row to sit beside is a hole in the
    # pairing, not something to quietly drop -- it usually means the figure's
    # n-grid and the sweep's disagree.
    have = merged.dropna(subset=["sup_e2e"])[["target", "n_train"]].drop_duplicates()
    for t in targets:
        want = set(sup[sup.target == t].n_train)
        got = set(have[have.target == t].n_train)
        if want - got:
            print(f"[sup] ⚠️  {t}: supervised has n={sorted(want - got)} with no "
                  f"matching row in the probe summary -- those points will not "
                  f"be drawn")

    out = Path(args.out) if args.out else Path(args.summary).with_name(
        Path(args.summary).stem + "_with_sup.csv")
    merged.to_csv(out, index=False)
    n_pts = int(merged.sup_e2e.notna().sum())
    print(f"[sup] wrote {out}  ({n_pts} rows carry sup_e2e)")
    print("[sup] 🚨 caption: sup_e2e is 3 draws on probe seed 0's test fold; "
          "the encoder bars pool 30 draws over 3 seeds/3 folds.")


if __name__ == "__main__":
    main()
