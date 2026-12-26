#!/usr/bin/env python3
"""Build a training master for ONE (target, n_train, rep) point of the paired
supervised label-efficiency sweep -- "Design B".

WHAT PROBLEM THIS SOLVES. The original supervised baseline trained ONE model on
the full ~100k-star train fold, froze it, and let the probe vary only the ridge
readout. Plotted against the encoders it shares an x-axis it does not obey: at
n=500 the encoder curve has consumed 500 labels and the supervised curve has
consumed 100,000. That makes the panel's label-efficiency reading false rather
than merely incomplete.

Here the supervised model is RETRAINED at every n, on EXACTLY the stars the probe
fits its ridge on at that (n_train, rep) -- read from
`probe_lsmooth_learning_curve.py --dump-subsamples`. Total label consumption is
then exactly n_train, so the two arms are on the same axis and, because the star
draw is shared, the comparison is PAIRED: the per-rep difference is a matched
difference, not two independent curves.

WHAT IT ALSO DELETES. The old protocol needed `--dump-test-ids` ->
`--exclude-star-ids` -> a checkpoint that refuses to be extracted without a
recorded exclusion, because the supervised model was trained on a star universe
that overlapped the probe's. Here train and test come from disjoint halves of the
probe's own split by construction, so the leakage machinery has nothing left to
do. The `--assert-disjoint` check below is the whole of it.

LABEL PROVENANCE. The y values are taken from the dump, NOT re-loaded from the
catalogue. The probe resolves labels through `datasets.py` loaders whose sources
have been revised more than once; re-deriving them here would let the supervised
arm train against a different label revision than the probe scored, which is
exactly the kind of silent asymmetry this comparison exists to avoid.

THE LABEL BUDGET IS SPENT INSIDE n. `--cal-frac` carves the conformal fold out of
the n_train stars, and `train_supervised.py` then carves its early-stopping val
fold out of what remains. Nothing outside the n stars is ever seen. This is a
real handicap against the ridge -- `ridge_loocv` selects its alpha by
leave-one-out INSIDE the same n and so fits on all n rows, while the supervised
arm spends ~25% of its budget on model selection -- and it is an honest one: a
deep model has to pay for early stopping and a ridge does not. Say so in the
caption; do not "fix" it by handing the supervised arm an outside val fold, which
would put its true consumption back above n.

    python -m multimodal_alignment.baselines.build_probe_fold_master \\
        --subsamples <...>/probe_subsamples.npz \\
        --target activity --n-train 500 --rep 0 \\
        --probeset-master <...>/activity/probeset_master.parquet \\
        --label-col logRpHKcl --out <...>/n00500_rep0/master.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_alignment.baselines.raw_multimodal_dataset import SUPPORTED

FOLD_COL = "fold_le"


def load_subsample(npz_path: str | Path, target: str, n_train: int, rep: int):
    """-> (train_ids, train_y, test_ids, test_y, meta). Raises on any absence."""
    z = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}

    key = f"{target}__n{n_train}__rep{rep}"
    missing = [k for k in (f"{key}__ids", f"{key}__y",
                           f"{target}__test__ids", f"{target}__test__y")
               if k not in z.files]
    if missing:
        have_n = sorted({int(k.split("__n")[1].split("__")[0])
                         for k in z.files
                         if k.startswith(f"{target}__n") and k.endswith("__ids")})
        have_t = sorted({k.split("__")[0] for k in z.files})
        raise SystemExit(
            f"[fatal] {npz_path} has no {missing}.\n"
            f"        targets present: {have_t}\n"
            f"        n_train present for {target!r}: {have_n}\n"
            f"        (n_grid in the dump: {meta.get('n_grid')}, "
            f"repeats: {meta.get('repeats')})")

    return (z[f"{key}__ids"], z[f"{key}__y"],
            z[f"{target}__test__ids"], z[f"{target}__test__y"], meta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsamples", required=True,
                    help=".npz from probe_lsmooth_learning_curve.py "
                         "--dump-subsamples")
    ap.add_argument("--target", required=True,
                    help="probe target name, e.g. activity / age / vsini")
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--probeset-master", required=True,
                    help="the label-INDEPENDENT probeset master: the probe's own "
                         "star set with has_* availability flags and the raw "
                         "path/id columns. Its own label column is a dummy and "
                         "is overwritten here.")
    ap.add_argument("--label-col", required=True,
                    help="column name to write the dumped y into (the trainer "
                         "reads this). Created if absent.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal-frac", type=float, default=0.15,
                    help="fraction of the n_train stars held out as the CQR "
                         "calibration fold. Carved from INSIDE n_train so total "
                         "label consumption stays exactly n_train.")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="seed for the train/cal carve. Combined with rep so "
                         "each rep gets its own carve.")
    ap.add_argument("--min-coverage", type=float, default=1.0,
                    help="fail if fewer than this fraction of the dumped train "
                         "stars are present in the probeset master. Anything "
                         "below 1.0 means the supervised arm silently trains on "
                         "fewer than n_train labels and the x-axis is wrong "
                         "again -- the exact defect this script exists to fix.")
    args = ap.parse_args()

    tr_ids, tr_y, te_ids, te_y, meta = load_subsample(
        args.subsamples, args.target, args.n_train, args.rep)
    print(f"[dump] {args.target} n_train={args.n_train} rep={args.rep}: "
          f"{len(tr_ids):,} train / {len(te_ids):,} test stars")
    if meta:
        print(f"[dump] meta: seed={meta.get('seed')} repeats={meta.get('repeats')} "
              f"test_frac={meta.get('test_frac')} "
              f"targets_arg={meta.get('targets_arg')!r} "
              f"catalog_targets={meta.get('catalog_targets')!r}")
        print("[dump] ^ a scoring run of probe_lsmooth_learning_curve.py must "
              "use these SAME flags or its draws differ from these.")

    if len(tr_ids) != args.n_train:
        raise SystemExit(f"[fatal] dump holds {len(tr_ids)} train stars for "
                         f"n_train={args.n_train} -- file is inconsistent")
    overlap = np.intersect1d(tr_ids, te_ids)
    if len(overlap):
        raise SystemExit(f"[fatal] {len(overlap)} stars are in BOTH the train "
                         f"subsample and the test fold. The probe draws from "
                         f"`pool` = everything outside `te`, so this cannot "
                         f"happen with a valid dump.")
    if not np.isfinite(tr_y).all() or not np.isfinite(te_y).all():
        raise SystemExit("[fatal] dumped labels contain non-finite values; the "
                         "probe only ever draws from finite-label rows")
    if float(np.std(tr_y)) < 1e-12:
        raise SystemExit(f"[fatal] dumped train labels are constant "
                         f"(std={float(np.std(tr_y)):.3e}) -- refusing to build "
                         f"a master that would train against a null target")

    # ---- join onto the probeset master (paths + availability flags) --------
    df = pd.read_parquet(args.probeset_master)
    if "gaia_source_id" not in df.columns:
        raise SystemExit("[fatal] probeset master has no gaia_source_id column")
    have = [m for m in SUPPORTED if f"has_{m}" in df.columns]
    if not have:
        raise SystemExit(
            "[fatal] probeset master carries no has_* availability columns. "
            "The dataset would mark every modality of every star absent and "
            "train on all-zero inputs. Rebuild it with "
            "build_training_master.py.")

    pos = pd.Series(np.arange(len(df)), index=df["gaia_source_id"].to_numpy())
    pos = pos[~pos.index.duplicated(keep="first")]

    def _rows(ids, y, fold):
        r = pd.Series(ids).map(pos)
        found = r.notna().to_numpy()
        sub = df.iloc[r[found].to_numpy().astype(int)].copy()
        sub[args.label_col] = np.asarray(y, dtype=np.float64)[found]
        sub[FOLD_COL] = fold
        return sub, float(found.mean())

    tr_df, cov_tr = _rows(tr_ids, tr_y, "train")
    te_df, cov_te = _rows(te_ids, te_y, "test")
    print(f"[join] coverage in probeset master: train {cov_tr:.4f} "
          f"({len(tr_df):,}/{len(tr_ids):,}) | test {cov_te:.4f} "
          f"({len(te_df):,}/{len(te_ids):,})")
    if cov_tr < args.min_coverage:
        raise SystemExit(
            f"[fatal] only {cov_tr:.4f} of the dumped train stars are in the "
            f"probeset master (need >= {args.min_coverage}). Training would "
            f"consume fewer than n_train={args.n_train} labels while the figure "
            f"still plots it at n_train, which is the defect this sweep exists "
            f"to remove. Rebuild the probeset master over the probe's full star "
            f"set, or lower --min-coverage deliberately and record the real n.")

    # ---- carve the conformal fold from INSIDE n_train ----------------------
    n_cal = int(round(args.cal_frac * len(tr_df)))
    if n_cal:
        perm = np.random.RandomState(args.split_seed * 1000 + args.rep).permutation(
            len(tr_df))
        cal_pos = perm[:n_cal]
        fold = np.array(["train"] * len(tr_df), dtype=object)
        fold[cal_pos] = "cal"
        tr_df[FOLD_COL] = fold
    out_df = pd.concat([tr_df, te_df], ignore_index=True)

    counts = out_df[FOLD_COL].value_counts().to_dict()
    n_fit_pool = counts.get("train", 0)
    print(f"[fold] {counts}  (train+cal = {n_fit_pool + counts.get('cal', 0):,} "
          f"= n_train, so consumption is exactly the x-axis)")
    if n_fit_pool < 8:
        raise SystemExit(f"[fatal] only {n_fit_pool} fit-pool stars left after "
                         f"the cal carve; lower --cal-frac for this n")

    n_mod = out_df[[f"has_{m}" for m in have]].sum(axis=1)
    tr_mask = out_df[FOLD_COL] != "test"
    print(f"[report] modalities/star: train+cal {n_mod[tr_mask].mean():.2f} | "
          f"test {n_mod[~tr_mask].mean():.2f}")
    for m in sorted(have, key=lambda m: -float(out_df[f"has_{m}"].mean())):
        print(f"    {m:8s} {100 * float(out_df.loc[tr_mask, f'has_{m}'].mean()):6.2f}% "
              f"train  {100 * float(out_df.loc[~tr_mask, f'has_{m}'].mean()):6.2f}% test")
    n_empty = int((n_mod[tr_mask] == 0).sum())
    if n_empty:
        print(f"[report] {n_empty:,} train stars have ZERO modalities")
    if int(n_mod.max()) == 0:
        raise SystemExit("[fatal] no star has any available modality -- refusing "
                         "to write a master that would train on all-zero inputs")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out, index=False)
    print(f"[report] wrote {out}  ({len(out_df):,} rows, fold col {FOLD_COL!r})")

    side = out.with_suffix(".provenance.json")
    side.write_text(json.dumps(
        dict(target=args.target, n_train=args.n_train, rep=args.rep,
             label_col=args.label_col, fold_col=FOLD_COL,
             cal_frac=args.cal_frac, split_seed=args.split_seed,
             n_train_rows=int(counts.get("train", 0)),
             n_cal_rows=int(counts.get("cal", 0)),
             n_test_rows=int(counts.get("test", 0)),
             coverage_train=cov_tr, coverage_test=cov_te,
             subsamples=str(args.subsamples), probe_meta=meta), indent=1))
    print(f"[report] wrote {side}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
