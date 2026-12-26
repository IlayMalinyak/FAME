#!/usr/bin/env python3
"""Build a supervised-baseline split for ANY label, disjoint from the probe set.

WHY NOT freeze_activity_split.py. That script reproduces the EXACT folds the
activity fine-tune arms used and verifies them star-for-star against
`predictions__{split}__xgb_noew.csv`. That is the right thing when the supervised
model must be comparable to those arms, and it does not generalise (it reads
`activity_raw_tokens.npz` for star order and calls `load_activity` directly).
For the frozen-probe comparison none of that is needed -- what matters is the
train/test separation below.

🔑 THE PROBE SET IS EXCLUDED ENTIRELY, not just its test fold. The alignment
encoders were trained on the alignment train/val split and the probe scores on
the alignment TEST split, so they have never seen ANY of the 144,974 probe
stars. A supervised model that trained on the probe's training POOL would carry
an advantage the encoders do not have -- the comparison would be asymmetric even
though no test label leaked. So every probe star is removed here, and what is
left is sampled for training.

⚠️ Label budgets are still NOT matched, and cannot be: the encoders are SSL over
~1.15M stars while this trains on labelled data only. State that; do not pretend
the two curves share an x-axis.

Usage
-----
    python -m multimodal_alignment.baselines.build_supervised_split \\
        --label age --exclude-features <run>/features/features_test.npz \\
        --out <dir>/age_supervised_split.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from util.paths import FAME_DATA

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "multimodal_alignment" / "evaluation" / "fine_tune"))

MASTER_RAW = f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"

# label -> (loader name in datasets.py, column name written to the parquet)
LABELS = {
    "age": ("load_age", "log_age_Gyr"),
    "activity": ("load_activity", "logRpHKcl"),
    "vsini": ("load_vsini", "log_vsini"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=sorted(LABELS))
    ap.add_argument("--master-raw", default=MASTER_RAW)
    ap.add_argument("--test-ids-csv", default="",
                    help="sky split only: keep as test only the gaia_source_id of this CSV (the FAME arm's "
                         "predictions), so both are scored on the same stars")
    ap.add_argument("--exclude-features", default="",
                    help="features_test.npz whose star_ids are the PROBE set; "
                         "every one of them is removed from every fold")
    ap.add_argument("--match-tokens", default="",
                    help="<run>/<label>_raw_tokens.npz of the FAME withheld arms: write their exact train/cal/test "
                         "folds (runner._split_clean_with_cal, cal 0.15, seed 42) instead of drawing --n-train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--cal-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15,
                    help="the model's OWN held-out fold, for its own metrics; "
                         "the probe never uses it")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import datasets as D

    loader_name, col = LABELS[args.label]
    loader = getattr(D, loader_name)

    if args.match_tokens:
        import runner as R
        ids = np.load(args.match_tokens, allow_pickle=True)["star_ids"].astype(np.int64)
        y = np.asarray(loader(ids)["y"], dtype=float)
        tr, cal, te = R._split_clean_with_cal(np.flatnonzero(np.isfinite(y)), ids, set(), 0.15, 42)
        fold = np.full(len(ids), "", dtype=object)
        fold[tr], fold[cal], fold[te] = "train", "cal", "test"
        sel = fold != ""
        df = pd.DataFrame({"gaia_source_id": ids[sel], col: y[sel].astype(np.float32), "fold_full": fold[sel]})
        if args.test_ids_csv:   # the stars the FAME arms were scored on must be this test fold, star for star
            assert set(pd.read_csv(args.test_ids_csv, usecols=["gaia_source_id"]).gaia_source_id) == set(df.gaia_source_id[df.fold_full == "test"])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.out, index=False)
        print(f"[match] FAME folds from {args.match_tokens}\n{df.fold_full.value_counts().to_string()}\nwrote {args.out}")
        return

    mm = pd.read_parquet(args.master_raw, columns=["gaia_source_id"])
    ids = np.unique(mm["gaia_source_id"].to_numpy().astype(np.int64))
    print(f"[1/4] master unique stars: {len(ids):,}")

    y = np.asarray(loader(ids)["y"], dtype=float)
    ok = np.isfinite(y)
    print(f"[2/4] {args.label} labelled ∩ master: {int(ok.sum()):,}")
    ids, y = ids[ok], y[ok]

    sys.path.insert(0, str(REPO))
    from util import sky_split
    side = sky_split.table_sides(ids, "align")
    if side is not None:   # $FAME_SKY_SPLIT: train + cal from sky train/val, test = every labelled sky-test star
        te_ok = side == "test"
        if args.test_ids_csv:
            te_ok &= np.isin(ids, pd.read_csv(args.test_ids_csv, usecols=["gaia_source_id"]).gaia_source_id.to_numpy())
        pool = np.flatnonzero(np.isin(side, ["train", "val"]))
        n_cal = int(args.cal_frac * args.n_train)
        if len(pool) < args.n_train + n_cal:
            raise SystemExit(f"[fatal] only {len(pool):,} labelled sky train/val stars, need {args.n_train + n_cal:,}")
        pool = pool[np.random.RandomState(args.seed).permutation(len(pool))]
        fold = np.full(len(ids), "", dtype=object)
        fold[pool[:args.n_train]], fold[pool[args.n_train:args.n_train + n_cal]], fold[te_ok] = "train", "cal", "test"
        sel = fold != ""
        assert set(side[fold == "test"]) <= {"test"} and set(side[np.isin(fold, ["train", "cal"])]) <= {"train", "val"}
        df = pd.DataFrame({"gaia_source_id": ids[sel], col: y[sel].astype(np.float32), "fold_full": fold[sel]})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.out, index=False)
        print(f"[3/4] sky split: pool {len(pool):,} labelled train/val stars, {int(te_ok.sum()):,} test")
        print(f"[4/4] wrote {args.out}\n{df.fold_full.value_counts().to_string()}")
        return
    if not args.exclude_features:
        raise SystemExit("[fatal] --exclude-features is required without $FAME_SKY_SPLIT")
    probe = np.load(args.exclude_features, allow_pickle=True)["star_ids"]
    probe = set(np.asarray(probe, dtype=np.int64).tolist())
    keep = np.array([int(s) not in probe for s in ids])
    print(f"[3/4] removing the PROBE set: {len(probe):,} stars -> "
          f"{int((~keep).sum()):,} dropped, {int(keep.sum()):,} eligible")
    ids, y = ids[keep], y[keep]

    if len(ids) < args.n_train:
        raise SystemExit(
            f"[fatal] only {len(ids):,} eligible stars, fewer than "
            f"--n-train {args.n_train:,}. Lower it rather than silently "
            f"training on less than requested.")

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(ids))
    n_cal = int(args.cal_frac * args.n_train)
    n_te = int(args.test_frac * args.n_train)
    tr = perm[:args.n_train]
    cal = perm[args.n_train:args.n_train + n_cal]
    te = perm[args.n_train + n_cal:args.n_train + n_cal + n_te]

    fold = np.full(len(ids), "", dtype=object)
    fold[tr], fold[cal], fold[te] = "train", "cal", "test"
    sel = fold != ""

    df = pd.DataFrame({"gaia_source_id": ids[sel], col: y[sel].astype(np.float32),
                       "fold_full": fold[sel]})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"[4/4] wrote {out}")
    print(df.fold_full.value_counts().to_string())
    print(f"      label col = {col}   (pass this as --label-col)")
    # A zero overlap here is the whole point of the script; assert it.
    assert not (set(df.gaia_source_id.tolist()) & probe), \
        "probe stars leaked into the split"
    print("      ✅ asserted: ZERO overlap with the probe set")


if __name__ == "__main__":
    main()
