"""Compute per-feature z-score statistics for the 13-d alignment-time aux
modality (gaia_aux 8d + kinematics 4d + has_kinematics indicator 1d).

Stats are computed on the alignment TRAIN split only (no leakage) and saved
to ``multimodal_alignment/labeled_datasets/aux_stats.npz``. The dataset loader
applies ``(x - mean) / std`` at load time so the backbone's input projector
sees a unit-scale vector regardless of the wildly different per-feature
dynamic ranges (parallax mas, G mag, σ km/s, etc.).

The 13-d layout (kept consistent everywhere downstream):

    0   log1p_ruwe
    1   log1p_astrometric_excess_noise
    2   parallax
    3   parallax_error
    4   parallax_over_error
    5   pmra
    6   pmdec
    7   phot_g_mean_mag
    8   U
    9   V
    10  W
    11  sigma
    12  has_kinematics              (0/1 indicator — stats forced to (0, 1))

Run once:

    python scripts/build_aux_stats.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from multimodal_alignment.evaluation.fine_tune.datasets import (  # noqa: E402
    load_gaia_aux, load_kinematics_aux,
)
from util.paths import FAME_DATA

MASTER_PATH = f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"
TRAIN_SPLIT = REPO / "multimodal_alignment" / "splits" / "multimodal_train.txt"
OUT_PATH = REPO / "multimodal_alignment" / "labeled_datasets" / "aux_stats.npz"

# Indicator dim — kept raw (no rescaling) so the projector's LayerNorm sees
# the 0/1 flag at unit scale.
INDICATOR_IDX = 12

AUX_FEATURE_NAMES = [
    "log1p_ruwe", "log1p_astrometric_excess_noise",
    "parallax", "parallax_error", "parallax_over_error",
    "pmra", "pmdec", "phot_g_mean_mag",
    "U", "V", "W", "sigma",
    "has_kinematics",
]


def main() -> None:
    import argparse
    import pandas as pd
    from multimodal_alignment.evaluation.fine_tune.datasets import _KIN_PATH

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", default=MASTER_PATH,
                   help="master parquet for gaia_aux (default: min2)")
    p.add_argument("--kinematics", default=str(_KIN_PATH),
                   help="kinematics table (default: min2 kinematics_dataset.parquet)")
    p.add_argument("--ids", default=str(TRAIN_SPLIT),
                   help="newline txt of gaia_source_ids to fit stats on, OR "
                        "'master' to use every unique anchor in --master "
                        "(use this for the internally-split 8M min1 run)")
    p.add_argument("--out", default=str(OUT_PATH), help="output .npz")
    args = p.parse_args()

    if args.ids == "master":
        print(f"Using every unique gaia_source_id in {args.master} ...")
        ids_df = pd.read_parquet(args.master, columns=["gaia_source_id"])
        train_ids = (ids_df["gaia_source_id"].dropna()
                     .drop_duplicates().to_numpy().astype(np.int64))
    elif args.ids == "sky_train":   # leak-free retrain: the alignment TRAIN stars of $FAME_SKY_SPLIT only
        import os
        a = pd.read_parquet(f"{os.environ['FAME_SKY_SPLIT']}/align_stars.parquet", columns=["gaia_source_id", "side"])
        train_ids = a.gaia_source_id[a.side == "train"].dropna().drop_duplicates().to_numpy().astype(np.int64)
    else:
        print(f"Loading id list from {args.ids} ...")
        train_ids = np.loadtxt(args.ids, dtype=np.int64)
    print(f"  {len(train_ids):,} gaia_source_ids")

    print("Loading gaia_aux features ...")
    gaia = load_gaia_aux(train_ids, master_path=args.master)
    Xg = np.asarray(gaia["X"], dtype=np.float64)  # (N, 8)
    print(f"  gaia_aux shape={Xg.shape} cols={gaia['feature_names']}")

    print("Loading kinematics features ...")
    kin = load_kinematics_aux(train_ids, kinematics_path=args.kinematics)
    Xk = np.asarray(kin["X"], dtype=np.float64)  # (N, 4)
    print(f"  kinematics shape={Xk.shape} cols={kin['feature_names']}")

    # Has-kinematics indicator: the loader median-imputes missing rows, so we
    # recover the presence flag from the source parquet directly.
    kin_df = pd.read_parquet(args.kinematics, columns=["gaia_source_id", "has_uvw"])
    kin_df = kin_df.drop_duplicates("gaia_source_id", keep="first")
    has_kin_lookup = dict(zip(kin_df["gaia_source_id"].to_numpy(),
                               kin_df["has_uvw"].to_numpy().astype(np.float32)))
    has_kin = np.array(
        [has_kin_lookup.get(int(s), 0.0) for s in train_ids], dtype=np.float32
    )
    print(f"  has_kinematics: {int(has_kin.sum()):,}/{len(has_kin):,} stars present "
          f"({has_kin.mean():.1%})")

    X = np.concatenate([Xg, Xk, has_kin.reshape(-1, 1)], axis=1)
    assert X.shape[1] == 13, X.shape

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    # Guard against zero-variance columns (shouldn't happen but defensive).
    std = np.where(std > 1e-8, std, 1.0)
    # Keep indicator raw — the projector's LayerNorm sees a unit-magnitude
    # 0/1 flag, and no spurious centering from train-set imbalance.
    mean[INDICATOR_IDX] = 0.0
    std[INDICATOR_IDX] = 1.0

    print("\nPer-feature stats:")
    print(f"  {'idx':>3}  {'name':<32}{'mean':>12}{'std':>12}")
    for i, n in enumerate(AUX_FEATURE_NAMES):
        marker = "  (raw)" if i == INDICATOR_IDX else ""
        print(f"  {i:>3}  {n:<32}{mean[i]:>12.4f}{std[i]:>12.4f}{marker}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        feature_names=np.array(AUX_FEATURE_NAMES),
        n_train=len(train_ids),
        indicator_idx=INDICATOR_IDX,
    )
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
