"""
Add reliability + consistency columns to ages_dataset.parquet, then emit a
shrunk `ages_dataset_reliable.parquet` containing only stars in the
{gold, high, medium} tiers.

Per-star outputs added:
  rel_err_<cat>          : σ(age)/age for every catalog with an error column
  consistent_multimethod : multimethod (n_age_methods≥2) AND max pairwise
                            rel-diff of available ages < 0.30
  reliability_tier       : 'gold' | 'high' | 'medium' | 'no_err' | 'low'

Tier rubric (per consensus-source):
  gold    - asteroseismic (apokasc3) OR cluster-member (chronoflow / hunt2023)
            -- cluster ages from cluster_ages_canonical, well-known sky-Truth.
  high    - rel_err of the consensus source < 0.20
  medium  - 0.20 ≤ rel_err < 0.40
            OR no_err catalog winning consensus but consistent_multimethod
            (i.e. galah or kounkel agrees with another catalog within 30%)
  no_err  - consensus source has NO error column AND no multimethod backup
  low     - rel_err ≥ 0.40

The reliable subset = {gold, high, medium}.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labeled_datasets")
SRC  = ROOT / "ages_dataset.parquet"
OUT_FULL     = ROOT / "ages_dataset.parquet"            # overwritten with extra cols
OUT_RELIABLE = ROOT / "ages_dataset_reliable.parquet"   # filtered subset

# 2026-05-25: claytor_2024 removed; bouma_2024 + angus_2023 added (field gyro
# with per-star uncertainties → land in `high` or `medium` via the rel_err
# branch, not the NO_ERR_CATS branch).
CATS = ["apokasc3", "xiang_rix_2022", "kounkel_2022", "hunt2023_cluster",
        "chronoflow_cluster", "starhorse_v2", "galah_dr4",
        "bouma_2024", "gyrointerp_mcq14", "gyrointerp_tars", "angus_2023"]
NO_ERR_CATS = {"galah_dr4", "kounkel_2022"}
CLUSTER_CATS = {"chronoflow_cluster", "hunt2023_cluster"}
ASTERO_CATS  = {"apokasc3"}
GYRO_CATS    = {"bouma_2024", "gyrointerp_mcq14", "gyrointerp_tars", "angus_2023"}

CONSISTENT_TOL = 0.30


def main():
    df = pd.read_parquet(SRC)
    n = len(df)
    print(f"loaded ages_dataset.parquet: {n:,} stars, {len(df.columns)} columns")

    # Per-catalog relative error.
    for c in CATS:
        age = df[f"age_{c}"]
        err = df[f"age_err_{c}"]
        df[f"rel_err_{c}"] = (err.abs() / age).where(age > 0)

    # Multimethod consistency: gather per-star list of available ages, compute
    # max pairwise rel diff. Vectorized via numpy.
    age_arr = df[[f"age_{c}" for c in CATS]].to_numpy(dtype=float)
    valid = ~np.isnan(age_arr) & (age_arr > 0)
    n_methods = valid.sum(axis=1)

    # rel-diff vs the row-median of available ages — simpler and stable than
    # full pairwise: max |a_i - median| / median across available i's.
    med = np.where(valid.any(axis=1),
                   np.nanmedian(np.where(valid, age_arr, np.nan), axis=1),
                   np.nan)
    devs = np.abs(age_arr - med[:, None]) / med[:, None]
    devs = np.where(valid, devs, 0.0)
    max_dev = devs.max(axis=1)
    consistent = (n_methods >= 2) & (max_dev < CONSISTENT_TOL)
    df["consistent_multimethod"] = consistent
    df["max_pairwise_dev"]       = np.where(n_methods >= 2, max_dev, np.nan)

    # Reliability tier — driven by consensus source.
    src = df["age_consensus_source"].astype(str)
    rel_err = np.full(n, np.nan)
    for c in CATS:
        mask = (src.values == c)
        rel_err[mask] = df.loc[mask, f"rel_err_{c}"].values

    tier = np.full(n, "low", dtype=object)
    is_astero  = src.isin(ASTERO_CATS).values
    is_cluster = src.isin(CLUSTER_CATS).values
    has_err    = ~np.isnan(rel_err)
    is_no_err  = (src.isin(NO_ERR_CATS).values) & (~has_err)

    high_mask   = has_err & (rel_err < 0.20)
    medium_mask = has_err & (rel_err >= 0.20) & (rel_err < 0.40)
    tier[high_mask]                = "high"
    tier[medium_mask]              = "medium"
    tier[is_no_err & consistent]   = "medium"
    tier[is_no_err & ~consistent]  = "no_err"
    tier[is_astero | is_cluster]   = "gold"   # apply last so gold isn't overwritten

    df["reliability_tier"]       = tier
    df["age_consensus_rel_err"]  = rel_err

    # Save full wide table with new columns.
    df.to_parquet(OUT_FULL, index=False)
    # Reliable subset.
    reliable = df[df["reliability_tier"].isin(["gold", "high", "medium"])].copy()
    reliable.to_parquet(OUT_RELIABLE, index=False)

    # Reporting.
    print()
    print("reliability_tier breakdown (consensus-source driven):")
    for t, k in df["reliability_tier"].value_counts().items():
        print(f"  {t:<10s}: {k:>8,}")

    print()
    print(f"consistent_multimethod (n>=2 & max-dev<{CONSISTENT_TOL}): "
          f"{int(consistent.sum()):,} stars")
    print(f"n_age_methods >=2: {int((n_methods >= 2).sum()):,}")

    print()
    print(f"shrunk reliable subset -> {OUT_RELIABLE.name}: "
          f"{len(reliable):,} stars ({100*len(reliable)/n:.1f}% of full)")
    print("  consensus_source breakdown in reliable subset:")
    for s, k in reliable.age_consensus_source.value_counts().items():
        print(f"    {s:<22s}: {k:>8,}")


if __name__ == "__main__":
    main()
