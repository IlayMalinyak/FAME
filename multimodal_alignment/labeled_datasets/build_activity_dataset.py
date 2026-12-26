"""Build the chromospheric-activity label dataset (logR'HK) for the fine-tune eval.

Source: ``$FAME_DATA/lamost/lamost_chromos_activity.fit``
(LAMOST DR8 Ca II H&K activity catalogue, 1.12M spectra). The activity index
is derived from the Ca II H&K resonance lines — so it is NATIVELY a LAMOST-only
measurement. Keyed by ``GaiaDR3`` (the alignment master's anchor) → no bridge
needed.

We aggregate per Gaia DR3 source (median across the star's LAMOST visits;
161k stars have ≥2 visits, up to 31) and mask the catalogue sentinels:
  - logR'HK family (``logRpHKcl``, ``logRHKcl``, ``logRpHKPh``): valid in
    (-7, 1); ``-1e+04`` is the invalid sentinel.
  - ``SMWO`` (Mount-Wilson S-index), ``Stri`` (Ca triplet index): valid in
    (0, 10).
  - ``Teff``: kept (median) in (3000, 8000) K for the photospheric-confound
    control — logR'HK correlates only mildly with Teff (r≈0.23 on this set),
    so recovering it from other modalities is NOT a trivial Teff proxy.

Primary target column = ``logRpHKcl`` (the standard photosphere-subtracted
chromospheric activity index R'HK). Alternates are retained for ablations.

Output: ``activity_dataset.parquet`` keyed on ``gaia_source_id`` (int64),
one row per star, with the median activity indices + ``n_lamost_obs``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from util.paths import FAME_DATA

SRC_FIT = Path(FAME_DATA, "lamost/lamost_chromos_activity.fit")
OUT_PATH = Path(__file__).resolve().parent / "activity_dataset.parquet"

# (column, lo, hi) inclusive-exclusive validity windows for sentinel masking.
ACTIVITY_COLS = [
    ("logRpHKcl", -7.0, 1.0),   # R'HK, photosphere-subtracted (PRIMARY)
    ("logRHKcl",  -7.0, 1.0),   # R_HK, calibrated (no photosphere subtraction)
    ("logRpHKPh", -7.0, 1.0),   # R'HK, photometric photosphere correction
    ("SMWO",       0.0, 10.0),  # Mount-Wilson S-index
    ("Stri",       0.0, 10.0),  # Ca II triplet index
]
TEFF_LO, TEFF_HI = 3000.0, 8000.0


def build() -> pd.DataFrame:
    t = Table.read(SRC_FIT, hdu=1)
    # e_logRpHKcl is the per-visit uncertainty on the primary target. We carry
    # its per-star median so downstream can report the label-noise R² ceiling
    # (≈0.95: signal std 0.24 dex vs effective label noise ≈0.05 dex) and
    # optionally error-gate the training set.
    cols = ["GaiaDR3", "Teff", "e_logRpHKcl"] + [c for c, _, _ in ACTIVITY_COLS]
    df = t[cols].to_pandas()
    df = df.rename(columns={"GaiaDR3": "gaia_source_id"})
    df = df[df["gaia_source_id"] > 0].copy()
    n_rows0 = len(df)

    # Mask sentinels / out-of-range to NaN per column.
    for c, lo, hi in ACTIVITY_COLS:
        x = df[c].to_numpy(dtype=np.float64)
        df[c] = np.where((x > lo) & (x < hi) & np.isfinite(x), x, np.nan)
    teff = df["Teff"].to_numpy(dtype=np.float64)
    df["Teff"] = np.where((teff > TEFF_LO) & (teff < TEFF_HI) & np.isfinite(teff),
                          teff, np.nan)
    eerr = df["e_logRpHKcl"].to_numpy(dtype=np.float64)
    df["e_logRpHKcl"] = np.where((eerr > 0) & (eerr < 5) & np.isfinite(eerr),
                                 eerr, np.nan)

    # Drop spectra with no valid primary activity index (can't aggregate them).
    df = df[df["logRpHKcl"].notna()].copy()
    print(f"[activity] {len(df):,}/{n_rows0:,} spectra with valid logRpHKcl "
          f"({df['gaia_source_id'].nunique():,} unique Gaia DR3)")

    # Median across visits, count of valid primary-index visits per star.
    agg = (df.groupby("gaia_source_id")
             .agg(**{c: (c, "median") for c, _, _ in ACTIVITY_COLS},
                  Teff=("Teff", "median"),
                  e_logRpHKcl=("e_logRpHKcl", "median"),
                  n_lamost_obs=("logRpHKcl", "size"))
             .reset_index())
    agg["gaia_source_id"] = agg["gaia_source_id"].astype("int64")
    agg["n_lamost_obs"] = agg["n_lamost_obs"].astype("int32")

    print(f"[activity] aggregated → {len(agg):,} unique stars")
    print(f"[activity] logRpHKcl: med={agg['logRpHKcl'].median():.3f} "
          f"[{agg['logRpHKcl'].min():.2f}, {agg['logRpHKcl'].max():.2f}]; "
          f"multi-visit (≥2): {(agg['n_lamost_obs'] >= 2).sum():,}")
    return agg


def main() -> None:
    agg = build()
    agg.to_parquet(OUT_PATH, index=False)
    print(f"[activity] wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
