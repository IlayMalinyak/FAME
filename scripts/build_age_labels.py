"""
Build the stellar-age evaluation label for the alignment probe.

Tiered priority merge — for each `gaia_source_id` the highest-priority source
wins. Lower-priority sources contribute only stars not already supplied by a
higher tier.

    priority 0  asteroseismic   ages_dataset.csv  (age_ref == asteroseismology)
    priority 1  gyrochronology  ages_dataset.csv  (gyro, filtered)
    priority 2  GALAH DR4       isochrone age, flag_sp == 0
    priority 3  Berger Kepler   isochrone Age, Age flag != True

Singles-equivalent for age: no analogue. Lower tiers add coverage; uncertainty
of the assigned age is recorded in `age_error` so the eval can weight if it
wants. Eval today reads only (gaia_source_id, age) — extras are diagnostic.

Output: MultiDESA/multimodal_alignment/labels/age_labels.parquet
        gaia_source_id, KID, age, age_error, teff, age_method, source_priority,
        reliable_reason
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

AGES_PATH   = "/home/ilay.kamai/work/lightPred/tables/ages_dataset.csv"
GYRO_PATH   = "/home/ilay.kamai/work/lightPred/tables/ages_dataset_gyro.csv"
GALAH_PATH  = "/home/ilay.kamai/work/galah/data/galah_dr4_allstar_240705.fits"
BERGER_PATH = "/home/ilay.kamai/work/lightPred/tables/berger_catalog_full.csv"
A1_PATH     = "/home/ilay.kamai/work/lightPred/tables/GodoyRivera25_TableA1.csv"
OUT_DEFAULT = "/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labels/age_labels.parquet"

_OUT_COLS = ["gaia_source_id", "KID", "age", "age_error", "teff",
             "age_method", "source_priority", "reliable_reason"]


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in _OUT_COLS})


def _coerce_int64(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def load_ages_dataset(path: str, gyro_max_relerr: float,
                       consistency_path: str, consistency_tol: float
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (asteroseismic, filtered-gyro) frames in the unified schema."""
    if not Path(path).exists():
        warnings.warn(f"ages_dataset missing: {path}")
        return _empty_frame(), _empty_frame()

    a = pd.read_csv(path, low_memory=False, dtype={"GaiaDR3": str})
    a = a[a["final_age"].notna() & (a["final_age"] > 0)].reset_index(drop=True)

    # Effective Teff for diagnostics: adopted (gyro) -> Berger -> APOGEE.
    teff = a["adopted_Teff"]
    for _fb in ("Teff_y", "Teff17", "Teff16"):
        teff = teff.fillna(a[_fb])

    method = a["age_ref"].astype(str)
    is_astero = method == "asteroseismology"
    is_gyro   = method == "gyro_gyro"

    astero = pd.DataFrame({
        "gaia_source_id": _coerce_int64(a.loc[is_astero, "GaiaDR3"]),
        "KID":            a.loc[is_astero, "KID"].astype("Int64"),
        "age":            a.loc[is_astero, "final_age"].astype(float),
        "age_error":      a.loc[is_astero, "age_error"].astype(float),
        "teff":           teff.loc[is_astero].astype(float),
        "age_method":     "asteroseismic",
        "source_priority": 0,
        "reliable_reason": "asteroseismic",
    })

    # Filtered gyro — existing reliability gates.
    relerr = a["age_error"].abs() / a["final_age"]
    low_err = is_gyro & (relerr < gyro_max_relerr)

    if Path(consistency_path).exists():
        g = pd.read_csv(consistency_path, low_memory=False)[["KID", "final_age"]]
        g = g.dropna().drop_duplicates("KID").rename(columns={"final_age": "age_xcat"})
        a = a.merge(g, on="KID", how="left")
        frac_diff = (a["final_age"] - a["age_xcat"]).abs() / (
            0.5 * (a["final_age"] + a["age_xcat"]))
        consistent = is_gyro & a["age_xcat"].notna() & (frac_diff < consistency_tol)
    else:
        warnings.warn(f"gyro consistency catalog missing: {consistency_path}")
        consistent = pd.Series(False, index=a.index)

    keep_gyro = low_err | consistent
    reason = np.where(
        low_err & consistent, "gyro_lowerr+consistent",
        np.where(low_err, "gyro_lowerr",
                 np.where(consistent, "gyro_consistent", "")))

    gyro = pd.DataFrame({
        "gaia_source_id": _coerce_int64(a.loc[keep_gyro, "GaiaDR3"]),
        "KID":            a.loc[keep_gyro, "KID"].astype("Int64"),
        "age":            a.loc[keep_gyro, "final_age"].astype(float),
        "age_error":      a.loc[keep_gyro, "age_error"].astype(float),
        "teff":           teff.loc[keep_gyro].astype(float),
        "age_method":     "gyro",
        "source_priority": 1,
        "reliable_reason": reason[keep_gyro.values],
    })

    return astero, gyro


def load_galah(path: str) -> pd.DataFrame:
    """GALAH DR4 isochrone ages — flag_sp == 0 gate. No per-star age error
    column exists in DR4; downstream consumers see age_error = NaN.
    """
    if not Path(path).exists():
        warnings.warn(f"GALAH DR4 missing: {path}")
        return _empty_frame()

    from astropy.io import fits
    with fits.open(path, memmap=True) as hdul:
        data = hdul[1].data
        gid  = np.asarray(data["gaiadr3_source_id"], dtype="int64")
        age  = np.asarray(data["age"], dtype="float64")
        flag = np.asarray(data["flag_sp"], dtype="int64")
        teff = np.asarray(data["teff"], dtype="float64") if "teff" in [c.name for c in hdul[1].columns] else np.full_like(age, np.nan)

    keep = (flag == 0) & np.isfinite(age) & (age > 0) & (gid > 0)
    n = int(keep.sum())
    if n == 0:
        return _empty_frame()

    df = pd.DataFrame({
        "gaia_source_id": pd.array(gid[keep], dtype="Int64"),
        "KID":            pd.array([pd.NA] * n, dtype="Int64"),
        "age":            age[keep],
        "age_error":      np.full(n, np.nan),
        "teff":           teff[keep],
        "age_method":     "galah",
        "source_priority": 2,
        "reliable_reason": "galah_dr4_flag_sp0",
    })
    return df


def load_berger(path: str, a1_path: str, max_relerr: float) -> pd.DataFrame:
    """Berger Kepler isochrone ages, bridged KID -> GaiaDR3 via Godoy-Rivera A1.
    Berger 'Age flag' marks unreliable estimates; drop those. Asymmetric
    errors E_Age (upper) / e_Age (lower) are averaged for the relative-error
    filter.
    """
    if not Path(path).exists():
        warnings.warn(f"Berger catalog missing: {path}")
        return _empty_frame()
    if not Path(a1_path).exists():
        warnings.warn(f"Godoy-Rivera A1 bridge missing: {a1_path}")
        return _empty_frame()

    b = pd.read_csv(path, low_memory=False,
                    usecols=["KID", "Age", "E_Age", "e_Age", "Age flag", "Teff"])
    a1 = pd.read_csv(a1_path, low_memory=False, usecols=["KIC", "GaiaDR3"],
                     dtype={"GaiaDR3": str})

    # 'Age flag' is True when Berger flagged the age as unreliable. NaN = OK.
    flag_bad = b["Age flag"].astype(str).str.lower() == "true"
    avg_err  = 0.5 * (b["E_Age"].abs() + b["e_Age"].abs())
    relerr   = avg_err / b["Age"]
    keep = b["Age"].notna() & (b["Age"] > 0) & (~flag_bad) & (relerr < max_relerr)
    b = b[keep].copy()

    merged = b.merge(a1, left_on="KID", right_on="KIC", how="inner")
    merged = merged[merged["GaiaDR3"].notna()].copy()

    out = pd.DataFrame({
        "gaia_source_id": _coerce_int64(merged["GaiaDR3"]),
        "KID":            merged["KID"].astype("Int64"),
        "age":            merged["Age"].astype(float),
        "age_error":      (0.5 * (merged["E_Age"].abs() + merged["e_Age"].abs())).astype(float),
        "teff":           merged["Teff"].astype(float),
        "age_method":     "berger",
        "source_priority": 3,
        "reliable_reason": "berger_isochrone",
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gyro-max-relerr",   type=float, default=0.30)
    ap.add_argument("--consistency-tol",   type=float, default=0.20)
    ap.add_argument("--berger-max-relerr", type=float, default=0.30)
    ap.add_argument("--ages-path",   default=AGES_PATH)
    ap.add_argument("--gyro-path",   default=GYRO_PATH)
    ap.add_argument("--galah-path",  default=GALAH_PATH)
    ap.add_argument("--berger-path", default=BERGER_PATH)
    ap.add_argument("--a1-path",     default=A1_PATH)
    ap.add_argument("--out",         default=OUT_DEFAULT)
    args = ap.parse_args()

    astero, gyro = load_ages_dataset(
        args.ages_path, args.gyro_max_relerr, args.gyro_path, args.consistency_tol)
    galah  = load_galah(args.galah_path)
    berger = load_berger(args.berger_path, args.a1_path, args.berger_max_relerr)

    per_source_counts = {
        "asteroseismic": len(astero),
        "gyro":          len(gyro),
        "galah":         len(galah),
        "berger":        len(berger),
    }

    merged = pd.concat([astero, gyro, galah, berger], ignore_index=True)
    merged = merged[merged["gaia_source_id"].notna()].copy()
    merged = (merged
              .sort_values("source_priority", kind="stable")
              .drop_duplicates("gaia_source_id", keep="first")
              .reset_index(drop=True))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    merged[_OUT_COLS].to_parquet(args.out, index=False)

    print(f"{'='*64}\nAGE LABELS  ->  {args.out}\n{'='*64}")
    print("  per-source candidates:")
    for k, v in per_source_counts.items():
        print(f"    {k:<14s} : {v}")
    print(f"  merged unique gaia_source_id : {len(merged)}")
    print("  by method (after merge):")
    for k, v in merged["age_method"].value_counts().to_dict().items():
        rng = merged[merged["age_method"] == k]["age"]
        print(f"    {k:<14s} : {v:>8d}   age range [{rng.min():.2f}, {rng.max():.2f}] Gyr, median {rng.median():.2f}")


if __name__ == "__main__":
    main()
