"""Build the vsini label dataset for the fine-tune eval.

vsini (projected rotational broadening, km/s) is NATIVELY a high-resolution
spectroscopy measurement — here sourced from GALAH DR4 (``vsini`` +
per-star ``e_vsini``) and APOGEE DR17 (``VSINI``, no per-star error →
systematic floor, same convention as scripts/build_inclination_labels.py).
The multimodal question: can the encoder recover vsini WITHOUT the
APOGEE/GALAH spectra? Physically it should be partially recoverable —
vsini = veq·sin i couples to Prot (LC modalities) × R (Gaia/LAMOST params)
× geometry, so the cross-modal route is Prot+radius with an irreducible
sin-i floor. That makes it a stronger "genuine fusion" test than a label
that lives in exactly one modality.

Unlike the inclination labels (vsini × Prot × R → sin i, heavy quality
gates), this dataset keeps vsini ITSELF as the target — no Prot crossmatch,
no Torres radius — so the sample is ~two orders of magnitude larger and
spans the full activity/rotation range down to the survey resolution floors.

Primary target = ``log_vsini`` (log10 km/s; dynamic range ~2–200 is
multiplicative). ``e_log_vsini`` = e_vsini/(vsini·ln10) for the
inverse-variance loss. Where both surveys measure a star GALAH wins
(real per-star errors, finer resolution floor); both raw values are
retained (``vsini_galah``/``vsini_apogee``) for the overlap cross-check.

Output: ``vsini_dataset.parquet`` keyed on ``gaia_source_id`` (int64).

Usage: python multimodal_alignment/labeled_datasets/build_vsini_dataset.py
           [--galah-vsini-min 2] [--apogee-vsini-min 3] [--out PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

GALAH_PATH = "/home/users/ilay.kamai/work/galah/data/galah_dr4_allstar_240705.fits"
APOGEE_PATH = "/home/users/ilay.kamai/work/apogee/allStar-dr17-synspec_rev1.csv"
MASTER_MIN2 = "/home/users/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"
OUT_DEFAULT = Path(__file__).resolve().parent / "vsini_dataset.parquet"

# APOGEE allStar carries no per-star vsini error → systematic floor
# (same constant as scripts/build_inclination_labels.py).
APOGEE_VSINI_SYS = 2.0   # km/s
APOGEE_VSINI_MAX = 200.0

# Default detection floors ≈ the survey resolution limits (GALAH R~28k,
# APOGEE R~22.5k). Below these the "measurement" is macroturbulence/noise.
# Deliberately far below the inclination builder's 8/10 cuts — for a
# regression target we want the full dynamic range, and log-space training
# compresses the near-floor pileup anyway.
GALAH_VSINI_MIN_DEFAULT = 2.0
APOGEE_VSINI_MIN_DEFAULT = 3.0


def load_galah(vsini_min: float) -> pd.DataFrame:
    cols = ["gaiadr3_source_id", "vsini", "e_vsini", "flag_sp",
            "teff", "logg"]
    g = Table.read(GALAH_PATH).to_pandas()[cols]
    g = g.rename(columns={"gaiadr3_source_id": "gaia_source_id"})
    g = g[(g.gaia_source_id > 0) & (g.flag_sp == 0)
          & g.vsini.notna() & (g.vsini > vsini_min)
          & (g.e_vsini > 0) & (g.e_vsini / g.vsini < 0.5)]
    g["gaia_source_id"] = g.gaia_source_id.astype("int64")
    g = g.drop_duplicates("gaia_source_id")
    g["source"] = "galah"
    print(f"  GALAH: {len(g)} stars with measured vsini > {vsini_min} km/s")
    return g[["gaia_source_id", "vsini", "e_vsini", "teff", "logg", "source"]]


def load_apogee(vsini_min: float) -> pd.DataFrame:
    a = pd.read_csv(APOGEE_PATH, low_memory=False, usecols=[
        "GAIAEDR3_SOURCE_ID", "VSINI", "TEFF", "LOGG", "SNR", "ASPCAPFLAG"])
    a = a.rename(columns={
        "GAIAEDR3_SOURCE_ID": "gaia_source_id", "VSINI": "vsini",
        "TEFF": "teff", "LOGG": "logg"})
    for c in ("vsini", "teff", "logg"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    star_bad = (a.ASPCAPFLAG.fillna(0).astype("int64") & (1 << 23)) != 0
    a = a[(a.gaia_source_id > 0) & ~star_bad & (a.SNR > 70)
          & a.vsini.notna() & (a.vsini > vsini_min)
          & (a.vsini < APOGEE_VSINI_MAX)]
    a["gaia_source_id"] = a.gaia_source_id.astype("int64")
    a["e_vsini"] = np.maximum(0.10 * a.vsini, APOGEE_VSINI_SYS)
    a = a.drop_duplicates("gaia_source_id")
    a["source"] = "apogee"
    print(f"  APOGEE: {len(a)} stars with measured vsini > {vsini_min} km/s")
    return a[["gaia_source_id", "vsini", "e_vsini", "teff", "logg", "source"]]


def build(galah_min: float, apogee_min: float) -> pd.DataFrame:
    galah = load_galah(galah_min)
    apogee = load_apogee(apogee_min)

    # Overlap cross-check before merging (log-space, common floor).
    both = galah.merge(apogee, on="gaia_source_id", suffixes=("_g", "_a"))
    if len(both):
        lg, la = np.log10(both.vsini_g), np.log10(both.vsini_a)
        print(f"  overlap: {len(both)} stars in both surveys | "
              f"corr(log vsini) = {np.corrcoef(lg, la)[0, 1]:.3f} | "
              f"median |Δlog| = {np.median(np.abs(lg - la)):.3f} dex")

    # GALAH wins where both (real per-star errors, finer floor).
    df = pd.concat([galah, apogee], ignore_index=True)
    df = df.drop_duplicates("gaia_source_id", keep="first")

    # Retain both raw values for downstream systematics checks.
    df = df.merge(galah[["gaia_source_id", "vsini"]]
                  .rename(columns={"vsini": "vsini_galah"}),
                  on="gaia_source_id", how="left")
    df = df.merge(apogee[["gaia_source_id", "vsini"]]
                  .rename(columns={"vsini": "vsini_apogee"}),
                  on="gaia_source_id", how="left")

    df["log_vsini"] = np.log10(df.vsini)
    df["e_log_vsini"] = df.e_vsini / (df.vsini * np.log(10.0))
    logg = df["logg"].to_numpy(dtype=np.float64)
    df["evol_class"] = np.where(np.isfinite(logg),
                                np.where(logg >= 3.5, "dwarf", "giant"),
                                "unknown")

    print(f"  merged: {len(df)} unique stars "
          f"({(df.source == 'galah').sum()} galah, "
          f"{(df.source == 'apogee').sum()} apogee)")
    print(f"  log_vsini: median {df.log_vsini.median():.3f}, "
          f"[p1, p99] = [{df.log_vsini.quantile(.01):.3f}, "
          f"{df.log_vsini.quantile(.99):.3f}]")
    return df


def coupling_report(df: pd.DataFrame) -> None:
    """Label↔modality coupling on the min2 master: how many labelled stars
    would keep ≥1 modality after dropping BOTH spectra modalities, and what
    survives. (The activity precedent: lamost coupling was 99.98% → forced
    ablation was the only multimodal test. Here the no-spec support comes
    from the LC/Gaia/LAMOST rows.)"""
    m = pd.read_parquet(MASTER_MIN2, columns=[
        "gaia_source_id", "has_kepler", "has_tess", "has_lamost",
        "has_apogee", "has_galah"])
    m = m.drop_duplicates("gaia_source_id")
    lab = m[m.gaia_source_id.isin(df.gaia_source_id.values)]
    n = len(lab)
    print(f"  master(min2) overlap: {n} labelled stars")
    if n == 0:
        return
    for c in ("has_apogee", "has_galah", "has_kepler", "has_tess", "has_lamost"):
        print(f"    {c}: {lab[c].mean():.3f}")
    no_spec = ~(lab.has_apogee.astype(bool) | lab.has_galah.astype(bool))
    print(f"    neither apogee nor galah modality: {no_spec.sum()} "
          f"({no_spec.mean():.3f}) — the natural no-spec eval set")
    survivors = lab[["has_kepler", "has_tess", "has_lamost"]].astype(bool)
    print(f"    ≥1 surviving non-spec modality: {survivors.any(axis=1).mean():.3f} "
          f"(kepler {survivors.has_kepler.mean():.3f}, "
          f"tess {survivors.has_tess.mean():.3f}, "
          f"lamost {survivors.has_lamost.mean():.3f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--galah-vsini-min", type=float, default=GALAH_VSINI_MIN_DEFAULT)
    ap.add_argument("--apogee-vsini-min", type=float, default=APOGEE_VSINI_MIN_DEFAULT)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()

    print("[build_vsini_dataset]")
    df = build(args.galah_vsini_min, args.apogee_vsini_min)
    coupling_report(df)
    df.to_parquet(args.out, index=False)
    print(f"  wrote {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
