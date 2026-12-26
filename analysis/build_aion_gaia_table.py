#!/usr/bin/env python3
"""Assemble the complete AION-1 Gaia input table for our stars.

AION's Gaia block needs SEVEN inputs per star:
    GaiaXpBp      bp_coefficients      55   <- ESA bulk XP continuous
    GaiaXpRp      rp_coefficients      55   <- ESA bulk XP continuous
    GaiaParallax  parallax              1   <- our master parquet
    Ra / Dec      ra, dec               1   <- our master parquet
    GaiaFluxG/Bp/Rp  phot_*_mean_flux   1   <- DERIVED from our master's mags

WHERE EACH PIECE COMES FROM, AND WHY
------------------------------------
* COEFFICIENTS: only the ESA bulk product has them for everyone. Measured
  alternatives: local hdf5 keeps calibrated flux(N,343) but discarded the
  coefficients; Gaia datalink is ~2.8 s/source (~104 h); MMU HATS covers 48.2%
  of sky; Flatiron MMU covers ~51% net. See analysis/fetch_gaia_xp_bulk.py.

* ASTROMETRY: taken from our own master, NOT re-fetched. Verified against 250
  archive rows: `parallax`, `phot_g/bp/rp_mean_mag` are BIT-IDENTICAL
  (max|diff| = 0.0); ra/dec agree to ~3e-5 deg (0.1", epoch/precision).

* FLUXES: our master stores MAGNITUDES, the bulk XP files carry no photometry,
  and ADQL on gaia_source measured 607 s per 500 sources (~49 h for 145k, and
  it drops the connection at 5,000). So fluxes are DERIVED:
      flux = 10 ** (-0.4 * (mag - ZP))
  with the Gaia DR3 VEGAMAG zero points below. Validated against 250 archive
  rows carrying BOTH mag and flux: median |rel err| ~2.0e-7 in every band, i.e.
  float32 round-off. This is exact, not an approximation.

🚩 THE MASTER HAS DUPLICATE gaia_source_id ROWS -- 250 archive rows matched 280
   master rows. Any join must dedupe first or stars silently multiply.

🚩 Coefficients are passed RAW. AION's scalar codec `_encode()` is the identity
   (`return x.value`); all quantisation happens inside the quantiser, whose
   statistics ship in the pretrained codec. Do NOT pre-normalise.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from util.paths import FAME_DATA

# Gaia DR3 VEGAMAG zero points (validated to ~2e-7 against archive fluxes).
ZP = {"g": 25.6873668671, "bp": 25.3385422158, "rp": 24.7478955012}


def mag_to_flux(mag: np.ndarray, band: str) -> np.ndarray:
    out = np.full(mag.shape, np.nan, np.float64)
    ok = np.isfinite(mag)
    out[ok] = 10.0 ** (-0.4 * (mag[ok] - ZP[band]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xp", required=True,
                    help="merged npz from fetch_gaia_xp_bulk.py "
                         "(source_id / bp_coeff / rp_coeff)")
    ap.add_argument("--master", default=f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet")
    ap.add_argument("--star-ids", required=True,
                    help=".npy of int64 source_ids, or a features npz; defines ROW ORDER")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    p = Path(args.star_ids)
    star_ids = (np.asarray(np.load(p, allow_pickle=True)["star_ids"])
                if p.suffix == ".npz" else np.load(p)).astype("int64")
    n = len(star_ids)
    print(f"[ids] {n} stars define the row order", flush=True)

    xp = np.load(args.xp)
    xp_sid = xp["source_id"].astype("int64")
    print(f"[xp ] {len(xp_sid)} stars with coefficients", flush=True)

    m = pd.read_parquet(args.master, columns=[
        "gaia_source_id", "ra", "dec", "parallax",
        "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"])
    m["gaia_source_id"] = m["gaia_source_id"].astype("int64")
    before = len(m)
    m = m.drop_duplicates(subset="gaia_source_id", keep="first")
    print(f"[cat] master {before} rows -> {len(m)} after dedupe on gaia_source_id "
          f"({before - len(m)} dropped)", flush=True)

    # Align everything to star_ids order.
    order = pd.DataFrame({"gaia_source_id": star_ids})
    j = order.merge(m, on="gaia_source_id", how="left")
    assert len(j) == n, f"join changed row count {n} -> {len(j)}"

    xp_pos = pd.Series(np.arange(len(xp_sid)), index=xp_sid)
    idx = xp_pos.reindex(star_ids).to_numpy()
    has_xp = np.isfinite(idx)
    idx_i = np.where(has_xp, np.nan_to_num(idx, nan=0), 0).astype("int64")

    bp = np.full((n, 55), np.nan, np.float32)
    rp = np.full((n, 55), np.nan, np.float32)
    bp[has_xp] = xp["bp_coeff"][idx_i[has_xp]]
    rp[has_xp] = xp["rp_coeff"][idx_i[has_xp]]

    flux = {b: mag_to_flux(j[f"phot_{b}_mean_mag"].to_numpy(float), b)
            for b in ("g", "bp", "rp")}

    complete = (has_xp
                & np.isfinite(j["parallax"].to_numpy(float))
                & np.isfinite(j["ra"].to_numpy(float))
                & np.isfinite(j["dec"].to_numpy(float))
                & np.isfinite(flux["g"]) & np.isfinite(flux["bp"]) & np.isfinite(flux["rp"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, star_ids=star_ids, has_xp=has_xp, complete=complete,
        bp_coeff=bp, rp_coeff=rp,
        parallax=j["parallax"].to_numpy(np.float32),
        ra=j["ra"].to_numpy(np.float32), dec=j["dec"].to_numpy(np.float32),
        flux_g=flux["g"].astype(np.float32),
        flux_bp=flux["bp"].astype(np.float32),
        flux_rp=flux["rp"].astype(np.float32),
    )
    print(f"\n[out] {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"  with XP coefficients : {has_xp.sum():7d} / {n}  ({100 * has_xp.mean():5.1f}%)")
    print(f"  ALL 7 inputs present : {complete.sum():7d} / {n}  ({100 * complete.mean():5.1f}%)")
    print("  ^ this is the AION-usable sample; FAME must be scored on the SAME "
          "subset or the comparison is not paired.")


if __name__ == "__main__":
    main()
