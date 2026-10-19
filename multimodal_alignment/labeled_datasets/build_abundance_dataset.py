"""Build the cross-modal ABUNDANCE label dataset for the fine-tune eval.

Motivation (see plan WS2): the two high-resolution spectroscopic surveys resolve
individual-element abundances that LAMOST (R~1800) and the light curves physically
cannot. We want to test whether the alignment can predict these abundances for
stars that LACK the survey that measured them (drop-survey modality dropout).

Two sources, both already on disk:
  * APOGEE DR17 allStar (synspec rev1):
    ``/home/users/ilay.kamai/work/apogee/allStar-dr17-synspec_rev1.csv``
    Elements: C, N, Mg, Al, Si, Mn, Ce (X_FE + _ERR + _FLAG) plus ALPHA_M (+_ERR).
    Join: APOGEE_ID == master ``apogee_id`` (2MASS-style string).
  * GALAH DR4 allstar:
    ``/home/users/ilay.kamai/work/galah/data/galah_dr4_allstar_240705.fits``
    Elements: Mg, Al, Si, Mn (overlap w/ APOGEE) + Y, Ba, Eu (neutron-capture,
    GALAH-unique) as ``x_fe`` (+ ``e_x_fe`` + ``flag_x_fe``).
    Join: sobject_id == master ``galah_sobject_id``.

Both are joined onto the alignment master (``multimodal_df_min2.parquet``) by the
survey's own ID, so the labelled star is exactly the aligned star and carries the
master ``gaia_source_id`` (the alignment anchor). This avoids each survey's
internal Gaia column and its precision pitfalls.

For elements measured by BOTH surveys we keep both columns (``MG_FE_apogee`` /
``MG_FE_galah``) so cross-survey consistency is checkable and the drop-target is
unambiguous (APOGEE-sourced label -> drop apogee; GALAH-sourced -> drop galah).

Output: ``abundance_dataset.parquet`` keyed on ``gaia_source_id`` (int64), one row
per star, with per-(element, source) value + error, plus teff/logg for a
dwarf/giant meta bucket.

Quality gates:
  * APOGEE: per-element X_FE_FLAG == 0; global ASPCAPFLAG STAR_BAD (bit 23) unset;
    finite; |[X/Fe]| < 2 (physical). Dedup allStar to one row per APOGEE_ID (max SNR).
  * GALAH: per-element flag_x_fe == 0; flag_sp == 0; finite; |[X/Fe]| < 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

MASTER_PATH = Path("/home/users/ilay.kamai/work/multimodal/multimodal_df_min2.parquet")
APOGEE_CSV = Path("/home/users/ilay.kamai/work/apogee/allStar-dr17-synspec_rev1.csv")
GALAH_FITS = Path("/home/users/ilay.kamai/work/galah/data/galah_dr4_allstar_240705.fits")
OUT_PATH = Path(__file__).resolve().parent / "abundance_dataset.parquet"

# APOGEE elements with X_FE / X_FE_ERR / X_FE_FLAG triplets.
APOGEE_ELEMENTS = ["C", "N", "MG", "AL", "SI", "MN", "CE"]
# APOGEE ratios stored as X_M with an _ERR but no per-element _FLAG.
APOGEE_EXTRA = ["ALPHA_M"]
# GALAH elements: lowercase x_fe / e_x_fe / flag_x_fe. Mg/Al/Si/Mn overlap APOGEE;
# Y/Ba/Eu are the neutron-capture elements APOGEE does not measure.
# Ca/Ti/Na/Ni/Cr added 2026-07-22 so this covers all 11 elements the
# galah_abund SpectralViT encoder is supervised on (Mg Si Ca Ti Na Al Mn Ni Cr
# Ba Y) — they become the alignment's GALAH residual-supervision targets.
# Eu is kept but is NOT encoder-supervised (it stays a downstream-only label).
GALAH_ELEMENTS = ["mg", "al", "si", "mn", "y", "ba", "eu",
                  "ca", "ti", "na", "ni", "cr"]

ASPCAP_STAR_BAD = 1 << 23  # ASPCAPFLAG STAR_BAD bit
ABUND_ABS_MAX = 2.0        # |[X/Fe]| physical clip


def _master_id_maps() -> pd.DataFrame:
    """One row per gaia_source_id with its APOGEE_ID + GALAH sobject_id + teff/logg."""
    m = pd.read_parquet(
        MASTER_PATH,
        columns=["gaia_source_id", "apogee_id", "galah_sobject_id", "teff", "logg"],
    )
    m = m[m["gaia_source_id"].notna()].copy()
    m["gaia_source_id"] = m["gaia_source_id"].astype("int64")
    # sobject_id is <2^53 so float64 is exact; cast to nullable Int64 for the join.
    sob = m["galah_sobject_id"]
    m["galah_sobject_id"] = pd.array(
        np.where(sob.notna(), sob.to_numpy(dtype="float64"), np.nan), dtype="float64"
    )
    # Collapse to star level: first non-null survey id + median teff/logg.
    g = m.groupby("gaia_source_id").agg(
        apogee_id=("apogee_id", lambda s: s.dropna().iloc[0] if s.notna().any() else pd.NA),
        galah_sobject_id=("galah_sobject_id",
                          lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
        teff=("teff", "median"),
        logg=("logg", "median"),
    ).reset_index()
    g["galah_sobject_id"] = g["galah_sobject_id"].round().astype("Int64")
    print(f"[abund] master: {len(g):,} unique gaia "
          f"({g.apogee_id.notna().sum():,} w/ apogee_id, "
          f"{g.galah_sobject_id.notna().sum():,} w/ galah_sobject_id)")
    return g


def _gate(vals: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Apply a boolean quality mask + finite + physical-range clip -> NaN elsewhere."""
    x = np.asarray(vals, dtype=np.float64)
    good = ok & np.isfinite(x) & (np.abs(x) < ABUND_ABS_MAX)
    return np.where(good, x, np.nan)


def _apogee_table() -> pd.DataFrame:
    """Per-APOGEE_ID gated abundances (one row per star, max-SNR dedup)."""
    usecols = ["APOGEE_ID", "SNR", "STARFLAG", "ASPCAPFLAG"]
    for el in APOGEE_ELEMENTS:
        usecols += [f"{el}_FE", f"{el}_FE_ERR", f"{el}_FE_FLAG"]
    for el in APOGEE_EXTRA:
        usecols += [el, f"{el}_ERR"]
    d = pd.read_csv(APOGEE_CSV, usecols=usecols)
    # APOGEE_ID is stored as a bytes-repr string ("b'2M00...'") — the FITS-bytes
    # -> CSV artifact. Strip the b'...' wrapper to match the master's clean id.
    d["APOGEE_ID"] = d["APOGEE_ID"].astype(str).str.replace(r"^b'(.*)'$", r"\1", regex=True)
    # Dedup to one row per star: keep the highest-SNR spectrum.
    d = d.sort_values("SNR", ascending=False).drop_duplicates("APOGEE_ID", keep="first")
    star_bad = (d["ASPCAPFLAG"].to_numpy(dtype=np.int64) & ASPCAP_STAR_BAD) != 0

    out = pd.DataFrame({"apogee_id": d["APOGEE_ID"].to_numpy()})
    for el in APOGEE_ELEMENTS:
        ok = (d[f"{el}_FE_FLAG"].to_numpy(dtype=np.int64) == 0) & (~star_bad)
        out[f"{el}_FE_apogee"] = _gate(d[f"{el}_FE"].to_numpy(), ok)
        out[f"{el}_FE_apogee_err"] = np.where(
            np.isfinite(out[f"{el}_FE_apogee"]), d[f"{el}_FE_ERR"].to_numpy(dtype=np.float64), np.nan)
    for el in APOGEE_EXTRA:
        ok = ~star_bad  # no per-element flag for the X_M ratios
        out[f"{el}_apogee"] = _gate(d[el].to_numpy(), ok)
        out[f"{el}_apogee_err"] = np.where(
            np.isfinite(out[f"{el}_apogee"]), d[f"{el}_ERR"].to_numpy(dtype=np.float64), np.nan)
    val_cols = [c for c in out.columns if c.endswith("_apogee")]
    n_any = out[val_cols].notna().any(axis=1).sum()
    print(f"[abund] APOGEE: {len(out):,} stars ({n_any:,} with >=1 gated element)")
    return out


def _galah_table() -> pd.DataFrame:
    """Per-sobject_id gated abundances."""
    cols = ["sobject_id", "flag_sp"]
    for el in GALAH_ELEMENTS:
        cols += [f"{el}_fe", f"e_{el}_fe", f"flag_{el}_fe"]
    t = Table.read(GALAH_FITS)
    d = t[cols].to_pandas()
    d = d.drop_duplicates("sobject_id", keep="first")
    flag_sp_bad = d["flag_sp"].to_numpy(dtype=np.float64) != 0

    out = pd.DataFrame({"galah_sobject_id": d["sobject_id"].to_numpy(dtype="int64")})
    for el in GALAH_ELEMENTS:
        ok = (d[f"flag_{el}_fe"].to_numpy(dtype=np.float64) == 0) & (~flag_sp_bad)
        EL = el.upper()
        out[f"{EL}_FE_galah"] = _gate(d[f"{el}_fe"].to_numpy(), ok)
        out[f"{EL}_FE_galah_err"] = np.where(
            np.isfinite(out[f"{EL}_FE_galah"]), d[f"e_{el}_fe"].to_numpy(dtype=np.float64), np.nan)
    out["galah_sobject_id"] = out["galah_sobject_id"].astype("Int64")
    val_cols = [c for c in out.columns if c.endswith("_galah")]
    n_any = out[val_cols].notna().any(axis=1).sum()
    print(f"[abund] GALAH: {len(out):,} stars ({n_any:,} with >=1 gated element)")
    return out


# Multi-task target set (source-agnostic labels). Both-measured elements are the
# cross-calibrated APOGEE∪GALAH union; single-survey elements keep their survey scale.
BOTH_MEASURED = ["MG", "AL", "SI", "MN"]          # -> <EL>_FE  (union)
APOGEE_ONLY = {"C_FE": "C_FE_apogee", "N_FE": "N_FE_apogee",
               "CE_FE": "CE_FE_apogee", "ALPHA_M": "ALPHA_M_apogee"}
GALAH_ONLY = {"Y_FE": "Y_FE_galah", "BA_FE": "BA_FE_galah", "EU_FE": "EU_FE_galah",
              "CA_FE": "CA_FE_galah", "TI_FE": "TI_FE_galah", "NA_FE": "NA_FE_galah",
              "NI_FE": "NI_FE_galah", "CR_FE": "CR_FE_galah"}


def _merge_elements(df: pd.DataFrame) -> pd.DataFrame:
    """Add source-agnostic per-element target columns for the multi-task model.

    For both-measured elements, put GALAH on APOGEE's scale via a linear fit on the
    overlap (survey abundance zero-points differ), then union = APOGEE where present
    else calibrated-GALAH. Single-survey elements are copied under their plain name.
    """
    for EL in BOTH_MEASURED:
        a, ga = f"{EL}_FE_apogee", f"{EL}_FE_galah"
        va, vg = df[a].to_numpy(np.float64), df[ga].to_numpy(np.float64)
        both = np.isfinite(va) & np.isfinite(vg)
        if both.sum() >= 200:                      # calibrate GALAH -> APOGEE scale
            slope, intercept = np.polyfit(vg[both], va[both], 1)
        else:
            slope, intercept = 1.0, 0.0
        vg_cal = slope * vg + intercept
        union = np.where(np.isfinite(va), va, vg_cal)
        df[f"{EL}_FE"] = union
        df[f"{EL}_FE_err"] = np.where(np.isfinite(va), df[f"{a}_err"], df[f"{ga}_err"])
        df[f"{EL}_FE_src"] = np.where(np.isfinite(va), "apogee",
                                      np.where(np.isfinite(vg), "galah", None))
        print(f"    [merge] {EL}_FE: galah->apogee cal a={slope:.3f} b={intercept:+.3f}"
              f" (overlap {both.sum():,}); union {np.isfinite(union).sum():,}")
    for tgt, src in {**APOGEE_ONLY, **GALAH_ONLY}.items():
        df[tgt] = df[src]
        df[f"{tgt}_err"] = df[f"{src}_err"]
    return df


def build() -> pd.DataFrame:
    g = _master_id_maps()
    ap = _apogee_table()
    ga = _galah_table()

    # Join APOGEE by apogee_id, GALAH by sobject_id; both carry gaia from master.
    df = g.merge(ap, on="apogee_id", how="left")
    df = df.merge(ga, on="galah_sobject_id", how="left")
    df = _merge_elements(df)

    val_cols = [c for c in df.columns if c.endswith(("_apogee", "_galah"))
                and not c.endswith("_err")]
    has_any = df[val_cols].notna().any(axis=1)
    df = df[has_any].copy()

    # dwarf/giant meta bucket for stratified scatter.
    logg = df["logg"].to_numpy(dtype=np.float64)
    df["evol_class"] = np.where(np.isfinite(logg),
                                np.where(logg >= 3.5, "dwarf", "giant"), "unknown")

    # merged multi-task target columns (source-agnostic) + their errs/src flags
    merged_targets = [f"{EL}_FE" for EL in BOTH_MEASURED] + \
                     list(APOGEE_ONLY) + list(GALAH_ONLY)
    merged_cols = []
    for t in merged_targets:
        merged_cols += [t, f"{t}_err"]
        if f"{t}_src" in df.columns:
            merged_cols.append(f"{t}_src")

    keep = ["gaia_source_id", "teff", "logg", "evol_class"] + merged_cols + \
           [c for c in df.columns if c.endswith(("_apogee", "_galah")) or
            c.endswith(("_apogee_err", "_galah_err"))]
    df = df[keep].reset_index(drop=True)

    # Coverage report.
    print(f"[abund] merged -> {len(df):,} stars with >=1 abundance")
    for c in val_cols:
        print(f"    {c:20s}: {df[c].notna().sum():>7,}")
    # Cross-survey overlap on the shared elements.
    for EL in ["MG", "AL", "SI", "MN"]:
        a, b = f"{EL}_FE_apogee", f"{EL}_FE_galah"
        if a in df and b in df:
            both = (df[a].notna() & df[b].notna())
            if both.sum() > 20:
                r = np.corrcoef(df.loc[both, a], df.loc[both, b])[0, 1]
                print(f"    [{EL}] APOGEE∩GALAH n={both.sum():,} corr={r:.3f}")
    return df


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, default=OUT_PATH,
        help="output parquet (default overwrites abundance_dataset.parquet, which "
             "the downstream abundance_* fine-tune scripts read — pass an explicit "
             "path to write a new artifact instead)",
    )
    args = ap.parse_args()
    df = build()
    df.to_parquet(args.out, index=False)
    print(f"[abund] wrote {args.out}")


if __name__ == "__main__":
    main()
