"""
Build the multi-channel binaries_dataset.parquet per
`multimodal_alignment/prompts/agent_prompt_ages_binaries_dataset.md` §Binaries.

Each star carries 8 per-channel labels in {-1, 0, 1}:
    1 = detected as binary by that channel
    0 = monitored-and-not-detected (channel had real sensitivity for THIS star)
   -1 = not monitored (channel had no sensitivity → masked from loss)

Channels:
    channel_eclipsing_kepler   — Kirk+2016 KEBC
    channel_eclipsing_tess     — Prsa+2022 ∪ Kostov+2025 (vetted 10k = t3+t4)
    channel_sb1_apogee         — APOGEE Joker DR17 metadata.fits
    channel_sb2_apogee         — Kounkel+2021 APOGEE SB2
    channel_sb2_galah          — Traven+2020 GALAH SB2
    channel_sb2_lamost         — NOT IMPLEMENTED (Zhang+2022 China-VO unreachable);
                                  all values -1 for now
    channel_astrometric_gaia   — master's non_single_star, ruwe, aen_sig
    channel_wide_gaia          — El-Badry+2021 wide binaries (1.4 GB FITS)

`channel_photometric_excess` is DEFERRED to v2 — needs PARSEC/MIST isochrone fit.

Summary columns added:
    n_binary_detections   — count of channels with value 1
    n_channels_tested     — count of channels with value != -1
    operational_single    — boolean: n_binary_detections==0 AND n_channels_tested>=3
                             (spec's "do not use as training label" rule — eval only)

Orbital regression columns retained where available:
    apogee_K_med, apogee_K_err, apogee_P_med, apogee_logLR_robust  (Joker MAP)
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits, ascii as ascii_io

ROOT   = Path("/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labeled_datasets")
RAW    = ROOT / "raw_catalogs" / "binaries"
INTERM = ROOT / "crossmatched_intermediate"
INTERM.mkdir(parents=True, exist_ok=True)
MASTER_PATH = "/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"


def _read_fits(path: Path, hdu: int = 1) -> pd.DataFrame:
    # Use astropy Table.to_pandas — handles big/little-endian and bool columns
    # correctly. The raw byteswap path was mangling bool cols into ASCII chars.
    from astropy.table import Table
    return Table.read(path, hdu=hdu).to_pandas()


def _int64(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


# ============================================================ master bridge

def load_master() -> pd.DataFrame:
    """master rows + the bridge IDs + the booleans we need for completeness gates."""
    cols = ["gaia_source_id", "KID", "TIC", "apogee_id", "galah_sobject_id",
            "has_kepler", "has_tess", "has_apogee", "has_galah", "has_lamost",
            "apogee_snr", "galah_snr", "lamost_snr",
            "ruwe", "non_single_star", "astrometric_excess_noise"]
    m = pd.read_parquet(MASTER_PATH, columns=cols)
    m["gaia_source_id"]   = _int64(m["gaia_source_id"])
    m["KID"]              = _int64(m["KID"])
    m["TIC"]              = _int64(m["TIC"])
    m["galah_sobject_id"] = _int64(m["galah_sobject_id"])
    print(f"  master: {len(m):,} rows; unique gaia_source_id={m.gaia_source_id.nunique():,}")
    return m


# ============================================================ channel builders

def channel_eclipsing_kepler(master: pd.DataFrame) -> pd.Series:
    """Kirk+2016 KEBC. KIC-based.
        1: KIC in KEBC
        0: has_kepler == True AND KIC not in KEBC
       -1: otherwise (no Kepler LC)"""
    fp = RAW / "kirk_2016_kepler_eb.csv"
    # KEBC uses '##' for metadata comments and '#KIC,...' for the header line.
    with open(fp) as f:
        lines = f.readlines()
    header_idx = next(i for i, l in enumerate(lines)
                       if l.startswith("#") and not l.startswith("##"))
    cols = [c for c in lines[header_idx].lstrip("#").strip().rstrip(",").split(",") if c]
    kebc = pd.read_csv(fp, skiprows=header_idx + 1, names=cols, header=None,
                       usecols=range(len(cols)))
    kebc_ids = set(_int64(kebc["KIC"]).dropna().astype("int64").tolist())
    print(f"  KEBC KICs: {len(kebc_ids):,}")

    is_pos    = master["KID"].isin(kebc_ids).fillna(False)
    monitored = (master["has_kepler"] == True) | master["has_kepler"].astype(str).str.lower().eq("true")
    ch = pd.Series(-1, index=master.index, dtype="int64")
    ch[monitored] = 0
    ch[is_pos]    = 1
    return ch


def channel_eclipsing_tess(master: pd.DataFrame) -> pd.Series:
    """Prsa+2022 ∪ Kostov+2025 (vetted t3+t4). TIC-based.
        1: TIC in either catalog
        0: has_tess AND not in either
       -1: otherwise"""
    prsa = pd.read_csv(RAW / "prsa_2022_tess_eb.csv")
    prsa_tics = set(_int64(prsa["tess_id"]).dropna().astype("int64").tolist())

    kostov_t3 = ascii_io.read(str(RAW / "kostov_2025_new_ebs.txt"), format="mrt").to_pandas()
    kostov_t4 = ascii_io.read(str(RAW / "kostov_2025_known_ebs.txt"), format="mrt").to_pandas()
    kostov_tics = (set(_int64(kostov_t3["TIC"]).dropna().astype("int64").tolist()) |
                   set(_int64(kostov_t4["TIC"]).dropna().astype("int64").tolist()))
    print(f"  Prsa TICs: {len(prsa_tics):,}  Kostov TICs: {len(kostov_tics):,}  "
          f"union: {len(prsa_tics | kostov_tics):,}")

    pos = prsa_tics | kostov_tics
    is_pos = master["TIC"].isin(pos).fillna(False)
    monitored = (master["has_tess"] == True) | master["has_tess"].astype(str).str.lower().eq("true")
    ch = pd.Series(-1, index=master.index, dtype="int64")
    ch[monitored] = 0
    ch[is_pos]    = 1
    return ch


def channel_sb1_apogee(master: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """APOGEE Joker DR17 metadata.fits. APOGEE_ID-based.
        1: unimodal orbit AND MAP_K well-measured (MAP_K_err/MAP_K < 0.3)
           AND constant_ln_likelihood - max_unmarginalized_ln_likelihood < 0
        0: in metadata AND robust_constant_ln_likelihood - max_unmarginalized > 0
           AND n_visits >= 5 AND baseline > 100 days
       -1: not in metadata, or n_visits<5, or baseline<=100d

    Returns (channel, orbital_regression_frame).
    """
    joker = _read_fits(RAW / "apogee_joker_dr17_metadata.fits")
    # Decode byte-string APOGEE_ID.
    joker["APOGEE_ID"] = joker["APOGEE_ID"].astype(str).str.strip()
    master_id = master["apogee_id"].astype(str).str.strip()
    j_by_id = joker.set_index("APOGEE_ID")

    # Reindex Joker to master rows (NaN where star not in Joker).
    j = j_by_id.reindex(master_id.values).reset_index(drop=True)
    j.index = master.index

    n_visits = pd.to_numeric(j["n_visits"], errors="coerce")
    baseline = pd.to_numeric(j["baseline"], errors="coerce")
    rcll  = pd.to_numeric(j["robust_constant_ln_likelihood"], errors="coerce")
    umax  = pd.to_numeric(j["max_unmarginalized_ln_likelihood"], errors="coerce")
    # Price-Whelan convention: Robust_logLR = ln L_orbital − ln L_constant.
    # > 0 ⇒ orbital model preferred (binary); < 0 ⇒ constant preferred (single).
    robust_logLR = umax - rcll
    # `unimodal` may arrive as numpy bool, int 0/1, or ASCII char-code (84='T').
    u = pd.to_numeric(j["unimodal"], errors="coerce")
    unimodal = (u == 1) | (u == 84)
    K     = pd.to_numeric(j["MAP_K"],     errors="coerce")
    K_err = pd.to_numeric(j["MAP_K_err"], errors="coerce")

    in_joker = j["n_visits"].notna()
    completeness = in_joker & (n_visits >= 5) & (baseline > 100)

    is_pos = completeness & unimodal & (K > 0) & (K_err / K.replace(0, np.nan) < 0.3) & (robust_logLR > 0)
    is_neg = completeness & (robust_logLR < 0) & ~is_pos

    ch = pd.Series(-1, index=master.index, dtype="int64")
    ch[is_neg] = 0
    ch[is_pos] = 1

    # Orbital regression frame for the positive subset.
    orb = pd.DataFrame({
        "apogee_K_med":   K.values,
        "apogee_K_err":   K_err.values,
        "apogee_P_med":   pd.to_numeric(j["MAP_P"],     errors="coerce").values,
        "apogee_P_err":   pd.to_numeric(j["MAP_P_err"], errors="coerce").values,
        "apogee_e_med":   pd.to_numeric(j["MAP_e"],     errors="coerce").values,
        "apogee_logLR_robust": robust_logLR.values,
        "apogee_n_visits": n_visits.values,
        "apogee_baseline": baseline.values,
    })
    return ch, orb


def channel_sb2_apogee(master: pd.DataFrame) -> pd.Series:
    """Kounkel+2021 APOGEE SB2. APOGEE_ID-based.
        1: APOGEE_ID in Kounkel table1
        0: has_apogee AND not in Kounkel (cannot check MULTIPLE_SUSPECT here —
           master doesn't carry STARFLAG; we approximate by has_apogee + snr > 30)
       -1: otherwise"""
    kounkel = _read_fits(RAW / "kounkel_2021_apogee_sb2.fits", hdu=1)
    sb2_ids = set(kounkel["ID"].astype(str).str.strip().tolist())
    print(f"  Kounkel SB2 stars: {len(sb2_ids):,}")

    master_id = master["apogee_id"].astype(str).str.strip()
    is_pos    = master_id.isin(sb2_ids) & master["apogee_id"].notna()
    monitored = master["apogee_id"].notna() & (master["apogee_snr"].fillna(0) > 30)
    ch = pd.Series(-1, index=master.index, dtype="int64")
    ch[monitored] = 0
    ch[is_pos]    = 1
    return ch


def channel_sb2_galah(master: pd.DataFrame) -> pd.Series:
    """Traven+2020 GALAH SB2. spectID == master.galah_sobject_id.
        1: galah_sobject_id in Traven
        0: galah_sobject_id present (has_galah, flag_sp surrogate via galah_snr)
           AND not in Traven
       -1: otherwise"""
    traven = _read_fits(RAW / "traven_2020_galah_sb2.fits", hdu=1)
    sb2_ids = set(_int64(traven["spectID"]).dropna().astype("int64").tolist())
    print(f"  Traven SB2 stars: {len(sb2_ids):,}")

    is_pos    = master["galah_sobject_id"].isin(sb2_ids).fillna(False)
    monitored = master["galah_sobject_id"].notna() & (master["galah_snr"].fillna(0) > 20)
    ch = pd.Series(-1, index=master.index, dtype="int64")
    ch[monitored] = 0
    ch[is_pos]    = 1
    return ch


def channel_sb2_lamost(master: pd.DataFrame) -> pd.Series:
    """NOT IMPLEMENTED — Zhang+2022 China-VO server unreachable; Li+2021 no
    public data product found. All values -1."""
    return pd.Series(-1, index=master.index, dtype="int64")


def channel_astrometric_gaia(master: pd.DataFrame) -> pd.Series:
    """Gaia DR3 NSS + RUWE/AEN gates.
        1: non_single_star > 0
        0: ruwe < 1.4 AND non_single_star == 0 AND aen < ~typical
       -1: bad astrometry or missing"""
    nss  = pd.to_numeric(master["non_single_star"], errors="coerce").fillna(0).astype(int)
    ruwe = pd.to_numeric(master["ruwe"], errors="coerce")
    aen  = pd.to_numeric(master["astrometric_excess_noise"], errors="coerce")

    is_pos   = nss > 0
    has_astr = ruwe.notna() & aen.notna()
    is_neg   = has_astr & (nss == 0) & (ruwe < 1.4) & (aen < 1.0)   # aen scaled in mas
    ch = pd.Series(-1, index=master.index, dtype="int64")
    ch[is_neg] = 0
    ch[is_pos] = 1
    return ch


def channel_wide_gaia(master: pd.DataFrame) -> pd.Series:
    """El-Badry+2021 wide binaries. Each row is a pair, with two source_ids
    (source_id1, source_id2). A star is a positive if it appears as either
    component. Negative is the rest (catalog is complete in its regime)."""
    fp = RAW / "el_badry_2021_wide_binaries.fits.gz"
    print(f"  loading El-Badry FITS ({fp.stat().st_size/1e9:.2f} GB) ...", flush=True)
    with fits.open(fp, memmap=True) as hdul:
        cols = [c.name for c in hdul[1].columns]
        # Need only the two source_id columns to keep memory low.
        id_cols = [c for c in cols if "source_id" in c.lower()]
        print(f"  El-Badry id columns: {id_cols}")
        sub = pd.DataFrame({c: np.asarray(hdul[1].data[c]) for c in id_cols})

    components = set()
    for c in id_cols:
        components |= set(sub[c].astype("int64").tolist())
    print(f"  El-Badry distinct components: {len(components):,}")

    is_pos = master["gaia_source_id"].isin(components).fillna(False)
    ch = pd.Series(0, index=master.index, dtype="int64")
    ch[is_pos] = 1
    return ch


def channel_photometric_excess(master: pd.DataFrame) -> pd.Series:
    """DEFERRED — requires PARSEC/MIST isochrone fit. All -1 in v1."""
    return pd.Series(-1, index=master.index, dtype="int64")


# ============================================================ main

def main():
    print(f"\n{'='*72}\nBUILD binaries_dataset.parquet (multi-channel)\n{'='*72}")
    master = load_master()

    channels = {}
    print("\n[channel_eclipsing_kepler]");   channels["eclipsing_kepler"]   = channel_eclipsing_kepler(master)
    print("\n[channel_eclipsing_tess]");     channels["eclipsing_tess"]     = channel_eclipsing_tess(master)
    print("\n[channel_sb1_apogee]")
    channels["sb1_apogee"], orb = channel_sb1_apogee(master)
    print("\n[channel_sb2_apogee]");         channels["sb2_apogee"]         = channel_sb2_apogee(master)
    print("\n[channel_sb2_galah]");          channels["sb2_galah"]          = channel_sb2_galah(master)
    print("\n[channel_sb2_lamost]");         channels["sb2_lamost"]         = channel_sb2_lamost(master)
    print("\n[channel_astrometric_gaia]");   channels["astrometric_gaia"]   = channel_astrometric_gaia(master)
    print("\n[channel_wide_gaia]");          channels["wide_gaia"]          = channel_wide_gaia(master)
    print("\n[channel_photometric_excess]"); channels["photometric_excess"] = channel_photometric_excess(master)

    out = master[["gaia_source_id", "KID", "TIC", "apogee_id", "galah_sobject_id"]].copy()
    for k, v in channels.items():
        out[f"channel_{k}"] = v.values

    # Orbital regression frame (APOGEE Joker MAP solutions).
    for c in orb.columns:
        out[c] = orb[c].values

    # Derived summary columns (eval-time use, per spec).
    chan_cols = [f"channel_{k}" for k in channels.keys()]
    chan_arr  = out[chan_cols].to_numpy(dtype=np.int8)
    out["n_binary_detections"] = (chan_arr == 1).sum(axis=1)
    out["n_channels_tested"]   = (chan_arr != -1).sum(axis=1)
    out["operational_single"]  = ((out["n_binary_detections"] == 0)
                                  & (out["n_channels_tested"] >= 3)).astype(int)

    # Save full + per-channel intermediates.
    target = ROOT / "binaries_dataset.parquet"
    out.to_parquet(target, index=False)

    # Per-channel intermediates (small tables): just gaia_source_id + channel.
    for k in channels.keys():
        sub = out[["gaia_source_id", f"channel_{k}"]].copy()
        sub = sub[sub[f"channel_{k}"] != -1]
        sub.to_parquet(INTERM / f"binaries_{k}.parquet", index=False)

    # Reporting.
    n = len(out)
    print(f"\n{'='*72}\nbinaries_dataset.parquet  ->  {target}\n{'='*72}")
    print(f"  total stars: {n:,}")
    print("\n  per-channel breakdown:")
    print(f"  {'channel':<24s}  {'+1 (pos)':>10s}  {'0 (neg)':>10s}  {'-1 (untested)':>14s}  pos_rate")
    for k in channels.keys():
        c = out[f"channel_{k}"]
        np1  = int((c == 1).sum())
        nn0  = int((c == 0).sum())
        nm1  = int((c == -1).sum())
        tested = np1 + nn0
        rate = (np1 / tested) if tested > 0 else 0
        print(f"  {k:<24s}  {np1:>10,}  {nn0:>10,}  {nm1:>14,}  {rate*100:>7.2f}%")

    print(f"\n  operational_single (n_det==0 ∧ n_tested>=3): "
          f"{int(out.operational_single.sum()):,}")
    print(f"  n_binary_detections distribution:")
    for k, v in out.n_binary_detections.value_counts().sort_index().items():
        print(f"    {int(k)}: {v:>10,}")
    print(f"  n_channels_tested distribution:")
    for k, v in out.n_channels_tested.value_counts().sort_index().items():
        print(f"    {int(k)}: {v:>10,}")


if __name__ == "__main__":
    main()
