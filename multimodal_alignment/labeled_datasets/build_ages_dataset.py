"""
Build the wide-schema ages_dataset.parquet from all raw_catalogs/ages/ inputs.

Output schema (per spec `agent_prompt_ages_binaries_dataset.md`):
  gaia_source_id (Int64)                            # Gaia DR3
  KID, TIC (Int64 nullable)                          # bridges retained for debugging
  # one pair per catalog:
  age_<cat>          (Gyr, float64)
  age_err_<cat>      (Gyr, float64)
  # cluster derivations:
  age_chronoflow_cluster, age_err_chronoflow_cluster
  age_hunt2023_cluster,   age_err_hunt2023_cluster
  is_cluster_member,      cluster_id, cluster_age_source
  has_rotation_period, rotation_period, rotation_period_source
  # consensus arbitration:
  age_consensus, age_consensus_err, age_consensus_source
  n_age_methods

Per-catalog intermediates are saved to crossmatched_intermediate/ages_<cat>.parquet
before the final concat.

Priority order for `age_consensus` (per spec §"Ages dataset construction"):
  1. APOKASC-3 / Aguirre Borsen-Koch+2026 (astero, ~10% precision)
  2. ChronoFlow cluster rotator -> canonical cluster age
  3. Hunt+2023 cluster membership -> canonical cluster age
  4. Xiang & Rix 2022 (subgiants, ~7% precision)
  5. GALAH DR4 native age (flag_sp == 0)
  6. StarHorse v2 (age sigma < 20% requirement)
  7. Gyro field: Godoy-Rivera / Claytor / Kounkel+22
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT       = Path("/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labeled_datasets")
RAW        = ROOT / "raw_catalogs" / "ages"
INTERM     = ROOT / "crossmatched_intermediate"
INTERM.mkdir(parents=True, exist_ok=True)
MASTER_PATH = "/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"
CLUSTER_AGES = ROOT / "cluster_ages_canonical.csv"

# Catalog priority order for the `age_consensus` arbitration.
# Bouma+2024 and Angus+2023 are field-gyro catalogs added 2026-05-25 from
# /home/ilay.kamai/work/lightPred/tables/ages_dataset_gyro.csv. They
# replace Claytor+2024 (only ~800 reliable stars, Prot-only with no
# independent age-error, dropped on user instruction).
#
# Priority placement: bouma_2024 and angus_2023 land BETWEEN cluster ages
# and the broad-coverage isochrone catalogs. Reasoning — field gyro from
# Kepler-rotation catalogs has ~10-15% precision in the well-spun regime,
# which beats isochrone for MS field stars below ~5 Gyr; cluster ages still
# win at <1 Gyr where they have LDB+isochrone-pinned anchors. Bouma >
# Angus because Bouma+2024 is the more recently-vetted catalog with
# explicit gyro/Li consistency flags.
PRIORITY_ORDER = [
    "apokasc3", "abk2026",
    "chronoflow_cluster", "hunt2023_cluster",
    "bouma_2024", "gyrointerp_mcq14", "gyrointerp_tars", "angus_2023",
    "xiang_rix_2022", "galah_dr4",
    "starhorse_v2",
    "godoy_rivera_2025", "kounkel_2022",
]

GYRO_CSV_PATH = "/home/ilay.kamai/work/lightPred/tables/ages_dataset_gyro.csv"
# 2026-06-02: dedicated gyro-interp (Bouma+ tool) run on the McQuillan+2014 Q14
# Kepler rotation sample — 28,759 stars / 26,867 valid ages. Added as its own
# catalog because the curated GYRO_CSV's `bouma24` ref is the small published
# Bouma+2024 catalog (4.5k, mostly TESS → only ~400 survive the >=2-modality
# master cut), whereas this all-Kepler table reaches ~9.6k stars in master.
# Placed ABOVE angus_2023 in PRIORITY_ORDER (user decision): gyro-interp ships
# proper asymmetric posteriors, so it wins the ~6.3k stars both cover.
GYROINTERP_CSV_PATH = "/home/ilay.kamai/work/lightPred/tables/gyrointerp_mcQ14_4.csv"

# 2026-06-03: gyro-interp (Bouma+ tool) run on the TARS TESS short-period
# rotators that fall in the >=2-modality master (96,397 stars, 3800<=Teff<=6200,
# P>0). The whole point is a GENUINELY YOUNG age catalog: 47,589 (49%) come in
# under 1 Gyr, vs the field-gyro catalogs that are ~87% older than 1 Gyr.
# `dr3_source_id` in this CSV IS the master gaia_source_id (no KID/TIC bridge).
# Ships proper asymmetric Myr posteriors + the adopted TESS Prot, so it sits
# just below gyrointerp_mcq14 (Kepler) in PRIORITY_ORDER and feeds the rotation
# fallback chain after the Kepler-based sources.
GYROINTERP_TARS_CSV_PATH = ROOT / "gyrointerp_tars.csv"


# ---------------------------------------------------------------- master bridge

def load_master_bridge() -> pd.DataFrame:
    """Master gaia_source_id + KID + TIC + apogee_id + sobject_id + lamost_obsid
    for cross-survey bridges."""
    m = pd.read_parquet(MASTER_PATH, columns=[
        "gaia_source_id", "KID", "TIC", "apogee_id",
        "galah_sobject_id", "lamost_obsid"])
    m["gaia_source_id"] = pd.to_numeric(m["gaia_source_id"], errors="coerce").astype("Int64")
    m["KID"]            = pd.to_numeric(m["KID"], errors="coerce").astype("Int64")
    m["TIC"]            = pd.to_numeric(m["TIC"], errors="coerce").astype("Int64")
    print(f"  master: {len(m)} rows; unique gaia_source_id = {m.gaia_source_id.nunique()}")
    print(f"    with KID: {m.KID.notna().sum()},  TIC: {m.TIC.notna().sum()}")
    return m


def kic_to_gaia(kids: pd.Series, master: pd.DataFrame) -> pd.Series:
    """Map a Series of KIDs to gaia_source_id via the master parquet.

    Returns nullable Int64. A plain ``.map`` would upcast the result to float64
    whenever a KID is missing (NaN forces the column float) — but Gaia DR3
    source_ids are 19-digit integers that exceed float64's 2^53 exact range, so
    that path silently corrupts the low digits and mis-joins downstream. We map
    through python ints + pd.NA (object dtype) then cast back to Int64 to keep
    every digit intact.
    """
    bridge = master.dropna(subset=["KID", "gaia_source_id"]).drop_duplicates("KID")
    d = dict(zip(bridge["KID"].astype("int64"),
                 bridge["gaia_source_id"].astype("int64")))
    return kids.map(lambda k: d.get(k, pd.NA)).astype("Int64")


def tic_to_gaia(tics: pd.Series, master: pd.DataFrame) -> pd.Series:
    bridge = master.dropna(subset=["TIC", "gaia_source_id"]).drop_duplicates("TIC")
    return tics.map(dict(zip(bridge["TIC"], bridge["gaia_source_id"])))


def _int64(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop duplicate gaia_source_id (keep first), save intermediate, return."""
    if df.empty or "gaia_source_id" not in df.columns:
        print(f"  -> ages_{name}: EMPTY (skipped)")
        return pd.DataFrame()
    df = df[df["gaia_source_id"].notna()].copy()
    df = df.drop_duplicates("gaia_source_id", keep="first").reset_index(drop=True)
    out = INTERM / f"ages_{name}.parquet"
    df.to_parquet(out, index=False)
    print(f"  -> {out.name}: {len(df)} unique stars")
    return df


# ---------------------------------------------------------------- per-catalog

def load_apokasc3(master: pd.DataFrame) -> pd.DataFrame:
    """APOKASC-3 Pinsonneault+2025. HDU1 (table4) has KIC, GaiaDR3, AgeCat
    (RGB/RC categorical), AgeRGB ± E_AgeRGB/e_AgeRGB, AgeRC ± E_AgeRC/e_AgeRC."""
    print("\n[apokasc3]")
    fp = RAW / "apokasc3.fits"
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()

    with fits.open(fp, memmap=True) as hdul:
        t = pd.DataFrame(np.asarray(hdul[1].data).byteswap().view(
            np.asarray(hdul[1].data).dtype.newbyteorder()))

    # GaiaDR3 is stored as bytes/str; coerce.
    gid = _int64(t["GaiaDR3"])
    # Fall back via KIC if no GaiaDR3.
    gid_kic = kic_to_gaia(_int64(t["KIC"]), master)
    gid = gid.where(gid.notna(), gid_kic)

    age_cat = t.get("AgeCat", pd.Series(["?"]*len(t)))
    # AgeCat values: usually "RGB" / "RC" or numeric codes. Try both.
    cat_str = age_cat.astype(str).str.upper().str.strip()
    is_rc = cat_str.str.startswith("RC")
    age   = np.where(is_rc, t["AgeRC"], t["AgeRGB"])
    e_up  = np.where(is_rc, t["E_AgeRC"], t["E_AgeRGB"])
    e_dn  = np.where(is_rc, t["e_AgeRC"], t["e_AgeRGB"])
    age_err = 0.5 * (np.abs(e_up) + np.abs(e_dn))

    df = pd.DataFrame({
        "gaia_source_id":     gid,
        "KID":                _int64(t["KIC"]),
        "age_apokasc3":       age.astype(float),
        "age_err_apokasc3":   age_err.astype(float),
        "evol_state_apokasc3": cat_str,
    })
    df = df[df["age_apokasc3"].notna() & (df["age_apokasc3"] > 0)]
    return _save(df, "apokasc3")


def load_xiang_rix_2022(master: pd.DataFrame) -> pd.DataFrame:
    """Vizier J/other/Nat/603.599 publishes only `Id` (row index) + a
    placeholder string for the Gaia DR3 source_id — the actual source_id is
    stored as a URL link that Vizier strips. We cross-match by RA/Dec to
    the master (which has Gaia DR3 RA/Dec from EDR3) instead.
    """
    print("\n[xiang_rix_2022]")
    fp = RAW / "xiang_rix_2022.fits"
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    with fits.open(fp, memmap=True) as hdul:
        d = np.asarray(hdul[1].data)
        t = pd.DataFrame(d.byteswap().view(d.dtype.newbyteorder()))

    # Coordinate-based crossmatch via astropy.SkyCoord (master has ra/dec)
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    m = pd.read_parquet(MASTER_PATH, columns=["gaia_source_id", "ra", "dec"])
    m = m.dropna(subset=["ra", "dec"]).drop_duplicates("gaia_source_id")
    cat = SkyCoord(t["RAJ2000"].values * u.deg, t["DEJ2000"].values * u.deg)
    mas = SkyCoord(m["ra"].values  * u.deg, m["dec"].values  * u.deg)
    idx, sep, _ = cat.match_to_catalog_sky(mas)
    matched = sep.arcsec < 1.0   # 1" radius
    gid = pd.Series([pd.NA] * len(t), dtype="Int64")
    gid.loc[matched] = m["gaia_source_id"].values[idx[matched]]
    n_match = int(matched.sum())
    print(f"  RA/Dec match -> {n_match} / {len(t)} stars within 1 arcsec of master")

    df = pd.DataFrame({
        "gaia_source_id":          gid,
        "age_xiang_rix_2022":      t["Age"].astype(float),
        "age_err_xiang_rix_2022":  t["e_Age"].astype(float),
    })
    df = df[df["age_xiang_rix_2022"].notna() & (df["age_xiang_rix_2022"] > 0)]
    return _save(df, "xiang_rix_2022")


def load_kounkel_2022(master: pd.DataFrame) -> pd.DataFrame:
    """Kounkel+2022 Untangling IV — `logAge` (log10 years), no error column."""
    print("\n[kounkel_2022]")
    fp = RAW / "kounkel_2022.fits"
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    with fits.open(fp, memmap=True) as hdul:
        d = np.asarray(hdul[1].data)
        t = pd.DataFrame(d.byteswap().view(d.dtype.newbyteorder()))
    age_gyr = 10.0 ** t["logAge"].astype(float) / 1e9
    df = pd.DataFrame({
        "gaia_source_id":      _int64(t["Gaia"]),
        "age_kounkel_2022":    age_gyr,
        "age_err_kounkel_2022": np.full(len(t), np.nan),
    })
    df = df[df["age_kounkel_2022"].notna() & (df["age_kounkel_2022"] > 0)]
    return _save(df, "kounkel_2022")


def load_hunt2023_cluster_ages(master: pd.DataFrame,
                                cluster_ages: pd.DataFrame) -> pd.DataFrame:
    """Hunt & Reffert 2023 members joined to cluster_ages_canonical.csv.
    Member rows: GaiaDR3 + Name (cluster) + Prob (membership). Filter Prob > 0.7."""
    print("\n[hunt2023_cluster]")
    fp = RAW / "hunt_reffert_2023.fits"
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    with fits.open(fp, memmap=True) as hdul:
        members = pd.DataFrame(np.asarray(hdul[2].data).byteswap().view(
            np.asarray(hdul[2].data).dtype.newbyteorder()))

    # Hunt cluster name is encoded e.g. 'NGC_2516' -> normalize to chronoflow form.
    name_raw = members["Name"].astype(str)
    name_norm = name_raw.str.replace("_", "").str.replace(" ", "")

    # Build a cluster-name -> (age_gyr, err_gyr) lookup, trying multiple keys.
    # Normalize the same way `name_norm` above does (strip both `_` and ` `,
    # lower-case) so Hunt-style underscored names like `HSC_2907` match.
    lookup = {}
    for _, row in cluster_ages.iterrows():
        keys = {row["cluster_name"], row["chronoflow_name"]}
        keys |= {row["cluster_name"].split("(")[0].strip()}
        for k in keys:
            if isinstance(k, str) and k:
                key = k.replace("_", "").replace(" ", "").lower()
                lookup[key] = (row["age_myr"] / 1000.0,
                               (row["age_err_myr"] or 0) / 1000.0)

    age_gyr  = name_norm.str.lower().map(lambda k: lookup.get(k, (np.nan, np.nan))[0])
    age_err  = name_norm.str.lower().map(lambda k: lookup.get(k, (np.nan, np.nan))[1])

    df = pd.DataFrame({
        "gaia_source_id":              _int64(members["GaiaDR3"]),
        "age_hunt2023_cluster":         age_gyr.astype(float),
        "age_err_hunt2023_cluster":     age_err.astype(float),
        "hunt2023_cluster_name":        name_raw.values,
        "hunt2023_membership_prob":     members["Prob"].astype(float),
    })
    df = df[df["age_hunt2023_cluster"].notna() & (df["hunt2023_membership_prob"] > 0.7)]
    return _save(df, "hunt2023_cluster")


def load_chronoflow_cluster(master: pd.DataFrame,
                            cluster_ages: pd.DataFrame) -> pd.DataFrame:
    """ChronoFlow rotators carry `fiducial_age_Myr` per cluster already; we
    OVERRIDE with cluster_ages_canonical where the cluster appears there
    (spec policy: spec_curated > VanLane fallback). Otherwise fall back to
    the file's fiducial age. Also keeps Prot for `rotation_period`."""
    print("\n[chronoflow_cluster]")
    fp = RAW / "chronoflow_rotators.csv"
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    cf = pd.read_csv(fp)

    cluster_lookup = {}
    for _, row in cluster_ages.iterrows():
        keys = {row["cluster_name"], row["chronoflow_name"]}
        for k in keys:
            if isinstance(k, str) and k:
                cluster_lookup[k.lower()] = (row["age_myr"], row["age_err_myr"])

    def _age_pair(cname):
        v = cluster_lookup.get(str(cname).lower())
        return v if v is not None else (np.nan, np.nan)

    pairs = cf["cluster"].apply(_age_pair)
    age_canonical = pairs.apply(lambda p: p[0])
    err_canonical = pairs.apply(lambda p: p[1])

    # fall back to ChronoFlow file's `fiducial_age_Myr` (= Van-Lane Table 1)
    age_myr = age_canonical.where(age_canonical.notna(), cf["fiducial_age_Myr"])
    # 15% relative error fallback if canonical didn't supply one
    err_myr = err_canonical.where(err_canonical.notna(), 0.15 * age_myr)

    df = pd.DataFrame({
        "gaia_source_id":            _int64(cf["GaiaDR3_ID"]),
        "age_chronoflow_cluster":     (age_myr / 1000.0).astype(float),
        "age_err_chronoflow_cluster": (err_myr / 1000.0).astype(float),
        "chronoflow_cluster_name":    cf["cluster"].values,
        "chronoflow_membership_prob": cf["mem_prob_hdbscan"].astype(float),
        "chronoflow_prot":            cf["Prot"].astype(float),
    })
    df = df[df["age_chronoflow_cluster"].notna()]
    return _save(df, "chronoflow_cluster")


def load_starhorse_v2(master: pd.DataFrame) -> pd.DataFrame:
    """Concatenate StarHorse v2 across all 8 spectroscopic-survey files.
    Use percentile 50 as central, (p84 - p16)/2 as 1σ-equivalent.
    Spec filter: age sigma < 20%. Drop AGEFLAG > 0."""
    print("\n[starhorse_v2]")
    files = sorted(RAW.glob("*_StarHorse_v2.fits"))
    if not files:
        warnings.warn("no StarHorse v2 FITS files found")
        return pd.DataFrame()
    frames = []
    for fp in files:
        try:
            with fits.open(fp, memmap=True) as hdul:
                d = np.asarray(hdul[1].data)
                t = pd.DataFrame(d.byteswap().view(d.dtype.newbyteorder()))
            tag = fp.stem.replace("_EDR3_StarHorse_v2", "").replace("_StarHorse_v2", "")
            print(f"    {fp.name}: {len(t):,} rows ({tag})")
            age50 = t["age50"].astype(float)
            err   = 0.5 * (t["age84"].astype(float) - t["age16"].astype(float))
            # AGEFLAG is a categorical string ('NOAGE', 'MSTO', 'SGB', ...).
            # Spec: filter to subgiants/MSTO; require relative age σ < 20%.
            flag = t["StarHorse_AGEFLAG"].astype(str)
            ok = flag.isin(["MSTO", "SGB"]) & (age50 > 0) & age50.notna()
            rel_err = err / age50.replace(0, np.nan)
            ok &= (rel_err < 0.20)
            f = pd.DataFrame({
                "gaia_source_id":         _int64(t["DR3_source_id"][ok]),
                "age_starhorse_v2":        age50.values[ok],
                "age_err_starhorse_v2":    err.values[ok],
                "starhorse_v2_survey":     tag,
            })
            frames.append(f)
        except Exception as e:
            print(f"    !! {fp.name} FAILED: {type(e).__name__}: {e}")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return _save(df, "starhorse_v2")


def load_galah_dr4(master: pd.DataFrame) -> pd.DataFrame:
    """GALAH DR4 native age. Filter flag_sp == 0. No per-star age uncertainty
    column (DR4 omits it). age_err NaN."""
    print("\n[galah_dr4]")
    fp = RAW / "galah_dr4_allstar.fits"
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    with fits.open(fp, memmap=True) as hdul:
        d = hdul[1].data
        gid  = np.asarray(d["gaiadr3_source_id"], dtype="int64")
        age  = np.asarray(d["age"], dtype="float64")
        flag = np.asarray(d["flag_sp"], dtype="int64")
    ok = (flag == 0) & np.isfinite(age) & (age > 0) & (gid > 0)
    df = pd.DataFrame({
        "gaia_source_id":  pd.array(gid[ok], dtype="Int64"),
        "age_galah_dr4":    age[ok],
        "age_err_galah_dr4": np.full(int(ok.sum()), np.nan),
    })
    return _save(df, "galah_dr4")


# NOTE: Claytor+2024 loader removed 2026-05-25. The catalog ships Prot only
# (gyro-derived age inferred from Prot+color), no independent calibration —
# error bars from Claytor's MRT are E_age/e_age (asymmetric), but the gyro
# regression used to derive `age` from `prot` was the dominant systematic
# (per user assessment). Replaced by Bouma+2024 which has explicit
# gyro/Li-consistency flags and uses the more recent Kepler rotation set.


def _load_gyro_csv() -> pd.DataFrame:
    """One-shot reader for the user-curated gyro catalog at GYRO_CSV_PATH.

    Returns the raw CSV; per-catalog loaders filter by ``age_ref``.
    """
    df = pd.read_csv(GYRO_CSV_PATH)
    return df


def load_bouma_2024(master: pd.DataFrame, gyro: pd.DataFrame) -> pd.DataFrame:
    """Bouma+2024 field gyro (TESS+Kepler). All rows ship dr3_source_id
    natively — no KID bridge needed."""
    print("\n[bouma_2024]")
    sub = gyro[gyro["age_ref"] == "bouma24"].copy()
    if sub.empty:
        warnings.warn("bouma_2024 rows missing from gyro CSV")
        return pd.DataFrame()
    gid = pd.to_numeric(sub["dr3_source_id"], errors="coerce").astype("Int64")
    age = pd.to_numeric(sub["final_age"], errors="coerce")
    err = pd.to_numeric(sub["age_error"], errors="coerce")
    prot = pd.to_numeric(sub["Prot"], errors="coerce")
    df = pd.DataFrame({
        "gaia_source_id":        gid,
        "age_bouma_2024":         age.astype(float),
        "age_err_bouma_2024":     err.astype(float),
        "bouma_prot":             prot.astype(float),
        "bouma_flag_gyro_quality": pd.to_numeric(sub.get("flag_gyro_quality"),
                                                  errors="coerce").astype(float),
    })
    df = df[df["age_bouma_2024"].notna() & (df["age_bouma_2024"] > 0)]
    return _save(df, "bouma_2024")


def load_angus_2023(master: pd.DataFrame, gyro: pd.DataFrame) -> pd.DataFrame:
    """Angus+2023 Kepler field gyro. Rows ship KID but no dr3_source_id —
    bridge KID -> gaia_source_id via the master parquet (kepler modality)."""
    print("\n[angus_2023]")
    sub = gyro[gyro["age_ref"] == "angus23"].copy()
    if sub.empty:
        warnings.warn("angus_2023 rows missing from gyro CSV")
        return pd.DataFrame()
    kid = _int64(sub["KID"])
    gid = kic_to_gaia(kid, master)
    age = pd.to_numeric(sub["final_age"], errors="coerce")
    err = pd.to_numeric(sub["age_error"], errors="coerce")
    prot = pd.to_numeric(sub["Prot"], errors="coerce")
    df = pd.DataFrame({
        "gaia_source_id":        gid,
        "KID":                    kid,
        "age_angus_2023":         age.astype(float),
        "age_err_angus_2023":     err.astype(float),
        "angus_prot":             prot.astype(float),
    })
    df = df[df["age_angus_2023"].notna() & (df["age_angus_2023"] > 0)]
    # KID→Gaia miss rate report — these stars drop out of the merge.
    n_total = len(df)
    df = df[df["gaia_source_id"].notna()]
    n_kept = len(df)
    if n_total != n_kept:
        print(f"  KID→Gaia bridge dropped {n_total - n_kept}/{n_total} stars "
              f"(KID not in master)")
    return _save(df, "angus_2023")


def load_gyrointerp_mcq14(master: pd.DataFrame) -> pd.DataFrame:
    """User's own gyro-interp (Bouma+ tool) run on the McQuillan+2014 Q14 Kepler
    rotation sample. CSV cols: KID, age, e_age_up, e_age_low — ages in **Myr**,
    valid only 0.05–5 Gyr (the tool's calibration ceiling). Bridge KID ->
    gaia_source_id via the master parquet (kepler modality). No Prot column in
    this file → no rotation_period contribution.

    Placed ABOVE angus_2023 in PRIORITY_ORDER: gyro-interp ships proper
    asymmetric posteriors, so it wins the ~6.3k stars both cover.
    """
    print("\n[gyrointerp_mcq14]")
    fp = Path(GYROINTERP_CSV_PATH)
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    sub = pd.read_csv(fp)
    kid = _int64(sub["KID"])
    gid = kic_to_gaia(kid, master)
    # Myr -> Gyr; symmetric err = 0.5*(|e_up| + |e_low|)
    age = pd.to_numeric(sub["age"], errors="coerce") / 1000.0
    e_up = pd.to_numeric(sub["e_age_up"], errors="coerce").abs()
    e_low = pd.to_numeric(sub["e_age_low"], errors="coerce").abs()
    err = (0.5 * (e_up + e_low)) / 1000.0
    df = pd.DataFrame({
        "gaia_source_id":          gid,
        "KID":                      kid,
        "age_gyrointerp_mcq14":     age.astype(float),
        "age_err_gyrointerp_mcq14": err.astype(float),
    })
    df = df[df["age_gyrointerp_mcq14"].notna() & (df["age_gyrointerp_mcq14"] > 0)]
    n_total = len(df)
    df = df[df["gaia_source_id"].notna()]
    n_kept = len(df)
    if n_total != n_kept:
        print(f"  KID→Gaia bridge dropped {n_total - n_kept}/{n_total} stars "
              f"(KID not in master)")
    return _save(df, "gyrointerp_mcq14")


def load_gyrointerp_tars(master: pd.DataFrame) -> pd.DataFrame:
    """Gyro-interp (Bouma+ tool) run on the TARS TESS short-period rotators that
    sit in the >=2-modality master. CSV cols: dr3_source_id, TICID, Prot,
    Prot_err, Teff, ..., age, e_age_up, e_age_low — ages in **Myr**. The
    `dr3_source_id` IS the master gaia_source_id, so no KID/TIC bridge is needed.
    Also carries the adopted TESS Prot, contributed to the rotation fallback
    chain (as `tars_prot`).

    Placed just below gyrointerp_mcq14 in PRIORITY_ORDER: same proper asymmetric
    posteriors, but TESS rotators rather than Kepler — disjoint star sets, so the
    ordering only matters for the handful both cover.
    """
    print("\n[gyrointerp_tars]")
    fp = Path(GYROINTERP_TARS_CSV_PATH)
    if not fp.exists():
        warnings.warn(f"missing: {fp}")
        return pd.DataFrame()
    sub = pd.read_csv(fp)
    gid = _int64(sub["dr3_source_id"])
    # Myr -> Gyr; symmetric err = 0.5*(|e_up| + |e_low|)
    age = pd.to_numeric(sub["age"], errors="coerce") / 1000.0
    e_up = pd.to_numeric(sub["e_age_up"], errors="coerce").abs()
    e_low = pd.to_numeric(sub["e_age_low"], errors="coerce").abs()
    err = (0.5 * (e_up + e_low)) / 1000.0
    df = pd.DataFrame({
        "gaia_source_id":          gid,
        "age_gyrointerp_tars":     age.astype(float),
        "age_err_gyrointerp_tars": err.astype(float),
        "tars_prot":               pd.to_numeric(sub["Prot"], errors="coerce").astype(float),
    })
    df = df[df["age_gyrointerp_tars"].notna() & (df["age_gyrointerp_tars"] > 0)]
    n_total = len(df)
    df = df[df["gaia_source_id"].notna()]
    n_kept = len(df)
    if n_total != n_kept:
        print(f"  dr3_source_id missing dropped {n_total - n_kept}/{n_total} stars")
    return _save(df, "gyrointerp_tars")


# ---------------------------------------------------------------- consensus

def _merge_all(frames: dict[str, pd.DataFrame], master: pd.DataFrame) -> pd.DataFrame:
    """Outer-join all per-catalog frames on gaia_source_id. Keep all per-catalog
    columns. Start from the master so we can also carry KID/TIC for the wide
    output even for stars that have no catalog age (those will all be NaN)."""
    base = master[["gaia_source_id", "KID", "TIC"]].drop_duplicates("gaia_source_id")
    base["gaia_source_id"] = base["gaia_source_id"].astype("Int64")
    for name, df in frames.items():
        if df.empty:
            continue
        # Coverage report: catalog stars whose gaia_source_id is absent from the
        # master are SILENTLY dropped by the left-join below (cf the bouma
        # 4,512->408 collapse). Surface it so it never looks like a load bug.
        # Compare on a common Int64 dtype — float ids would never set-match.
        cat_ids = pd.to_numeric(df["gaia_source_id"], errors="coerce").astype("Int64")
        cat_ids = cat_ids.dropna().drop_duplicates()
        n_in = int(cat_ids.isin(base["gaia_source_id"]).sum())
        if n_in != len(cat_ids):
            print(f"  [{name}] {n_in}/{len(cat_ids)} in master "
                  f"({len(cat_ids) - n_in} dropped — not in >=2-modality master)")
        keep_cols = [c for c in df.columns if c != "KID" and c != "TIC"]
        df = df.copy()
        df["gaia_source_id"] = pd.to_numeric(df["gaia_source_id"], errors="coerce").astype("Int64")
        base = base.merge(df[keep_cols], on="gaia_source_id", how="left")
    return base


def _consensus(wide: pd.DataFrame) -> pd.DataFrame:
    """Assign age_consensus by priority order; record source + err."""
    n = len(wide)
    age = np.full(n, np.nan)
    err = np.full(n, np.nan)
    src = np.array([""] * n, dtype=object)
    n_methods = np.zeros(n, dtype=int)

    for cat in PRIORITY_ORDER:
        col = f"age_{cat}"
        if col not in wide.columns:
            continue
        ecol = f"age_err_{cat}"
        cand = pd.to_numeric(wide[col], errors="coerce")
        # n_methods: count any catalog that produced a non-NaN age
        n_methods += cand.notna().astype(int).values
        # consensus assignment: only fill where age is currently NaN
        need = np.isnan(age) & cand.notna().values
        age[need] = cand.values[need]
        err[need] = pd.to_numeric(wide[ecol], errors="coerce").values[need] if ecol in wide.columns else np.nan
        src[need] = cat

    wide["age_consensus"]        = age
    wide["age_consensus_err"]    = err
    wide["age_consensus_source"] = src
    wide["n_age_methods"]        = n_methods
    return wide


def main():
    print(f"\n{'='*72}\nBUILD ages_dataset.parquet\n{'='*72}")
    master = load_master_bridge()
    cluster_ages = pd.read_csv(CLUSTER_AGES)

    gyro_csv = _load_gyro_csv()
    frames = {
        "apokasc3":            load_apokasc3(master),
        "xiang_rix_2022":      load_xiang_rix_2022(master),
        "kounkel_2022":        load_kounkel_2022(master),
        "hunt2023_cluster":    load_hunt2023_cluster_ages(master, cluster_ages),
        "chronoflow_cluster":  load_chronoflow_cluster(master, cluster_ages),
        "starhorse_v2":        load_starhorse_v2(master),
        "galah_dr4":           load_galah_dr4(master),
        "bouma_2024":          load_bouma_2024(master, gyro_csv),
        "gyrointerp_mcq14":    load_gyrointerp_mcq14(master),
        "gyrointerp_tars":     load_gyrointerp_tars(master),
        "angus_2023":          load_angus_2023(master, gyro_csv),
        # NOTE: abk2026 / godoy_rivera_2025 not loaded — ABK+2026 data not yet
        # publicly available (Zenodo placeholder), Godoy-Rivera 2025 release
        # does not contain ages directly. claytor_2024 removed 2026-05-25
        # (gyro-only Prot input, replaced by bouma_2024 above).
    }

    print(f"\n{'-'*72}\nmerging per-catalog frames")
    wide = _merge_all(frames, master)
    wide = _consensus(wide)

    # Cluster-member columns
    is_cf_mem = wide.get("age_chronoflow_cluster", pd.Series([np.nan]*len(wide))).notna()
    is_h_mem  = wide.get("age_hunt2023_cluster",   pd.Series([np.nan]*len(wide))).notna()
    wide["is_cluster_member"]   = (is_cf_mem | is_h_mem).astype(int)
    wide["cluster_id"]          = np.where(is_cf_mem, wide.get("chronoflow_cluster_name", ""),
                                  np.where(is_h_mem,  wide.get("hunt2023_cluster_name",  ""), ""))
    wide["cluster_age_source"]  = np.where(is_cf_mem, "chronoflow+canonical",
                                  np.where(is_h_mem,  "hunt2023", ""))

    # Rotation period columns. Fallback chain (first non-null wins):
    #   chronoflow_prot  (cluster rotators, gold)
    #   bouma_prot       (Bouma+2024 — Santos+19/21 + Mcquillan Kepler rotators)
    #   angus_prot       (Angus+2023 — Kepler rotators)
    #   tars_prot        (TARS — TESS short-period rotators, young regime)
    cf_prot    = wide.get("chronoflow_prot", pd.Series([np.nan]*len(wide))).astype(float)
    bouma_prot = wide.get("bouma_prot",      pd.Series([np.nan]*len(wide))).astype(float)
    angus_prot = wide.get("angus_prot",      pd.Series([np.nan]*len(wide))).astype(float)
    tars_prot  = wide.get("tars_prot",       pd.Series([np.nan]*len(wide))).astype(float)
    has_cf    = cf_prot.notna()
    has_bouma = bouma_prot.notna()
    has_angus = angus_prot.notna()
    has_tars  = tars_prot.notna()
    wide["has_rotation_period"] = (has_cf | has_bouma | has_angus | has_tars).astype(int)
    wide["rotation_period"]     = cf_prot.where(has_cf,
                                       bouma_prot.where(has_bouma,
                                           angus_prot.where(has_angus, tars_prot)))
    wide["rotation_period_source"] = np.where(has_cf,    "chronoflow",
                                     np.where(has_bouma, "bouma_2024",
                                     np.where(has_angus, "angus_2023",
                                     np.where(has_tars,  "tars", ""))))

    # Restrict to stars with at least one age method, save.
    full = wide[wide["n_age_methods"] > 0].copy().reset_index(drop=True)
    out = ROOT / "ages_dataset.parquet"
    full.to_parquet(out, index=False)

    # Reporting
    print(f"\n{'='*72}\nages_dataset.parquet  ->  {out}\n{'='*72}")
    print(f"  total stars with >=1 age method : {len(full):,}")
    print(f"  master coverage (rows w/ KID|TIC): {len(master):,}")
    print(f"  multimethod stars (n_age_methods >= 2): "
          f"{int((full.n_age_methods >= 2).sum()):,}")
    print("\n  per-catalog non-null counts:")
    for cat in PRIORITY_ORDER:
        col = f"age_{cat}"
        if col in full.columns:
            n = int(full[col].notna().sum())
            print(f"    {cat:<22s} : {n:>8,}")

    print("\n  age_consensus_source breakdown:")
    for s, n in full.age_consensus_source.value_counts(dropna=False).items():
        print(f"    {s:<22s} : {n:>8,}")

    print(f"\n  cluster members (ChronoFlow OR Hunt+2023 P>0.7): "
          f"{int(full.is_cluster_member.sum()):,}")
    print(f"  stars with rotation period       : "
          f"{int(full.has_rotation_period.sum()):,}")


if __name__ == "__main__":
    main()
