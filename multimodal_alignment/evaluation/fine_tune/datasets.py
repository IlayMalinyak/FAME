"""Wide-schema label loaders for the fine-tune eval.

Reads:
  - ``labeled_datasets/ages_dataset_reliable.parquet``: ``age_consensus`` in
    Gyr, log10 for regression. 437k stars (gold+high+medium reliability).
  - ``labeled_datasets/binaries_dataset.parquet``: 9 channels in {-1, 0, 1};
    -1 = not tested, 0 = negative, 1 = positive. Each channel becomes its
    own binary probe target. Channels with all -1 or below the n_per_class
    floor are auto-skipped.
  - ``labels/inclination_labels.parquet``: ``cos_i_med`` (legacy file kept;
    no wide version exists — 4,284 stars).

Returns label arrays aligned to a caller-supplied ``star_ids`` sequence
(gaia_source_id), with NaN where the star is unlabelled.

Also exposes ``load_gaia_aux`` — NSS-informative Gaia DR3 features (RUWE,
AEN, parallax/PM, G-mag) for the fine-tune-time aux-concat ablation. These
are NOT seen by the Gaia encoder (which trains on BP/RP XP spectra → TEFF
only), so concatenating them is a real signal injection, not a redundancy.
"""
from __future__ import annotations

from pathlib import Path

import os
import numpy as np
import pandas as pd
from util.paths import FAME_OUT

_REPO = Path(FAME_OUT)
LABELED_DIR = _REPO / "multimodal_alignment/labeled_datasets"
LEGACY_DIR = _REPO / "multimodal_alignment/labels"


def atomic_savez(path, **arrays) -> None:
    """``np.savez`` that never exposes a half-written file.

    Raw-token caches live in the run dir and are keyed only by population, so
    two jobs launched on the same RUN_DIR (e.g. the native and DESA gyro
    benchmarks) race: one truncates and rewrites the .npz while the other is
    reading it, and the reader dies with ``BadZipFile: Bad CRC-32``. Writing a
    pid-unique temp file in the same directory and ``os.replace``-ing it makes
    the swap atomic, so a concurrent reader sees either the old complete file
    or the new one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# FAME_AGES_DIR: directory of the ages_dataset*.parquet tables (the paper used the Kepler-gyro version).
_AGES_DIR = Path(os.environ.get("FAME_AGES_DIR", LABELED_DIR))
_AGE_PATH = _AGES_DIR / "ages_dataset_reliable.parquet"
_BIN_PATH = LABELED_DIR / "binaries_dataset.parquet"
# `INCLINATION_LABELS_PATH` env var lets sbatches swap in the relaxed-vsini
# dataset (apogee>=5, galah>=4 -> ~10k stars) without code edits. Default
# stays the canonical 8/10 file so existing runs are unchanged.
_INC_PATH = Path(os.environ.get("INCLINATION_LABELS_PATH",
                                 str(LEGACY_DIR / "inclination_labels.parquet")))
_ACTIVITY_PATH = LABELED_DIR / "activity_dataset.parquet"
_VSINI_PATH = LABELED_DIR / "vsini_dataset.parquet"
_ABUNDANCE_PATH = LABELED_DIR / "abundance_dataset.parquet"
_KIN_PATH = LABELED_DIR / "kinematics_dataset.parquet"
_CLUSTER_PATH = LABELED_DIR / "cluster_membership.parquet"
# All-sky Gaia DR3 NSS + eclipsing-binary channels (built by
# scripts/build_gaia_nss_labels.py). {0,1} per master star, 0 = not flagged
# (the catalog is all-sky so every listed star is "tested"). Unioned into the
# physical-type binarity groups below.
_GAIA_NSS_PATH = LABELED_DIR / "gaia_nss_labels.parquet"
GAIA_NSS_CHANNELS = {
    "channel_eclipsing_gaia",
    "channel_sb1_gaia",
    "channel_sb2_gaia",
    "channel_orbital_gaia",
}

# Cap age at the age of the universe — a few catalog rows go up to 66 Gyr,
# nuisance for log-target regression.
_MAX_AGE_GYR = 14.0


def _align_to(values: pd.Series, key: pd.Series,
              star_ids: np.ndarray) -> np.ndarray:
    """Build an array of len(star_ids) populated from ``values`` indexed by
    ``key``, NaN elsewhere."""
    lookup = pd.Series(values.values, index=key.values)
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    out = pd.Series(star_ids).map(lookup).to_numpy(dtype=np.float64, na_value=np.nan)
    return out


# ---------------------------------------------------------------------------
# Age (regression on log10(Gyr))
# ---------------------------------------------------------------------------

def load_age(star_ids: np.ndarray) -> dict:
    """Returns {'y': log10_age_array(len(star_ids)), 'kind': 'regression',
    'target_name': 'log_age_Gyr', 'source': ..., 'meta': {...}}.

    ``meta`` carries per-star auxiliary columns aligned to ``star_ids`` (NaN
    or empty string where the star is unlabelled). Currently:
      - ``age_consensus_source``: the catalog that provided the consensus age
        (e.g. ``apokasc3``, ``galah_dr4``, ``chronoflow_cluster``, ...). The
        runner persists these into the predictions NPZ so post-hoc plotters
        can colour the scatter by source method.
    """
    if not _AGE_PATH.exists():
        legacy = LEGACY_DIR / "age_labels.parquet"
        df = pd.read_parquet(legacy, columns=["gaia_source_id", "age"])
        y = _align_to(df["age"], df["gaia_source_id"], np.asarray(star_ids, dtype=np.int64))
        return {"y": np.log10(np.where(y > 0, y, np.nan)), "kind": "regression",
                "target_name": "log_age_Gyr", "source": "legacy_age_labels",
                "meta": {}}
    df = pd.read_parquet(
        _AGE_PATH,
        columns=["gaia_source_id", "age_consensus", "age_consensus_source",
                 "cluster_id"],
    )
    df = df[(df["age_consensus"] > 0) & (df["age_consensus"] <= _MAX_AGE_GYR)]
    sids = np.asarray(star_ids, dtype=np.int64)
    y = _align_to(df["age_consensus"], df["gaia_source_id"], sids)

    def _align_str(values: pd.Series) -> np.ndarray:
        lookup = pd.Series(values.values, index=df["gaia_source_id"].values)
        lookup = lookup[~lookup.index.duplicated(keep="first")]
        return pd.Series(sids).map(lookup).fillna("").astype(str).to_numpy()

    src_aligned = _align_str(df["age_consensus_source"])
    # cluster_id normalisation: hunt2023 and chronoflow disagree on NGC spelling
    # ("NGC_752" vs "NGC752"). Collapse to a single canonical form so per-cluster
    # bins don't fragment.
    cluster_raw = df["cluster_id"].astype(str).str.replace("_", "", regex=False)
    cluster_aligned = _align_str(cluster_raw)
    return {"y": np.log10(np.where(y > 0, y, np.nan)), "kind": "regression",
            "target_name": "log_age_Gyr", "source": "ages_dataset_reliable",
            "meta": {"age_consensus_source": src_aligned,
                     "cluster_id": cluster_aligned}}


# ---------------------------------------------------------------------------
# Rotation period (regression on log10(Prot/day)) — diagnostic target
#
# The rotation period is the direct physical ingredient of gyrochronological
# age. Probing it on the per-modality residual features answers whether the
# encoder *carries* the period, which disambiguates the young-cluster age bias
# (encoder-can't-see-young-Prot vs. probe-extrapolates-badly). Sources:
#   angus_2023  — Kepler periods (McQuillan-lineage); the "old Kepler regime".
#   chronoflow / bouma_2024 — young open-cluster rotators (the regime that
#   DEFINES the young cluster ages and drives the aPer/Pleiades age bias).
# ---------------------------------------------------------------------------

def load_logprot(star_ids: np.ndarray) -> dict:
    """Returns the log10(rotation_period / day) label aligned to ``star_ids``.

    ``meta`` carries ``rotation_period_source`` (angus_2023 / chronoflow /
    bouma_2024) so downstream diagnostics can stratify Kepler-old vs
    young-cluster regimes. Reads the FULL ages_dataset (not the _reliable
    subset) so the young chronoflow/bouma rotators are retained.
    """
    full_path = _AGES_DIR / "ages_dataset.parquet"
    path = full_path if full_path.exists() else _AGE_PATH
    df = pd.read_parquet(
        path,
        columns=["gaia_source_id", "rotation_period", "rotation_period_source",
                 "has_rotation_period"],
    )
    df = df[(df["has_rotation_period"] == True) & (df["rotation_period"] > 0)]
    sids = np.asarray(star_ids, dtype=np.int64)
    y = _align_to(df["rotation_period"], df["gaia_source_id"], sids)

    src_lookup = pd.Series(df["rotation_period_source"].astype(str).values,
                           index=df["gaia_source_id"].values)
    src_lookup = src_lookup[~src_lookup.index.duplicated(keep="first")]
    src_aligned = (pd.Series(sids).map(src_lookup).fillna("").astype(str)
                   .to_numpy())
    return {"y": np.log10(np.where(y > 0, y, np.nan)), "kind": "regression",
            "target_name": "log_Prot_day", "source": "ages_dataset_rotation",
            "meta": {"rotation_period_source": src_aligned}}


# ---------------------------------------------------------------------------
# Standard stellar parameters straight from the master crossmatch
#
# Teff / logg / [Fe/H] / Prot are the *consolidated* catalog columns the
# per-modality encoders were trained to reconstruct (see dataset.CATALOG_LABELS
# / LABEL_BOUNDS). Grading the fine-tune against the SAME consolidated label is
# the apples-to-apples "does multimodal fusion add over the single modality that
# natively measures this parameter" test: spectroscopy (LAMOST/APOGEE/GALAH)
# natively yields Teff/logg/[Fe/H]; light curves (Kepler/TESS) natively yield
# Prot. The question is whether the multimodal arms beat the best single
# modality on each.
#
# These are NOT in a labeled_datasets parquet — they live in the master itself
# (multimodal_df_min2.parquet), so the loader takes the master path explicitly.
# ---------------------------------------------------------------------------

# Master column aliases per requested target (first present wins), plus whether
# the regression target is log10 of the column.
_MASTER_PARAM_COLUMNS: dict[str, tuple[tuple[str, ...], bool, str]] = {
    # target_name : (candidate master columns, log10?, pretty target_name)
    "teff":     (("teff",), False, "Teff_K"),
    "logg":     (("logg",), False, "logg_dex"),
    "feh":      (("feh", "m_h", "mh"), False, "FeH_dex"),
    "log_Prot": (("prot", "Prot"), True, "log_Prot_day"),
    "Prot":     (("prot", "Prot"), False, "Prot_day"),
}


def load_master_param(star_ids: np.ndarray, master_path: str,
                      target: str) -> dict:
    """Load a consolidated stellar parameter (``teff``/``logg``/``feh``/
    ``log_Prot``/``Prot``) from the master crossmatch, aligned to ``star_ids``
    (gaia_source_id), NaN where absent. ``log_Prot`` returns log10(Prot/day)
    over the rows with Prot > 0.

    Returns the same contract as ``load_age`` (``y``/``kind``/``target_name``/
    ``source``/``meta``) so the benchmark runner can treat every regression
    target uniformly.
    """
    if target not in _MASTER_PARAM_COLUMNS:
        raise ValueError(f"unknown master param target {target!r}; "
                         f"choices = {sorted(_MASTER_PARAM_COLUMNS)}")
    cands, do_log10, pretty = _MASTER_PARAM_COLUMNS[target]
    import pyarrow.parquet as pq
    available = set(pq.ParquetFile(master_path).schema.names)
    col = next((c for c in cands if c in available), None)
    if col is None:
        raise KeyError(f"none of {cands} present in master {master_path}")
    df = pd.read_parquet(master_path, columns=["gaia_source_id", col])
    df = df[df[col].notna()]
    if do_log10:
        df = df[df[col] > 0]
    sids = np.asarray(star_ids, dtype=np.int64)
    y = _align_to(df[col], df["gaia_source_id"], sids)
    if do_log10:
        y = np.where(y > 0, np.log10(y), np.nan)
    return {"y": np.asarray(y, dtype=np.float64), "kind": "regression",
            "target_name": pretty, "source": f"master:{col}", "meta": {}}


# ---------------------------------------------------------------------------
# Binarity — per-channel probes
# ---------------------------------------------------------------------------

BINARITY_CHANNELS = [
    "channel_eclipsing_kepler",
    "channel_eclipsing_tess",
    "channel_sb1_apogee",
    "channel_sb2_apogee",
    "channel_sb2_galah",
    "channel_sb2_lamost",
    "channel_astrometric_gaia",
    "channel_wide_gaia",
    "channel_photometric_excess",
]


def load_binarity_channels(star_ids: np.ndarray,
                           min_per_class: int = 50,
                           channels: list[str] | None = None) -> list[dict]:
    """For each binarity channel, return an aligned label array with NaN at
    the not-tested rows (encoded as -1 in the source). Channels where either
    class has fewer than ``min_per_class`` samples are dropped (a logistic
    probe needs a non-trivial positive set).

    Returns a list of dicts: ``{name, y, kind, target_name, source, n_pos, n_neg}``.
    """
    if not _BIN_PATH.exists():
        legacy = LEGACY_DIR / "binarity_labels.parquet"
        df = pd.read_parquet(legacy, columns=["gaia_source_id", "binary"])
        y = _align_to(df["binary"].astype(int), df["gaia_source_id"],
                      np.asarray(star_ids, dtype=np.int64))
        return [{"name": "binary", "y": y, "kind": "classification",
                 "target_name": "binarity_legacy",
                 "source": "legacy_binarity_labels",
                 "n_pos": int(np.nansum(y == 1)), "n_neg": int(np.nansum(y == 0))}]

    chans = channels or BINARITY_CHANNELS
    cols = ["gaia_source_id"] + chans
    df = pd.read_parquet(_BIN_PATH, columns=cols)
    sids = np.asarray(star_ids, dtype=np.int64)
    out: list[dict] = []
    for c in chans:
        s = df[c].astype("Int8")
        # map -1 (not tested) → NaN so the loader convention (NaN = missing)
        # holds and the runner's eligibility mask drops them.
        mask = s != -1
        valid = df.loc[mask, ["gaia_source_id", c]]
        y_series = valid[c].astype(int)
        y = _align_to(y_series, valid["gaia_source_id"], sids)
        n_pos = int(np.nansum(y == 1))
        n_neg = int(np.nansum(y == 0))
        if n_pos < min_per_class or n_neg < min_per_class:
            continue
        out.append({
            "name": c.replace("channel_", ""),
            "y": y, "kind": "classification",
            "target_name": c, "source": "binaries_dataset",
            "n_pos": n_pos, "n_neg": n_neg,
        })
    return out


# Physical-type groupings: each merged label aggregates per-survey channels
# detecting the same physical phenomenon. Strict-union rule:
#   positive  ⟺ any tested constituent labels +1
#   negative  ⟺ no tested constituent labels +1 AND at least one labels 0
#   else NaN
#
# Rationale: binarity catalogs are far more lossy for negatives than positives
# (a survey may have missed a long-period eclipser, but rarely fabricates one).
# Believing any positive is the standard low-noise aggregation; requiring at
# least one explicit 0 for the negative class avoids inflating it with stars
# nobody actually tested.
# Gaia DR3 NSS/EB channels (all-sky) are unioned in alongside the per-survey
# channels. The full Gaia catalog replaces the old Kepler-field-only Gaia flags
# (Godoy-Rivera subset, ~2.5% coverage). sb1 is a NEW physical type (single-lined
# spectroscopic binaries: APOGEE RV + Gaia SB1/AstroSpectroSB1).
PHYSICAL_TYPE_CHANNELS: dict[str, list[str]] = {
    "eclipsing":   ["channel_eclipsing_kepler", "channel_eclipsing_tess",
                    "channel_eclipsing_gaia"],
    "sb1":         ["channel_sb1_apogee", "channel_sb1_gaia"],
    "sb2":         ["channel_sb2_apogee", "channel_sb2_galah", "channel_sb2_lamost",
                    "channel_sb2_gaia"],
    "astrometric": ["channel_astrometric_gaia", "channel_orbital_gaia"],
    "wide":        ["channel_wide_gaia"],
}


def load_binarity_merged(star_ids: np.ndarray,
                         min_per_class: int = 50,
                         groupings: dict[str, list[str]] | None = None) -> list[dict]:
    """Strict-union merge of per-survey binarity channels into physical types.

    See ``PHYSICAL_TYPE_CHANNELS`` for the default groupings. Returns the same
    schema as ``load_binarity_channels``. Single-survey groups (astrometric,
    wide) are passed through with the merged-name alias so the downstream
    matrix sees the physical-type label uniformly.
    """
    if not _BIN_PATH.exists():
        return []
    groups = groupings or PHYSICAL_TYPE_CHANNELS
    needed = sorted({c for cs in groups.values() for c in cs})
    sids = np.asarray(star_ids, dtype=np.int64)

    # Channels live in two parquets: the per-survey {-1,0,1} binaries_dataset and
    # the all-sky Gaia DR3 NSS/EB labels (gaia_nss_labels.parquet, {0,1}, no -1).
    # Read each from its own source; absent channels are simply skipped below.
    per_chan: dict[str, np.ndarray] = {}

    bin_needed = [c for c in needed if c not in GAIA_NSS_CHANNELS]
    if bin_needed:
        df = pd.read_parquet(_BIN_PATH, columns=["gaia_source_id"] + bin_needed)
        for c in bin_needed:
            s = df[c].astype("Int8")
            mask = s != -1                          # -1 = not tested → NaN
            valid = df.loc[mask, ["gaia_source_id", c]]
            per_chan[c] = _align_to(valid[c].astype(int), valid["gaia_source_id"], sids)

    gaia_needed = [c for c in needed if c in GAIA_NSS_CHANNELS]
    if gaia_needed and _GAIA_NSS_PATH.exists():
        gdf = pd.read_parquet(_GAIA_NSS_PATH, columns=["gaia_source_id"] + gaia_needed)
        for c in gaia_needed:
            # all-sky catalog: 0 = not flagged (tested negative), 1 = flagged.
            per_chan[c] = _align_to(gdf[c].astype(int), gdf["gaia_source_id"], sids)

    out: list[dict] = []
    for merged_name, chans in groups.items():
        constituents = [per_chan[c] for c in chans if c in per_chan]
        if not constituents:
            continue
        stack = np.stack(constituents)             # [K, N], NaN = untested
        tested = ~np.isnan(stack)
        pos = (stack == 1) & tested               # [K, N]
        neg = (stack == 0) & tested
        any_pos = pos.any(axis=0)                  # [N]
        any_neg = neg.any(axis=0)
        y = np.full(stack.shape[1], np.nan, dtype=np.float64)
        y[any_pos] = 1.0
        y[~any_pos & any_neg] = 0.0
        n_pos = int(np.sum(any_pos))
        n_neg = int(np.sum(~any_pos & any_neg))
        if n_pos < min_per_class or n_neg < min_per_class:
            continue
        out.append({
            "name": f"phys_{merged_name}",
            "y": y, "kind": "classification",
            "target_name": f"binarity_{merged_name}",
            "source": "binaries_dataset_merged_strict_union",
            "n_pos": n_pos, "n_neg": n_neg,
            "constituents": list(chans),
        })
    return out


# ---------------------------------------------------------------------------
# Chromospheric activity (regression on logR'HK)
#
# logR'HK is the photosphere-subtracted Ca II H&K activity index — natively a
# LAMOST-only spectroscopic measurement (the H&K resonance lines). Probing it
# on the FUSED alignment features asks the genuinely multimodal question: can
# the encoder recover the chromospheric activity level of a star from the
# OTHER modalities (photometric variability, APOGEE/GALAH spectra, Gaia) when
# the Ca II lines that define it are not the only thing on the table? Activity
# co-varies with rotation/age and (mildly, r≈0.23) with Teff, so the signal
# has legitimate cross-modal correlates. Built by build_activity_dataset.py.
# ---------------------------------------------------------------------------

# Alternate activity indices retained in the parquet (primary is logRpHKcl).
# Selectable via the ACTIVITY_TARGET env var for ablations without code edits.
_ACTIVITY_TARGET = os.environ.get("ACTIVITY_TARGET", "logRpHKcl")


def load_activity(star_ids: np.ndarray) -> dict:
    """Returns the logR'HK chromospheric-activity label aligned to ``star_ids``.

    Target column defaults to ``logRpHKcl`` (the standard photosphere-subtracted
    R'HK); override with the ``ACTIVITY_TARGET`` env var (``logRHKcl`` /
    ``logRpHKPh`` / ``SMWO`` / ``Stri``). ``meta`` carries ``activity_Teff`` (the
    median LAMOST Teff) so post-hoc plots can stratify the activity recovery by
    spectral type and check it is not a pure Teff proxy, and ``n_lamost_obs``.
    """
    if not _ACTIVITY_PATH.exists():
        raise FileNotFoundError(
            f"activity dataset not found at {_ACTIVITY_PATH}. "
            f"Run: python multimodal_alignment/labeled_datasets/build_activity_dataset.py")
    col = _ACTIVITY_TARGET
    # e_logRpHKcl = per-Gaia label std (median per-visit err / sqrt(n_obs)); used
    # for inverse-variance (error-weighted) loss. Read it only when it exists and
    # only for the canonical R'HK target (the alt targets have no matching error).
    err_col = "e_logRpHKcl" if col == "logRpHKcl" else None
    read_cols = ["gaia_source_id", col, "Teff"] + ([err_col] if err_col else [])
    df = pd.read_parquet(_ACTIVITY_PATH, columns=read_cols)
    df = df[df[col].notna()]
    sids = np.asarray(star_ids, dtype=np.int64)
    y = _align_to(df[col], df["gaia_source_id"], sids)
    # Per-sample label std aligned to star_ids (NaN where absent → runner treats
    # as median noise). Enables --error-weight without re-touching the parquet.
    weight_std = (_align_to(df[err_col], df["gaia_source_id"], sids)
                  if err_col and err_col in df.columns else None)

    # Spectral-type bucket from LAMOST Teff — a CATEGORICAL meta column so the
    # runner's per-category scatter shows whether activity recovery is uniform
    # across spectral type (the photospheric-confound view). Raw continuous
    # Teff is deliberately NOT emitted as meta — the auto-plotter would make
    # one colour per unique value.
    teff = _align_to(df["Teff"], df["gaia_source_id"], sids)
    edges = [0, 3900, 5300, 6000, 7200, np.inf]
    classes = np.array(["M", "K", "G", "F", "A"])
    teff_class = np.full(len(sids), "", dtype=object)
    finite = np.isfinite(teff)
    teff_class[finite] = classes[np.clip(
        np.digitize(teff[finite], edges[1:-1]), 0, len(classes) - 1)]
    out = {"y": y, "kind": "regression", "target_name": col,
           "source": "activity_dataset_lamost",
           "meta": {"activity_teff_class": teff_class}}
    if weight_std is not None:
        out["weight_std"] = weight_std
    return out


def load_vsini(star_ids: np.ndarray) -> dict:
    """Returns the log10(vsini) label aligned to ``star_ids``, from
    ``vsini_dataset.parquet`` (built by labeled_datasets/build_vsini_dataset.py;
    GALAH DR4 + APOGEE DR17, GALAH preferred where both).

    vsini is natively an APOGEE/GALAH spectroscopic measurement — the
    multimodal question is whether it can be recovered WITHOUT those two
    modalities (cross-modal route: Prot from the LC modalities × radius from
    Gaia/LAMOST params, with an irreducible sin-i floor). Pair with
    ``--dropout-modalities apogee,galah``. ``meta`` carries ``vsini_source``
    (galah/apogee) and ``vsini_evol_class`` (dwarf/giant) for stratified
    scatter; ``weight_std`` = e_log_vsini for the inverse-variance loss.
    """
    if not _VSINI_PATH.exists():
        raise FileNotFoundError(
            f"vsini dataset not found at {_VSINI_PATH}. "
            f"Run: python multimodal_alignment/labeled_datasets/build_vsini_dataset.py")
    df = pd.read_parquet(_VSINI_PATH, columns=[
        "gaia_source_id", "log_vsini", "e_log_vsini", "source", "evol_class"])
    df = df[df["log_vsini"].notna()]
    sids = np.asarray(star_ids, dtype=np.int64)
    y = _align_to(df["log_vsini"], df["gaia_source_id"], sids)
    weight_std = _align_to(df["e_log_vsini"], df["gaia_source_id"], sids)

    def _cat(col: str) -> np.ndarray:
        lut = pd.Series(df[col].values,
                        index=df["gaia_source_id"].astype("int64").values)
        lut = lut[~lut.index.duplicated(keep="first")]
        return pd.Series(sids).map(lut).fillna("").to_numpy(dtype=object)

    return {"y": y, "kind": "regression", "target_name": "log_vsini",
            "source": "vsini_galah_apogee", "weight_std": weight_std,
            "meta": {"vsini_source": _cat("source"),
                     "vsini_evol_class": _cat("evol_class")}}


def load_abundance(star_ids: np.ndarray, target_col: str) -> dict:
    """Return a single per-element abundance label (e.g. ``MG_FE_apogee``) aligned
    to ``star_ids``, from ``abundance_dataset.parquet`` (built by
    ``labeled_datasets/build_abundance_dataset.py``).

    ``target_col`` is the exact parquet column, encoding both element and source
    survey (``<EL>_FE_apogee`` / ``<EL>_FE_galah`` / ``ALPHA_M_apogee``). ``meta``
    carries ``evol_class`` (dwarf/giant by logg) so the cross-modal recovery can be
    stratified. ``weight_std`` = the per-star abundance uncertainty (``*_err``) for
    the optional inverse-variance loss.
    """
    if not _ABUNDANCE_PATH.exists():
        raise FileNotFoundError(
            f"abundance dataset not found at {_ABUNDANCE_PATH}. Run: "
            f"python multimodal_alignment/labeled_datasets/build_abundance_dataset.py")
    err_col = f"{target_col}_err"
    have = pd.read_parquet(_ABUNDANCE_PATH, columns=None).columns
    read_cols = ["gaia_source_id", target_col, "evol_class"] + \
                ([err_col] if err_col in have else [])
    df = pd.read_parquet(_ABUNDANCE_PATH, columns=read_cols)
    df = df[df[target_col].notna()]
    sids = np.asarray(star_ids, dtype=np.int64)
    y = _align_to(df[target_col], df["gaia_source_id"], sids)
    weight_std = (_align_to(df[err_col], df["gaia_source_id"], sids)
                  if err_col in have else None)
    # evol_class is categorical -> align via a string map (NaN -> "unknown").
    lut = pd.Series(df["evol_class"].values,
                    index=df["gaia_source_id"].astype("int64").values)
    lut = lut[~lut.index.duplicated(keep="first")]
    evol = pd.Series(sids).map(lut).fillna("unknown").to_numpy(dtype=object)
    src = "galah" if target_col.endswith("_galah") else "apogee"
    out = {"y": y, "kind": "regression", "target_name": target_col,
           "source": f"abundance_{src}", "survey": src,
           "meta": {"evol_class": evol}}
    if weight_std is not None:
        out["weight_std"] = weight_std
    return out


# Source-agnostic multi-task element set (built by build_abundance_dataset._merge_elements).
ABUNDANCE_ELEMENTS = ["MG_FE", "AL_FE", "SI_FE", "MN_FE",      # APOGEE u GALAH (merged)
                      "C_FE", "N_FE", "CE_FE", "ALPHA_M",       # APOGEE-only
                      "Y_FE", "BA_FE", "EU_FE"]                  # GALAH-only


def load_abundance_multi(star_ids: np.ndarray, elements=None) -> dict:
    """Multi-task abundance labels aligned to ``star_ids``.

    Returns the source-agnostic merged element columns (see ABUNDANCE_ELEMENTS) as a
    matrix ``Y`` [N, K] with a presence mask ``M`` [N, K] (True where that star has
    that element label). ``evol_class`` meta (dwarf/giant) for stratification. Used by
    the multi-task cross-modal recovery model (abundance_multitask.py)."""
    if not _ABUNDANCE_PATH.exists():
        raise FileNotFoundError(
            f"abundance dataset not found at {_ABUNDANCE_PATH}. Run: "
            f"python multimodal_alignment/labeled_datasets/build_abundance_dataset.py")
    elements = list(elements or ABUNDANCE_ELEMENTS)
    have = pd.read_parquet(_ABUNDANCE_PATH, columns=None).columns
    missing = [e for e in elements if e not in have]
    if missing:
        raise KeyError(f"abundance_dataset.parquet missing columns {missing}; "
                       f"rebuild build_abundance_dataset.py (merged targets).")
    df = pd.read_parquet(_ABUNDANCE_PATH,
                         columns=["gaia_source_id", "evol_class"] + elements)
    sids = np.asarray(star_ids, dtype=np.int64)
    Y = np.column_stack([_align_to(df[e], df["gaia_source_id"], sids) for e in elements])
    M = np.isfinite(Y)
    lut = pd.Series(df["evol_class"].values,
                    index=df["gaia_source_id"].astype("int64").values)
    lut = lut[~lut.index.duplicated(keep="first")]
    evol = pd.Series(sids).map(lut).fillna("unknown").to_numpy(dtype=object)
    return {"Y": Y, "M": M, "elements": elements, "kind": "regression_multi",
            "meta": {"evol_class": evol}}


# ---------------------------------------------------------------------------
# Inclination (regression on cos i)
# ---------------------------------------------------------------------------

def load_inclination(star_ids: np.ndarray) -> dict:
    """Returns the cos i label aligned to star_ids."""
    df = pd.read_parquet(_INC_PATH, columns=["dr3_source_id", "cos_i_med"])
    y = _align_to(df["cos_i_med"], df["dr3_source_id"],
                  np.asarray(star_ids, dtype=np.int64))
    return {"y": y, "kind": "regression", "target_name": "cos_i",
            "source": "inclination_labels"}


# ---------------------------------------------------------------------------
# Gaia DR3 astrometric aux features (NSS-informative; not seen by the Gaia
# encoder, which trains on BP/RP XP spectra → TEFF only)
# ---------------------------------------------------------------------------

# Raw cols pulled from the master parquet. ``non_single_star`` is the LABEL
# for the astrometric_gaia channel — DO NOT include it here.
_GAIA_AUX_RAW_COLS = [
    "ruwe",
    "astrometric_excess_noise",
    "parallax",
    "parallax_error",
    "pmra",
    "pmdec",
    "phot_g_mean_mag",
]


def load_gaia_aux(star_ids: np.ndarray, master_path: str) -> dict:
    """Aux NSS-informative Gaia DR3 features aligned to ``star_ids``.

    Returns
    -------
    dict with:
      - 'X' : ``[N, n_features]`` float32 array. Columns:
              [log1p_ruwe, log1p_AEN, parallax, parallax_error,
               parallax_over_error, pmra, pmdec, phot_g_mean_mag].
      - 'feature_names' : the column names in order.

    Heavy-tailed cols (RUWE, AEN) are log1p-transformed to put their bulk on a
    Gaussian scale. ``parallax_over_error`` is added as a close-binary
    signature (orbital motion inflates parallax error). Missing entries
    (<0.6% on the master) are median-imputed.
    """
    cols = ["gaia_source_id"] + _GAIA_AUX_RAW_COLS
    df = pd.read_parquet(master_path, columns=cols)
    df = df.drop_duplicates(subset="gaia_source_id", keep="first")
    sids = np.asarray(star_ids, dtype=np.int64)

    raw: dict[str, np.ndarray] = {}
    for c in _GAIA_AUX_RAW_COLS:
        raw[c] = _align_to(df[c], df["gaia_source_id"], sids)

    feature_names: list[str] = []
    out_cols: list[np.ndarray] = []

    # log1p on heavy-tailed cols (clip <0 to 0 — none expected but defensive)
    for c in ("ruwe", "astrometric_excess_noise"):
        x = np.log1p(np.clip(raw[c], 0.0, None))
        feature_names.append(f"log1p_{c}")
        out_cols.append(x)

    feature_names.append("parallax")
    out_cols.append(raw["parallax"])
    feature_names.append("parallax_error")
    out_cols.append(raw["parallax_error"])

    par_err = raw["parallax_error"]
    pover = np.where(par_err > 0, raw["parallax"] / par_err, np.nan)
    feature_names.append("parallax_over_error")
    out_cols.append(pover)

    for c in ("pmra", "pmdec", "phot_g_mean_mag"):
        feature_names.append(c)
        out_cols.append(raw[c])

    X = np.stack(out_cols, axis=1).astype(np.float32)
    # Median-impute. The eligible-set median is essentially identical to the
    # train-fold median given <0.6% missingness, so a single pre-fit pass is
    # fine; no leakage concern at this missing rate.
    for j in range(X.shape[1]):
        col = X[:, j]
        finite = np.isfinite(col)
        if finite.sum() == 0:
            X[:, j] = 0.0
            continue
        med = float(np.median(col[finite]))
        col[~finite] = med
    return {"X": X, "feature_names": feature_names}


# ---------------------------------------------------------------------------
# Galactic kinematics aux features (U, V, W, sigma)
#
# Built by scripts/build_kinematics_table.py from the master parquet's Gaia
# astrometry + RV columns. Positional cols (R, THETA, Z) are deliberately
# EXCLUDED — they encode survey-footprint / distance-modulus selection bias,
# not intrinsic dynamics. Kinematic features (U, V, W and the derived
# velocity dispersion sigma) are rotation-invariant and reflect disk-heating,
# which is the real age proxy.
# ---------------------------------------------------------------------------

_KIN_RAW_COLS = ["U", "V", "W", "sigma"]
# Sigma cut to suppress the parallax-blow-up tail: stars with parallax near 0
# get 1/parallax distance explosions → U/V/W → ∞. The disk has sigma < ~80;
# 300 km/s comfortably keeps halo + bad PM tails out without losing the
# physical thick-disk signal. The bulk distribution peaks at 20-25 km/s.
_KIN_SIGMA_MAX = 300.0


def load_kinematics_aux(star_ids: np.ndarray,
                        kinematics_path: Path | str | None = None,
                        sigma_max: float = _KIN_SIGMA_MAX) -> dict:
    """Galactic-velocity aux features aligned to ``star_ids``.

    Columns (in order): ``[U, V, W, sigma]``. Stars are filtered to
    ``sigma < sigma_max`` (default 300 km/s — removes parallax-blow-up
    outliers up to 10^7 km/s; halo + thick disk preserved). Stars that fail
    the cut OR are missing from the kinematics table (~6% missing-RV) are
    median-imputed.

    Returns
    -------
    dict with:
      - 'X' : ``[N, 4]`` float32 array.
      - 'feature_names' : ``['U', 'V', 'W', 'sigma']``.

    Raises FileNotFoundError if the kinematics parquet is missing — build it
    with ``scripts/build_kinematics_table.py`` first.
    """
    path = Path(kinematics_path) if kinematics_path is not None else _KIN_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"kinematics dataset not found at {path}. "
            f"Run: python scripts/build_kinematics_table.py")
    cols = ["gaia_source_id"] + _KIN_RAW_COLS
    df = pd.read_parquet(path, columns=cols)
    df = df.drop_duplicates(subset="gaia_source_id", keep="first")

    # Apply the σ ceiling — drop the parallax-blow-up tail (NaN out U/V/W/σ
    # for these rows so they fall through to median imputation below). Keep
    # in the table; just void their values.
    bad = ~np.isfinite(df["sigma"]) | (df["sigma"] >= sigma_max) | (df["sigma"] <= 0)
    n_bad = int(bad.sum())
    if n_bad:
        df.loc[bad, _KIN_RAW_COLS] = np.nan
    print(f"[kinematics_aux] dropped {n_bad:,}/{len(df):,} stars with "
          f"sigma>={sigma_max} or non-finite (NaN'd → median-imputed)")

    sids = np.asarray(star_ids, dtype=np.int64)
    out_cols: list[np.ndarray] = []
    for c in _KIN_RAW_COLS:
        out_cols.append(_align_to(df[c], df["gaia_source_id"], sids))
    X = np.stack(out_cols, axis=1).astype(np.float32)

    # Median-impute remaining missing entries. The eligible-set median is the
    # best generic guess; the probe sees these as "neutral kinematics".
    for j in range(X.shape[1]):
        col = X[:, j]
        finite = np.isfinite(col)
        if finite.sum() == 0:
            X[:, j] = 0.0
            continue
        med = float(np.median(col[finite]))
        col[~finite] = med
    return {"X": X, "feature_names": list(_KIN_RAW_COLS)}


# ---------------------------------------------------------------------------
# Open-cluster membership (for the within-cluster equality constraint on the
# age fine-tune probe). Members of a single open cluster are coeval — their
# log-age predictions should agree. The constraint operates on probe outputs
# at training time; it requires no per-cluster age, only membership.
#
# Built by scripts/build_cluster_membership.py from Hunt+Reffert 2023
# (J/A+A/673/A114) + ChronoFlow young-rotator catalogue, canonicalised so
# Pleiades = Melotte_22 (etc.) collapse to one cluster id.
# ---------------------------------------------------------------------------


def load_cluster_membership(star_ids: np.ndarray,
                             cluster_path: Path | str | None = None) -> dict:
    """Cluster id + membership probability aligned to ``star_ids``.

    Returns
    -------
    dict with:
      - 'cluster_id_int' : ``[N]`` int32. -1 where the star is not an OC member.
      - 'p_member'       : ``[N]`` float32. 0.0 where the star is not a member.
      - 'cluster_id_str' : ``[N]`` object. "" where the star is not a member.
                            Kept for diagnostic plots / per-cluster reports.
      - 'source_catalog' : ``[N]`` object. "" where the star is not a member.
      - 'n_members'      : count of star_ids matched as cluster members.
      - 'n_clusters'     : count of unique clusters represented in the matched
                            subset (i.e. ``cluster_id_int.unique().size`` minus
                            one for the -1 sentinel).
    """
    path = Path(cluster_path) if cluster_path is not None else _CLUSTER_PATH
    sids = np.asarray(star_ids, dtype=np.int64)

    if not path.exists():
        # No membership table — return null defaults so the caller can branch
        # cleanly without needing to handle a missing file.
        print(f"[cluster_membership] table missing at {path}; "
              f"returning all-unaffiliated arrays")
        return {
            "cluster_id_int": np.full(len(sids), -1, dtype=np.int32),
            "p_member":       np.zeros(len(sids), dtype=np.float32),
            "cluster_id_str": np.full(len(sids), "", dtype=object),
            "source_catalog": np.full(len(sids), "", dtype=object),
            "n_members": 0, "n_clusters": 0,
        }

    df = pd.read_parquet(path, columns=[
        "gaia_source_id", "cluster_id", "cluster_id_int", "p_member",
        "source_catalog"])
    df["gaia_source_id"] = pd.to_numeric(
        df["gaia_source_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["gaia_source_id"])

    # The parquet's cluster_id_int was factorized across ALL stars (including
    # those not in the alignment master). Keep its integer codes intact —
    # consumers only care that "same int = same cluster" and "int < 0 = none".
    lookup = pd.Series(df["cluster_id_int"].astype(np.int64).values,
                       index=df["gaia_source_id"].values)
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    cluster_id_int = (pd.Series(sids).map(lookup)
                      .fillna(-1).astype(np.int32).to_numpy())

    pmem_lookup = pd.Series(df["p_member"].astype(np.float32).values,
                            index=df["gaia_source_id"].values)
    pmem_lookup = pmem_lookup[~pmem_lookup.index.duplicated(keep="first")]
    p_member = (pd.Series(sids).map(pmem_lookup)
                .fillna(0.0).astype(np.float32).to_numpy())

    name_lookup = pd.Series(df["cluster_id"].astype(str).values,
                             index=df["gaia_source_id"].values)
    name_lookup = name_lookup[~name_lookup.index.duplicated(keep="first")]
    cluster_id_str = (pd.Series(sids).map(name_lookup)
                       .fillna("").astype(str).to_numpy())

    src_lookup = pd.Series(df["source_catalog"].astype(str).values,
                            index=df["gaia_source_id"].values)
    src_lookup = src_lookup[~src_lookup.index.duplicated(keep="first")]
    source_catalog = (pd.Series(sids).map(src_lookup)
                       .fillna("").astype(str).to_numpy())

    matched = int((cluster_id_int >= 0).sum())
    n_clusters = int(np.unique(cluster_id_int[cluster_id_int >= 0]).size)
    print(f"[cluster_membership] {matched:,}/{len(sids):,} stars matched "
          f"({n_clusters:,} clusters)")
    return {
        "cluster_id_int": cluster_id_int,
        "p_member":       p_member,
        "cluster_id_str": cluster_id_str,
        "source_catalog": source_catalog,
        "n_members": matched, "n_clusters": n_clusters,
    }


# ---------------------------------------------------------------------------
# Convenience — all concepts in one call
# ---------------------------------------------------------------------------

def load_all(star_ids: np.ndarray, include_merged: bool = True) -> list[dict]:
    """Returns a flat list of label entries.

    Format per entry: ``{name, y, kind, target_name, source, ...}``
    where ``y`` is a NaN-padded array of len(star_ids).

    Per-survey binarity channels are always emitted (preserves backwards
    compat with the existing fine_tune_summary.json schema). When
    ``include_merged`` is True the strict-union physical-type aggregates
    (``phys_eclipsing``, ``phys_sb2``, ``phys_astrometric``, ``phys_wide``)
    are appended too.
    """
    entries: list[dict] = []
    age = load_age(star_ids); age["name"] = "age"; entries.append(age)
    entries.extend(load_binarity_channels(star_ids))
    if include_merged:
        entries.extend(load_binarity_merged(star_ids))
    inc = load_inclination(star_ids); inc["name"] = "inclination"; entries.append(inc)
    if _ACTIVITY_PATH.exists():
        act = load_activity(star_ids); act["name"] = "activity"; entries.append(act)
    if _VSINI_PATH.exists():
        vs = load_vsini(star_ids); vs["name"] = "vsini"; entries.append(vs)
    return entries
