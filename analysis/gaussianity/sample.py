"""The star sets. Built ONCE from SAMPLE_RUN_DIR, reused verbatim by every arm.

Three tiers, and the tier is carried on every row of summary.csv so no panel can
silently compare arms across samples:

  cross      clean-MS singles with BOTH lamost and apogee present. The mix
             test's fixed 10,213-star set. Signature-consistent in the sense
             that matters for the per-survey lamost/apogee tokens: those two
             blocks are present for every star. Used for all cross-arm claims.
  cross_sig  the largest EXACT 6-bit availability cell inside `cross`. The only
             tier used for the modality-AVERAGED shared token, whose value
             depends on which other blocks a star happens to have.
  block:<m>  clean-MS singles with block m present. Per-block arms only. n and
             the star set differ per block -- stated on every panel.

The clean-singles construction is copied from
analysis/latent_geometry_fourier_latent.py / analysis/fourier_suite/dump_latents.py
(reference singles minus binaries / gold / cluster members / overactive), so the
sample matches the published lattice program rather than approximating it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.gaussianity.config import (
    AGES_PARQUET, BINARIES_PARQUET, CLUSTER_PROB_MIN, CROSS_BLOCKS,
    FEH_ABS_MAX, MASTER_PARQUET, MODS, MS_LOGG_MIN, SAMPLE_RUN_DIR,
    SIGBAL_DUMP, SIG_CELL_MIN_N, TEFF_RANGE, WAVE1A_CAND, ZI_NPZ_NAME)

BINARY_CHANNELS = ("channel_eclipsing_kepler", "channel_eclipsing_tess",
                   "channel_sb1_apogee", "channel_sb2_apogee",
                   "channel_sb2_galah", "channel_sb2_lamost",
                   "channel_astrometric_gaia", "channel_wide_gaia")


def build(ids: np.ndarray | None = None, masks: dict | None = None,
          sidecar_dir=None) -> dict:
    """Return the sample definition. No encoder is touched here.

    Default: the star set and availability masks of SAMPLE_RUN_DIR's raw-token
    npz. `ids` + `masks` (both or neither) apply the IDENTICAL clean-singles
    and tier construction to another star set instead -- e.g. the test-fold
    features of a dump_alignment_features run (smoothctl_geometry), where
    the npz is unavailable. `sidecar_dir` overrides where the sigbal gold dump
    and over-active candidates are read from (default SAMPLE_RUN_DIR)."""
    side = SAMPLE_RUN_DIR if sidecar_dir is None else sidecar_dir
    if ids is None:
        assert masks is None, "pass ids and masks together"
        npz = SAMPLE_RUN_DIR / ZI_NPZ_NAME
        raw = np.load(npz, allow_pickle=True)
        mods = [str(m) for m in raw["mods"]]
        assert mods == MODS, f"unexpected modality order {mods}"
        ids = raw["star_ids"].astype(np.int64)
        masks = {m: raw[f"mask__{m}"].astype(bool) for m in mods}
    else:
        assert masks is not None and sorted(masks) == sorted(MODS), \
            "pass one availability mask per modality"
        npz = None
        ids = np.asarray(ids, np.int64)
        masks = {m: np.asarray(masks[m], bool) for m in MODS}
    N = len(ids)
    assert len(np.unique(ids)) == N, "star_ids are not unique -- dedupe first"

    b = (pd.read_parquet(BINARIES_PARQUET)
         .dropna(subset=["gaia_source_id"]).astype({"gaia_source_id": np.int64})
         .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
         .reindex(ids))
    is_ref = ((b["n_binary_detections"].fillna(0) == 0)
              & b["operational_single"].fillna(False).astype(bool)).to_numpy()
    binary_any = np.any(np.stack([(b[c].fillna(-1) == 1).to_numpy()
                                  for c in BINARY_CHANNELS]), axis=0)

    ages = (pd.read_parquet(AGES_PARQUET)
            .dropna(subset=["gaia_source_id"]).astype({"gaia_source_id": np.int64})
            .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
            .reindex(ids))
    cl = ages["hunt2023_cluster_name"].where(
        ages["hunt2023_membership_prob"].fillna(0) > CLUSTER_PROB_MIN)
    cl = cl.fillna(ages["chronoflow_cluster_name"].where(
        ages["chronoflow_membership_prob"].fillna(0) > CLUSTER_PROB_MIN))

    dump = pd.read_csv(side / SIGBAL_DUMP,
                       usecols=["gaia_source_id", "channel", "class_label"])
    gold = np.isin(ids, dump.loc[(dump["channel"] == "unified_gold") &
                                 (dump["class_label"] == "single"),
                                 "gaia_source_id"].astype(np.int64).to_numpy())
    w1a = np.zeros(N, bool)
    if (side / WAVE1A_CAND).exists():
        c = pd.read_csv(side / WAVE1A_CAND)
        w1a = np.isin(ids, c.loc[(c["direction"] == "over_active") & c["clean"],
                                 "gaia_source_id"].astype(np.int64).to_numpy())
    clean = is_ref & ~(binary_any | gold | cl.notna().to_numpy() | w1a)

    master = (pd.read_parquet(MASTER_PARQUET,
                              columns=["gaia_source_id", "teff", "logg", "feh"])
              .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
              .reindex(ids))
    teff = master["teff"].to_numpy()
    logg = master["logg"].to_numpy()
    feh = master["feh"].to_numpy()
    ms = (np.isfinite(teff) & np.isfinite(logg) & (logg > MS_LOGG_MIN)
          & np.isfinite(feh) & (np.abs(feh) < FEH_ABS_MAX))
    clean_ms = (clean & ms & (teff >= TEFF_RANGE[0]) & (teff < TEFF_RANGE[1]))

    # ---- tiers ------------------------------------------------------------
    cross = clean_ms.copy()
    for m in CROSS_BLOCKS:
        cross &= masks[m]
    rows_cross = np.where(cross)[0]

    # exact 6-bit availability signature inside `cross`
    sig_mat = np.stack([masks[m][rows_cross] for m in MODS], axis=1)
    codes = sig_mat @ (1 << np.arange(len(MODS)))
    uniq, cnt = np.unique(codes, return_counts=True)
    order = np.argsort(-cnt)
    top_code, top_n = int(uniq[order[0]]), int(cnt[order[0]])
    rows_cross_sig = rows_cross[codes == top_code]
    sig_name = "+".join(m for j, m in enumerate(MODS) if top_code >> j & 1)
    sig_table = pd.DataFrame({
        "signature": ["+".join(m for j, m in enumerate(MODS) if int(u) >> j & 1)
                      for u in uniq[order]],
        "n": cnt[order],
        "frac": cnt[order] / len(rows_cross)})

    blocks = {m: np.where(clean_ms & masks[m])[0] for m in MODS}

    # availability drift along Teff inside `cross` -- the contamination the mix
    # test found on the 46k set. Reported, not assumed absent.
    tc = teff[rows_cross]
    drift = {m: float(np.corrcoef(tc, masks[m][rows_cross].astype(float))[0, 1])
             if masks[m][rows_cross].std() > 0 else 0.0 for m in MODS}

    return dict(
        ids=ids, masks=masks, teff=teff, logg=logg, feh=feh,
        clean=clean, clean_ms=clean_ms, rows_cross=rows_cross, rows_cross_sig=rows_cross_sig,
        cross_sig_name=sig_name, cross_sig_n=top_n, cross_sig_usable=
        top_n >= SIG_CELL_MIN_N, sig_table=sig_table, blocks=blocks,
        teff_drift_cross=drift, n_clean_ms=int(clean_ms.sum()), npz=npz)


def describe(S: dict) -> str:
    lines = [f"clean-MS singles: {S['n_clean_ms']:,}",
             f"tier `cross` (clean-MS & lamost & apogee): {len(S['rows_cross']):,}",
             f"tier `cross_sig` (largest exact signature `{S['cross_sig_name']}`): "
             f"{S['cross_sig_n']:,}"
             f"{'' if S['cross_sig_usable'] else '  [BELOW MIN -- not used]'}"]
    for m in MODS:
        lines.append(f"tier `block:{m}`: {len(S['blocks'][m]):,}")
    lines.append("Teff-availability drift inside `cross` (Pearson r): "
                 + ", ".join(f"{m} {S['teff_drift_cross'][m]:+.3f}" for m in MODS))
    return "\n".join(lines)
