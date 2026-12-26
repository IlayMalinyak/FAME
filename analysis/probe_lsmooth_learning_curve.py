#!/usr/bin/env python3
"""L_smooth ablation measured by a FROZEN linear probe, swept over train size.

WHY THIS EXISTS
---------------
Every downstream comparison of `..._s1` (L_smooth on) against `..._s1_nosmooth`
so far used `unfrozen_tx`, which fine-tunes the alignment bottleneck end to end.
That head can rebuild whatever the alignment loss failed to deposit in the
latent, so two very different representations converge to the same score -- the
`both` and `shared_mean` fine-tunes both came out flat (|dR2| <= 0.013) while a
ridge on the frozen latent shows gaps of 0.2+ on the same encoders. The
fine-tune was measuring head capacity, not the encoder.

A ridge cannot do that. It measures what is LINEARLY PRESENT, which is what an
alignment-loss ablation is supposed to change.

THE TRAIN-SIZE SWEEP
--------------------
A better-organised latent should pay off most when labels are scarce: if
L_smooth genuinely buys a smoother, lower-complexity manifold, the control
should need fewer labelled stars to reach a given R2. The gap as a function of
n_train is therefore the quantity of interest, not the gap at n_train = max.

THE SEED TWIN IS NOT OPTIONAL
-----------------------------
`..._pat60_s2` is L_smooth ON with a different init. It is included as a third
encoder on every single point of the sweep, and `delta_seed` is reported beside
`delta_abl` everywhere. This is load-bearing: in the first pass of this probe
the [Fe/H] gap looked like a headline result (+0.224 on the 64-d shared token)
until the seed twin landed at 0.2756 -- next to the ABLATION, not the control --
revealing 83% of it as init drift. Never quote a delta from this script without
its `ratio` column.

WHAT IS HELD FIXED
------------------
All three encoders export `features_test.npz` over the SAME 144,974 star_ids
with the same presence masks and the same catalog block (asserted at load). The
test set, the training subsamples and the target vector are drawn ONCE per
(target, n_train, repeat) and reused across encoders, so every comparison is
paired. Deltas are paired differences, which is far more sensitive than
differencing two independent means.

Targets come from the project's own loaders in evaluation/fine_tune/datasets.py,
so `age`/`activity`/`vsini`/`binarity` here are the same label definitions the
fine-tune benchmarks use -- not re-derived approximations. Catalog targets
(teff/logg/feh/RUWE) are read from the feature file's own catalog block.

  teff and logg are the coordinates the smoothness graph is built in
  (`smoothness_ref_labels = ['teff','logg']`, confirmed in both configs), so a
  control win on those two is PARTLY BY CONSTRUCTION -- the loss makes z_star a
  smooth function of them, hence linearly decodable. They are kept as a positive
  control, not as evidence. RUWE, Prot, plx, kmag_abs and the four downstream
  targets are the informative ones.

Usage
-----
    python analysis/probe_lsmooth_learning_curve.py                  # full grid
    python analysis/probe_lsmooth_learning_curve.py --quick          # smoke
    python analysis/probe_lsmooth_learning_curve.py --targets age,binarity
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from util.paths import FAME_OUT

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "multimodal_alignment" / "evaluation" / "fine_tune"))

LOGS = Path(FAME_OUT) / "multimodal_alignment" / "logs"
STEM = "align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60"
ENCODERS = {
    "control": f"{STEM}_s1",            # L_smooth = 1.0, seed 1
    "ablation": f"{STEM}_s1_nosmooth",  # L_smooth = 0.0, seed 1  <- the ablation
    "seedtwin": f"{STEM}_s2",           # L_smooth = 1.0, seed 2  <- the null
}
# The three above are the L_smooth ablation's own frame and are referenced by
# name throughout (delta_abl / delta_seed / the ratio gate). Anything added via
# --add-encoders is carried generically alongside them.
_BUILTIN_ENC = ("control", "ablation", "seedtwin")

# Populated from --seed-twins: {encoder: its own seed twin}. Lets each added
# architecture be judged against ITS OWN init noise instead of the adopted
# arm's, which is the only denominator the builtin `delta_seed` provides.
SEED_TWINS: dict[str, str] = {}

# n_train grid. Deliberately log-spaced and starting very small: the hypothesis
# under test is that the gap OPENS in the low-label regime.
N_GRID = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
N_REPEATS = 10          # subsample draws per (target, n_train)
TEST_FRAC = 0.25        # held out once per target, shared by every point
ALPHAS = np.logspace(-4, 6, 41)
MIN_TEST = 200

# 🐞 `pooled_residual` IS A MASKED MEAN OVER MODALITIES, not a concatenation
# (dump_alignment_features.py:252 -> _pool_masked_mean). Averaging is defensible
# for `shared`, whose tokens the VICReg invariance term trains to be
# interchangeable across modalities; it is close to a WORST CASE for `residual`,
# whose tokens are trained to be modality-SPECIFIC. The fine-tune head never does
# this -- AgeTransformer builds one (shared, residual) token pair per modality and
# attends over them.
#
# So `shared+resid256` is a lossy 256-d SUMMARY, not the full latent. The full
# latent is 6 x (64 + 192) = 1,536 d, which is what `full_latent1536` below
# reconstructs and what the downstream head actually consumes. Any claim about
# the residual stream should be read off the concatenated view, not the mean.
# Ridge cost scales as n*d^2, so the 1,536-d view is ~23x the combined cost of
# the three pooled views. Capping its n-grid keeps a full sweep to ~1 h instead
# of ~17 h; the capped points are the ones dominated by seed noise anyway (at
# n=200 the seed twin BEAT the control by 0.086 R2 on age), and the 20k point is
# already the flat end of every curve.
VIEW_MAX_N = {"full_latent1536": 20000}

# ---- native-modality drop -------------------------------------------------
# activity and vsini labels are MEASURED FROM modalities that are in the latent:
# logRpHKcl is a LAMOST Ca II H&K index (build_activity_dataset.py:5, "NATIVELY a
# LAMOST-only measurement") and vsini is GALAH DR4 + APOGEE DR17. Because labels
# only exist where those instruments observed, coverage inside the labelled
# subset is ~100% -- LAMOST is present for 35,793/35,793 activity stars. So the
# plain panels largely measure "can a linear map re-read the index out of the
# embedding of the instrument that measured it".
#
# The `_nonative` view drops those modality blocks from the concatenated latent.
# Dropping is equivalent to zeroing for a ridge (a zeroed column is constant and
# contributes nothing after standardisation) and avoids degenerate columns.
#
# ⚠️ THIS IS AN UPPER BOUND, NOT A MASKED RUN. The shared tokens were produced by
# cross-attention over ALL present modalities, so LAMOST information has already
# propagated into gaia's and TESS's shared tokens before anything is dropped.
# This removes the direct path, not the leaked one. It is therefore NOT
# comparable to the fine-tune's `LAMOST-out` / `no-spectra` arms, which mask at
# the input and re-run the encoder. Deliberate: a linear probe should interrogate
# one FROZEN representation, and re-encoding would produce a different model
# rather than a different readout.
NATIVE_MODS = {"activity": ("lamost",), "vsini": ("apogee", "galah")}

MODS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]
_PERMOD = tuple([f"shared__{m}" for m in MODS] + [f"residual__{m}" for m in MODS])

VIEWS = {
    "shared64": ("pooled_shared",),
    "resid192": ("pooled_residual",),
    "shared+resid256": ("pooled_shared", "pooled_residual"),
    "full_latent1536": _PERMOD,
}

# ---------------------------------------------------------------- baselines
# Reference levels, so the with/without-L_smooth gap has a zero-point instead of
# floating free. Both are evaluated on the SAME test split and the SAME training
# subsamples as the encoders, inside the same loop -- that pairing is the whole
# reason they live here rather than in a separate script.
#
# 🔑 DIMENSION MATCHING. Every LEARNED representation in a panel is probed at the
# SAME width as the encoder view it is drawn against -- 64 d against `shared64`,
# 192 against `resid192`, 256 against `shared+resid256`. A fixed-256 baseline was
# wrong on the shared-only figure: the encoder got 64 columns and the reference
# got 4x that, so the panel confounded "alignment reorganises information" with
# "one side is wider". PCA components are nested, so the first d components of
# one 256-component fit ARE the d-component fit -- the match costs no extra
# fitting, only a slice.
#
#   zi_pca     the PRE-ALIGNMENT floor: the six frozen unimodal encoder outputs
#              (5,888 d) + the 13-d aux block + the 6 presence masks, PCA-reduced
#              to the view width. Fit on the TRAINING POOL ONLY -- fitting on all
#              stars would leak the test fold through the projection.
#              NOT a supervised baseline: SSL-pretrained but unaligned.
#   sup_embed  the END-TO-END SUPERVISED representation, same treatment.
#
# `catalog6` is deliberately NOT dimension-matched: it is 5-6 real measured
# columns and cannot be widened. It is a "what you already have" reference, not a
# matched control, and should be described that way.
#   catalog6   classical stellar parameters. The reference an astronomer asks
#              for: can the latent beat the catalog numbers you already have?
#              Circular for the teff/logg/feh panels, so it is only built for
#              the science targets.
#
# The raw caches are TASK-SPECIFIC -- each was extracted on exactly its own
# labelled set (age 55,279 / activity 35,793 / vsini 10,612, verified equal to
# n_labelled), so baselines exist only for these three targets. The bottom-row
# diagnostic panels keep two curves.
# Frozen per-modality z_i (the pre-alignment baseline). ONE cache for every
# target: `probe_raw_tokens.npz`, dumped over the probe's own 144,974 stars by
# analysis/dump_probe_zi_tokens.py.
#
# WHY NOT the per-task caches (age_raw_tokens_tars / activity_raw_tokens /
# vsini_raw_tokens) that used to be listed here. They only exist for those three
# targets, so Teff / log g / [Fe/H] / plx / RUWE had NO z_i curve at all -- the
# panels were blank by construction, not by choice. Their union covers just 66%
# of the probe stars and they were built on different star universes, so
# stitching them would mix provenance across panels of the SAME figure.
#
# Verified equivalent on shared stars: max|diff| = 1.95e-3 (2^-9) and 2.44e-4
# (2^-12) against the old caches -- float16 ULPs. The task caches store float16,
# this one float32; `aux` is bit-identical. Same z_i, better precision, full
# coverage.
RAW_CACHE: dict[str, str] = {}
RAW_CACHE_DEFAULT = "probe_raw_tokens.npz"
# 🔑 WHERE THE zi_pca CACHE COMES FROM, AND WHY IT IS NOT ENCODERS["control"].
# zi_pca is the PRE-ALIGNMENT floor: frozen per-modality z_i, identical for
# every alignment run. Reading it from ENCODERS["control"] was fine while
# control was always the adopted run, but --control-run repoints that at an
# arm which has no *_raw_tokens.npz -- so the floor was silently dropped from
# every target and the ladder figure lost its "pre-alignment z_i" curve.
# Pin it to the adopted run, which is where the caches live.
ZI_CACHE_RUN = f"{STEM}_s1"
CATALOG6 = ["teff", "logg", "feh", "plx", "RUWE", "kmag_abs"]
PCA_DIM = 256

# sup_embed: the END-TO-END SUPERVISED baseline. ONE model trained from raw data
# on the label, then FROZEN and probed here exactly like the encoders -- same
# ridge, same folds, same subsamples. Written by
# multimodal_alignment/baselines/extract_supervised_features.py.
#
# ⚠️ ITS LABEL BUDGET IS NOT THE X-AXIS. The representation was fit with the FULL
# training fold (~196k activity labels); only the linear readout on top varies
# with n_train. So this curve is an upper REFERENCE for "how good is a
# representation built directly for this task", NOT a like-for-like competitor on
# the label-efficiency axis. Say so wherever it is plotted.
#
# Leakage is handled upstream: the model is trained with --exclude-star-ids fed
# from this script's --dump-test-ids, so the probe's test stars are unseen.
# ONE file for every target: the supervised model is a single frozen
# representation, extracted over the PROBE's own 144,974 stars (not the activity
# split, which covers only 20-37% of the other targets and would have been
# skipped by the coverage guard).
#
# ⚠️ FOR EVERY TARGET EXCEPT ACTIVITY THIS IS A **TRANSFER** PROBE, NOT A
# SUPERVISED BASELINE. The model was trained on logRpHKcl only. "How well does a
# representation trained supervised on activity carry age / Teff / vsini" is a
# real and interesting question, but it is NOT "the supervised baseline for age".
# A per-task supervised baseline needs a per-task frozen split
# (freeze_activity_split.py is activity-specific) and its own training run.
#
# ⚠️ Mild transfer leakage on AGE specifically: the exclusion list only held out
# the ACTIVITY probe test stars, so the model did see the activity labels of
# stars in the age probe's test fold -- and activity is an age proxy. It never
# saw an age label. Flag it; do not treat the age number as clean.
# ONE MODEL PER LABEL. Each target's sup_embed comes from the model trained on
# THAT label -- a model trained on logRpHKcl probed for age is a TRANSFER result,
# not a supervised baseline for age.
#
# 🔑 These are the PROBESET extractions, not the ones the sbatch writes. The
# supervised splits are probe-DISJOINT by construction, so the sbatch's
# `--folds train,cal,test` pass covers exactly the stars the probe does NOT use.
# A second extraction over `probeset_master.parquet` (the probe's own 144,974
# stars, label-independent) is what the probe needs. Training never saw them --
# that is the point -- so this is evaluation-only inference.
SUP_FEATURES = {
    t: f"supervised_label_efficiency/{t}/supervised_features_probe.npz"
    for t in ("age", "activity", "vsini")
}
# ⚠️ NOT `supervised_features_probeset.npz`. That name exists under activity/ and
# comes from a checkpoint that trained on all-zero inputs (no has_* columns -> every
# modality marked absent). The `_probe` files come from one model
# per label, each verified `exclude_star_ids: dropped 0`.
# teff/logg/feh deliberately absent: they are catalog parameters, not downstream
# tasks, and no supervised model was trained for them.


# --------------------------------------------------------------------- ridge
def ridge_loocv(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray,
                alphas: np.ndarray) -> np.ndarray:
    """Ridge with alpha chosen by EXACT leave-one-out CV on the training set.

    LOO is used instead of a held-out validation split because the small end of
    the sweep (n_train = 50) cannot spare 20% of its rows for alpha selection --
    a bad alpha there would masquerade as a bad representation, which is exactly
    the effect we are trying to measure.

    For ridge the LOO residual has a closed form, r_i / (1 - h_ii), and both the
    fit and the leverages follow from one SVD of the standardised design, so all
    ``alphas`` are evaluated for the price of a single decomposition.

    Returns test-set predictions for the selected alpha.
    """
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xs = (Xtr - mu) / sd
    Xt = (Xte - mu) / sd
    ym = ytr.mean()
    yc = ytr - ym

    # LAPACK's default divide-and-conquer driver (gesdd) does not always
    # converge on the wide, near-collinear full_latent1536 design ('SVD did not
    # converge' on the activity cell at n=1000).
    # gesvd is the slower QR-based driver and is robust where gesdd is not; it
    # returns the same decomposition, so nothing downstream changes.
    try:
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd as _svd
        print("    [svd] gesdd failed -> retrying with gesvd", flush=True)
        U, s, Vt = _svd(np.asarray(Xs, dtype=np.float64),
                        full_matrices=False, lapack_driver="gesvd")
    s2 = s ** 2
    Uty = U.T @ yc                                    # [k]
    U2 = U ** 2                                       # [n,k]

    best_err, best_a = np.inf, alphas[-1]
    for a in alphas:
        f = s2 / (s2 + a)                             # [k] shrinkage factors
        yhat = U @ (f * Uty)                          # fitted values
        h = U2 @ f                                    # leverages h_ii
        # GUARD. When n_train <= dim the design is underdetermined; for small
        # alpha h_ii -> 1, the LOO ratio divides by ~0 and the criterion becomes
        # numerically meaningless -- it can select an alpha that interpolates the
        # training set. Observed live at n_train=200 on the 256-d view: the seed
        # twin scored R2 = -1.59 where the control scored +0.47, and plx scored
        # -1.52, i.e. alpha-selection artefacts masquerading as encoder
        # differences. Bounding max leverage alone was NOT enough.
        #
        # sum(f) is the effective degrees of freedom of the ridge fit. Requiring
        # it to stay under n/2 keeps the model well-posed at every point of the
        # sweep, which matters because the low-n end is the regime under test --
        # a fit that explodes at n=200 would read as "this encoder needs more
        # labels" when it only means the probe was mis-regularised.
        if f.sum() > 0.5 * len(yc):
            continue
        denom = 1.0 - h
        err = float(np.mean(((yc - yhat) / denom) ** 2))
        if err < best_err:
            best_err, best_a = err, a

    w = Vt.T @ ((s / (s2 + best_a)) * (U.T @ yc))
    return Xt @ w + ym


def r2_score(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    if ss <= 0:
        return np.nan
    return 1.0 - float(((y - p) ** 2).sum()) / ss


def auc_score(y, p):
    """Rank AUC. The probe is a least-squares fit to the 0/1 label; AUC only
    needs the score ORDER, so the linear fit is a valid ranker and we avoid a
    slow iterative logistic solve inside a 10-repeat sweep."""
    y = np.asarray(y).astype(int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# -------------------------------------------------------------------- targets
CATALOG_TARGETS = ("teff", "logg", "feh", "plx", "RUWE")


def build_targets(feat, want: list[str], catalog: tuple[str, ...] = CATALOG_TARGETS) -> dict:
    """target name -> dict(y=..., kind='regression'|'binary', note=str).

    ``catalog`` selects which of the always-on catalog controls to build. It
    exists so the sweep can be SPLIT ACROSS JOBS: these five are unconditional
    by default, so `--targets age` still costs six targets, and the whole grid
    runs ~5 h -- longer than the 4 h spot preemption-exempt window, with no
    checkpointing anywhere in this script. Pass an empty tuple to skip them.
    """
    import datasets as D  # evaluation/fine_tune/datasets.py

    sids = feat["star_ids"]
    labels = list(feat["catalog_labels"])
    cat = feat["catalog"]
    out: dict[str, dict] = {}

    def cat_target(name, note=""):
        if name not in labels or name not in catalog:
            return
        out[name] = dict(y=cat[:, labels.index(name)].astype(np.float64),
                         kind="regression", note=note)

    cat_target("teff", "GRAPH COORDINATE -- positive control, partly tautological")
    cat_target("logg", "GRAPH COORDINATE -- positive control, partly tautological")
    cat_target("feh", "not a graph coordinate; 83% seed drift in the first pass")
    cat_target("plx", "")
    cat_target("RUWE", "astrometric excess noise ~ unresolved binarity")

    if "age" in want:
        a = D.load_age(sids)
        out["age"] = dict(y=np.asarray(a["y"], float), kind="regression",
                          note=f"log10(age/Gyr), {a['source']}")
    if "logprot" in want:
        a = D.load_logprot(sids)
        out["logprot"] = dict(y=np.asarray(a["y"], float), kind="regression",
                              note="log10(Prot/d), full ages_dataset")
    if "activity" in want:
        a = D.load_activity(sids)
        out["activity"] = dict(y=np.asarray(a["y"], float), kind="regression",
                               note="logRpHKcl")
    if "vsini" in want:
        a = D.load_vsini(sids)
        out["vsini"] = dict(y=np.asarray(a["y"], float), kind="regression",
                            note="log10(vsini)")
    if "binarity" in want:
        chans = D.load_binarity_merged(sids)
        for ch in chans:
            y = np.asarray(ch["y"], float)
            nm = f"bin_{ch.get('name', ch.get('channel', '?'))}"
            # channels are {-1,0,1} with -1 = unlabelled -> NaN
            y = np.where(y < 0, np.nan, y)
            if np.nansum(y == 1) < 100 or np.nansum(y == 0) < 100:
                continue
            out[nm] = dict(y=y, kind="binary", note=ch.get("note", ""))

    return {k: v for k, v in out.items() if k in want or k in catalog
            or k.startswith("bin_")}


# ----------------------------------------------------------------------- main
def build_baselines(feat, target, sids_ok, pool, seed):
    """Baseline feature matrices for one target, rows aligned to the target's
    finite-label subset. Returns {} when the target has no raw cache.

    ``pool`` indexes rows of the returned matrices that are OUTSIDE the test
    fold; the PCA is fit on those only.
    """
    from sklearn.decomposition import PCA

    out = {}
    labels = list(feat["catalog_labels"])
    cat = feat["catalog"]

    # --- catalog6: classical parameters, pool-median imputed ---------------
    # Drop the target from its own predictor set. Without this the diagnostic
    # panels score exactly 1.000 (teff predicting teff) and the "can classical
    # parameters do this?" reference silently becomes an identity map.
    cols = [c for c in CATALOG6 if c in labels and c != target]
    if cols:
        C = np.stack([cat[:, labels.index(c)] for c in cols], axis=1).astype(np.float64)
        C = C[sids_ok]
        med = np.nanmedian(C[pool], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        C = np.where(np.isfinite(C), C, med)
        out["catalog6"] = C

    # --- sup_embed: the frozen end-to-end supervised representation --------
    fs = SUP_FEATURES.get(target)
    if fs is not None and (LOGS / fs).exists():
        from sklearn.decomposition import PCA as _PCA
        sz = np.load(LOGS / fs, allow_pickle=True)
        spos = pd.Series(np.arange(len(sz["star_ids"])), index=sz["star_ids"])
        spos = spos[~spos.index.duplicated(keep="first")]
        srow = pd.Series(feat["star_ids"][sids_ok]).map(spos)
        shave = srow.notna().to_numpy()
        if shave.mean() >= 0.5:
            E = np.asarray(sz["embed"])[srow.fillna(0).astype(int).to_numpy()]
            E = E.astype(np.float64)
            E[~shave] = 0.0
            # DEGENERATE-BLOCK GUARD. Coverage is not content: a supervised run
            # that trained on all-zero inputs still writes a full-length,
            # fully-covered feature file, and the probe happily returned a
            # sup_embed curve of R2 ~ -0.0002 from it. Refuse a block with no
            # variance rather than publish a null as a baseline.
            if not np.isfinite(E).any() or float(E.std()) < 1e-8:
                print(f"[baseline] {target}: sup features are DEGENERATE "
                      f"(std={float(E.std()):.2e}) -- skipping sup_embed. "
                      f"Re-run the supervised job; the file on disk is stale.")
                E = None
        if shave.mean() >= 0.5 and E is not None:
            sp = _PCA(n_components=min(PCA_DIM, E.shape[1], len(pool)),
                      svd_solver="randomized", random_state=seed).fit(E[pool])
            out["sup_embed"] = sp.transform(E)
            print(f"[baseline] {target}: sup_embed from {E.shape[1]}d "
                  f"(cover={shave.mean():.3f})")
        else:
            print(f"[baseline] {target}: sup features cover only "
                  f"{shave.mean():.3f} -- skipping sup_embed")

    # --- zi_pca: the pre-alignment floor --------------------------------
    fn = RAW_CACHE.get(target, RAW_CACHE_DEFAULT)
    if fn is None:
        return out
    path = LOGS / ZI_CACHE_RUN / fn      # NOT ENCODERS["control"] -- see ZI_CACHE_RUN
    if not path.exists():
        print(f"[baseline] {target}: no raw cache at {path}, skipping zi_pca")
        return out

    z = np.load(path, allow_pickle=True)
    mods = list(z["mods"])
    want = feat["star_ids"][sids_ok]
    pos = pd.Series(np.arange(len(z["star_ids"])), index=z["star_ids"])
    pos = pos[~pos.index.duplicated(keep="first")]
    row = pd.Series(want).map(pos)
    have = row.notna().to_numpy()
    if have.sum() < 0.5 * len(want):
        print(f"[baseline] {target}: raw cache covers only {have.sum()}/{len(want)}"
              f" -- skipping zi_pca rather than imputing most of it")
        return out
    ri = row.fillna(0).astype(int).to_numpy()

    blocks = [np.asarray(z["z__" + m][ri], dtype=np.float32) for m in mods]
    blocks.append(np.asarray(z["aux"][ri], dtype=np.float32))
    # presence is information the aligned model also had -- withholding it would
    # handicap the baseline rather than make it fair
    blocks.append(np.stack([z["mask__" + m][ri] for m in mods], axis=1).astype(np.float32))
    X = np.concatenate(blocks, axis=1)
    X[~have] = 0.0

    p = PCA(n_components=min(PCA_DIM, X.shape[1], len(pool)),
            svd_solver="randomized", random_state=seed).fit(X[pool])
    out["zi_pca"] = p.transform(X).astype(np.float64)
    print(f"[baseline] {target}: zi_pca from {X.shape[1]}d "
          f"(evr={p.explained_variance_ratio_.sum():.3f}, "
          f"cover={have.mean():.3f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(FAME_OUT) / "multimodal_alignment" / "logs"
                                         / f"{STEM}_s1" / "lsmooth_probe"))
    ap.add_argument("--targets", default="age,activity,vsini,binarity,logprot")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--quick", action="store_true",
                    help="tiny grid for a smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-view-cap", action="store_true",
                    help="run every view to the largest n the labels allow (drops the VIEW_MAX_N cost cap)")
    ap.add_argument("--dump-test-ids", default=None,
                    help="write {target: [gaia_source_id]} of the held-out test "
                         "fold to this JSON and exit. Feed it to the supervised "
                         "baseline's --exclude-star-ids so a model that will be "
                         "probed here can never train on what it is scored on.")
    ap.add_argument("--dump-subsamples", default=None,
                    help="write the EXACT training subsample of every "
                         "(target, n_train, rep) -- star ids AND label values -- "
                         "plus the test fold, to this .npz. This is what makes a "
                         "PAIRED supervised comparison possible: an end-to-end "
                         "model retrained on exactly these stars consumes exactly "
                         "n_train labels, so it can share the x-axis with the "
                         "frozen-probe curves instead of being an upper "
                         "reference fit on the full fold. The draws come from the "
                         "same `rng_master` stream the scoring loop uses, so a "
                         "dump run and a scoring run with the SAME "
                         "--targets/--catalog-targets/--seed/--repeats/grid "
                         "produce identical subsamples. Labels are dumped "
                         "alongside the ids so the supervised arm cannot pick up "
                         "a different label revision than the probe scored.")
    ap.add_argument("--dump-only", action="store_true",
                    help="with --dump-subsamples: draw and record but skip all "
                         "ridge fitting, then exit. Cheap (minutes). The RNG "
                         "stream is untouched by this flag -- only the work "
                         "AFTER each draw is skipped -- so the dumped "
                         "subsamples are bit-identical to a full run's.")
    ap.add_argument("--seed-twins", default="",
                    help="comma list of name=twin_name pairing an --add-encoders "
                         "entry with ITS OWN seed twin, e.g. "
                         "'naive_vicreg=naive_vicreg_s2'. Both must be present "
                         "in --add-encoders. Without this, ratio_<name> is "
                         "divided by the ADOPTED arm's delta_seed, which is a "
                         "different architecture's init noise -- the exact "
                         "mistake that once made an init-drift artefact look "
                         "like a +0.224 headline result.")
    ap.add_argument("--catalog-targets", default=",".join(CATALOG_TARGETS),
                    help="which always-on catalog controls to build "
                         f"(subset of {list(CATALOG_TARGETS)}); pass '' to skip "
                         "them entirely. They are unconditional by default, so "
                         "`--targets age` really costs SIX targets. Splitting "
                         "them off is what lets the sweep run as an sbatch array "
                         "whose pieces each finish inside the 4 h spot "
                         "preemption-exempt window -- this script has no "
                         "checkpoint/resume, so a preempted 5 h run loses "
                         "everything and requeues from zero.")
    ap.add_argument("--control-run", default="",
                    help="run dir to use as the `control` encoder instead of "
                         "the built-in adopted one. Default (empty) keeps "
                         f"ENCODERS['control'] unchanged so every published "
                         "result reproduces. Use to swap in a different FAME "
                         "checkpoint while every other arm -- ablation, "
                         "seedtwin, zi_pca, naive_*, sup_* -- stays byte "
                         "identical (verified: the feature files share "
                         "star_ids, catalog and finite pattern, so all sample "
                         "masks and RNG draws are unaffected).")
    ap.add_argument("--add-encoders", default="",
                    help="comma list of EXTRA encoders as name=<run-dir basename>, "
                         "probed alongside control/ablation/seedtwin on every "
                         "point of the sweep and reported in the same paired "
                         "frame. Written for the cross-OBJECTIVE comparison "
                         "(naive VICReg / naive JEPA vs the adopted encoder). "
                         "Those run dirs need features_permod/features_test.npz "
                         "over the SAME star_ids (dump_alignment_features.py "
                         "--save-per-modality). Only dimension-matched views "
                         "survive -- see the width guards in main().")
    ap.add_argument("--views", default="",
                    help="comma-separated subset of the view names to run "
                         "(default: all available)")
    ap.add_argument("--no-baselines", action="store_true",
                    help="skip the zi_pca / catalog6 reference curves")
    args = ap.parse_args()

    want = [t.strip() for t in args.targets.split(",") if t.strip()]
    n_grid = [200, 2000, 20000] if args.quick else N_GRID
    if args.no_view_cap:
        VIEW_MAX_N.clear()
    repeats = 3 if args.quick else args.repeats

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.control_run:
        print(f"[load] control OVERRIDE: {ENCODERS['control']} -> {args.control_run}")
        ENCODERS["control"] = args.control_run

    if args.add_encoders:
        for spec in args.add_encoders.split(","):
            spec = spec.strip()
            if not spec:
                continue
            if "=" not in spec:
                raise SystemExit(f"[fatal] --add-encoders needs name=run_dir, got {spec!r}")
            name, run = (s.strip() for s in spec.split("=", 1))
            if name in ENCODERS:
                raise SystemExit(f"[fatal] --add-encoders would clobber built-in "
                                 f"encoder {name!r}; pick another name")
            ENCODERS[name] = run
        print(f"[load] extra encoders: "
              f"{ {k: v for k, v in ENCODERS.items() if k not in ('control','ablation','seedtwin')} }")

    for spec in (s.strip() for s in args.seed_twins.split(",")):
        if not spec:
            continue
        if "=" not in spec:
            raise SystemExit(f"[fatal] --seed-twins needs name=twin, got {spec!r}")
        name, twin = (s.strip() for s in spec.split("=", 1))
        for who in (name, twin):
            if who not in ENCODERS:
                raise SystemExit(f"[fatal] --seed-twins references {who!r}, which "
                                 f"is not in ENCODERS ({sorted(ENCODERS)}); add it "
                                 f"with --add-encoders first")
        SEED_TWINS[name] = twin
    if SEED_TWINS:
        print(f"[load] seed twins: {SEED_TWINS}")

    print("[load] feature files")

    def _feat(run):
        """Prefer the per-modality export; fall back to the pooled-only one.

        `features_permod/` was written later for the two short exports, so all
        three encoders now carry shared__*/residual__*. Falling back keeps the
        script runnable on a run dir that only has the old file, but the
        `full_latent1536` view is then silently unavailable -- reported below.
        """
        pm = LOGS / run / "features_permod" / "features_test.npz"
        return np.load(pm if pm.exists() else LOGS / run / "features" /
                       "features_test.npz", allow_pickle=True)

    F = {k: _feat(v) for k, v in ENCODERS.items()}

    ref = F["control"]
    for k, z in F.items():
        assert np.array_equal(z["star_ids"], ref["star_ids"]), f"{k}: star set differs"
        assert np.allclose(np.nan_to_num(z["catalog"], nan=-999),
                           np.nan_to_num(ref["catalog"], nan=-999)), f"{k}: catalog differs"
    print(f"[load] {len(ref['star_ids'])} stars, {len(F)} encoders, star sets identical")

    # Drop any view whose columns are missing from ANY encoder -- a view present
    # for some encoders only would silently compare different things.
    for vname, cols in list(VIEWS.items()):
        missing = {k for k, z in F.items() if any(c not in z.files for c in cols)}
        if missing:
            print(f"[load] view '{vname}' unavailable for {sorted(missing)} -> dropped")
            VIEWS.pop(vname)

    # 🔑 WIDTH GUARDS -- only bite once --add-encoders brings in a DIFFERENT
    # ARCHITECTURE, which the original three (all 64+192) never did.
    #   a. A d_res=0 encoder (naive VICReg/JEPA) still HAS residual__<mod> keys,
    #      they are just (N, 0). The presence check above cannot see that, so
    #      `resid192` would survive as a 0-column design matrix.
    #   b. `shared64` is 64-d for the perceiver encoders and 256-d for the naive
    #      ones. Probing those against each other compares capacity, not
    #      organisation -- exactly the confound this script exists to avoid.
    # `full_latent1536` is unaffected: 6x(64+192) == 6x(256+0) == 1536, which is
    # the whole point of the naive baselines' capacity matching.
    for vname, cols in list(VIEWS.items()):
        widths = {k: sum(int(F[k][c].shape[1]) for c in cols) for k in F}
        if any(w == 0 for w in widths.values()):
            zero = sorted(k for k, w in widths.items() if w == 0)
            print(f"[load] view '{vname}' is ZERO-WIDTH for {zero} -> dropped")
            VIEWS.pop(vname)
        elif len(set(widths.values())) > 1:
            print(f"[load] view '{vname}' width differs across encoders "
                  f"({widths}) -> dropped (not dimension-matched)")
            VIEWS.pop(vname)
    if args.views:
        want_v = {v.strip() for v in args.views.split(",") if v.strip()}
        for vname in list(VIEWS):
            if vname not in want_v:
                VIEWS.pop(vname)
        unknown = want_v - set(VIEWS)
        if unknown:
            raise SystemExit(f"[fatal] unknown/unavailable views: {sorted(unknown)}")
    print(f"[load] views: {list(VIEWS)}")

    cat_want = tuple(t.strip() for t in args.catalog_targets.split(",") if t.strip())
    unknown_cat = set(cat_want) - set(CATALOG_TARGETS)
    if unknown_cat:
        raise SystemExit(f"[fatal] unknown --catalog-targets: {sorted(unknown_cat)} "
                         f"(choose from {list(CATALOG_TARGETS)})")
    targets = build_targets(ref, want, catalog=cat_want)
    if not targets:
        raise SystemExit("[fatal] no targets selected -- check --targets / "
                         "--catalog-targets")
    print(f"[targets] {list(targets)}")

    if args.dump_only and not args.dump_subsamples:
        raise SystemExit("[fatal] --dump-only is meaningless without "
                         "--dump-subsamples")
    if args.dump_test_ids and args.dump_subsamples:
        # --dump-test-ids short-circuits each target BEFORE the draw loop, so
        # the combination would silently write an empty subsample file.
        raise SystemExit("[fatal] --dump-test-ids and --dump-subsamples are "
                         "mutually exclusive (the former exits the target loop "
                         "before any subsample is drawn). The subsample file "
                         "already carries the test fold.")

    # In dump-only mode nothing is fitted, so materialising every view for every
    # encoder (tens of GB of float64) is pure waste. The RNG stream does not
    # depend on it.
    X = ({} if args.dump_only else
         {k: {v: np.concatenate([F[k][c] for c in cols], axis=1).astype(np.float64)
              for v, cols in VIEWS.items()} for k in F})

    rng_master = np.random.RandomState(args.seed)
    rows = []
    test_ids: dict[str, list] = {}
    sub_store: dict[str, np.ndarray] = {}
    t0 = time.time()

    for tname, tinfo in targets.items():
        y_all = tinfo["y"]
        ok = np.isfinite(y_all)
        idx_all = np.flatnonzero(ok)
        n_ok = len(idx_all)
        if n_ok < MIN_TEST * 2:
            print(f"[skip] {tname}: only {n_ok} labelled")
            continue
        y = y_all[idx_all]
        metric = auc_score if tinfo["kind"] == "binary" else r2_score

        # ONE test split per target, shared by every n_train and every encoder.
        perm = np.random.RandomState(args.seed + 991).permutation(n_ok)
        n_te = max(MIN_TEST, int(TEST_FRAC * n_ok))
        te, pool = perm[:n_te], perm[n_te:]
        y_te = y[te]
        if tinfo["kind"] == "binary" and (y_te.sum() == 0 or y_te.sum() == len(y_te)):
            print(f"[skip] {tname}: degenerate test split")
            continue

        if args.dump_test_ids:
            test_ids[tname] = ref["star_ids"][idx_all][te].astype(np.int64).tolist()
            print(f"[dump-test-ids] {tname}: {len(te)} test stars")
            continue

        print(f"\n### {tname}  n_labelled={n_ok}  pool={len(pool)}  test={n_te} "
              f"({tinfo['kind']}) {tinfo['note']}")

        # Star ids for THIS target's finite-label subset, in the row order that
        # `te` / `sub` index into. Everything dumped below is expressed in these.
        sids_t = np.asarray(ref["star_ids"])[idx_all].astype(np.int64)
        if args.dump_subsamples:
            sub_store[f"{tname}__test__ids"] = sids_t[te]
            sub_store[f"{tname}__test__y"] = y[te].astype(np.float64)

        base = ({} if (args.no_baselines or args.dump_only)
                else build_baselines(ref, tname, idx_all, pool, args.seed))

        # per-target extra view: the full latent minus the label's native
        # instrument(s). Only the concatenated view supports this -- the pooled
        # views already averaged the modalities together.
        drop = NATIVE_MODS.get(tname, ())
        Xz = {}
        if drop and "full_latent1536" in VIEWS and not args.dump_only:
            keep = [m for m in MODS if m not in drop]
            for enc in ENCODERS:
                Xz[enc] = np.concatenate(
                    [F[enc][f"shared__{m}"][idx_all] for m in keep]
                    + [F[enc][f"residual__{m}"][idx_all] for m in keep],
                    axis=1).astype(np.float64)
            print(f"[view] {tname}: full_latent1536_nonative drops {list(drop)} "
                  f"-> {Xz['control'].shape[1]}d")

        for n_tr in n_grid:
            if n_tr > len(pool):
                continue
            for rep in range(repeats):
                sub = rng_master.choice(pool, size=n_tr, replace=False)
                if args.dump_subsamples:
                    k = f"{tname}__n{n_tr}__rep{rep}"
                    sub_store[f"{k}__ids"] = sids_t[sub]
                    sub_store[f"{k}__y"] = y[sub].astype(np.float64)
                if args.dump_only:
                    continue
                if tinfo["kind"] == "binary":
                    ysub = y[sub]
                    if ysub.sum() < 5 or (1 - ysub).sum() < 5:
                        continue  # too few of one class to fit anything
                def _score(Xb):
                    if Xb is None:
                        return np.nan
                    try:
                        return metric(y_te, ridge_loocv(Xb[sub], y[sub],
                                                        Xb[te], ALPHAS))
                    except np.linalg.LinAlgError:
                        return np.nan

                # catalog6 is measured columns, not a matched control -> once.
                cat_sc = _score(base.get("catalog6"))

                allviews = list(VIEWS) + (["full_latent1536_nonative"] if Xz else [])
                for vname in allviews:
                    if n_tr > VIEW_MAX_N.get(
                            vname.replace("_nonative", ""), np.inf):
                        continue
                    sc = {}
                    for enc in ENCODERS:
                        Xv = (Xz[enc] if vname.endswith("_nonative")
                              else X[enc][vname][idx_all])
                        p = ridge_loocv(Xv[sub], y[sub], Xv[te], ALPHAS)
                        sc[enc] = metric(y_te, p)

                    # Dimension-matched: slice each learned baseline to this
                    # view's width (nested PCA components, so a slice IS the
                    # narrower fit).
                    d_view = (Xz["control"].shape[1] if vname.endswith("_nonative")
                              else X["control"][vname].shape[1])
                    bs = {}
                    for bname in ("zi_pca", "sup_embed"):
                        Xb = base.get(bname)
                        bs[bname] = _score(
                            None if Xb is None else Xb[:, :min(d_view, Xb.shape[1])])

                    # Extra encoders from --add-encoders are scored in the loop
                    # above like any other; carry them into the frame WITH their
                    # own paired delta vs control. Without this they were
                    # computed and silently discarded, because this dict named
                    # the three built-ins explicitly.
                    extra = {e: sc[e] for e in ENCODERS if e not in _BUILTIN_ENC}
                    rows.append(dict(
                        target=tname, kind=tinfo["kind"], view=vname,
                        dim=(Xz["control"].shape[1] if vname.endswith("_nonative")
                             else X["control"][vname].shape[1]),
                        n_train=n_tr, rep=rep, n_labelled=n_ok, n_test=n_te,
                        control=sc["control"], ablation=sc["ablation"],
                        seedtwin=sc["seedtwin"],
                        delta_abl=sc["control"] - sc["ablation"],
                        delta_seed=sc["control"] - sc["seedtwin"],
                        **extra,
                        **{f"delta_{e}": sc["control"] - v for e, v in extra.items()},
                        # Each extra encoder's OWN init-noise scale, when a seed
                        # twin was supplied. `delta_seed` above is the ADOPTED
                        # architecture's spread and is the wrong yardstick for a
                        # different architecture.
                        **{f"delta_seedtwin_{e}": sc[e] - sc[t]
                           for e, t in SEED_TWINS.items()},
                        zi_pca=bs.get("zi_pca", np.nan),
                        catalog6=cat_sc,
                        sup_embed=bs.get("sup_embed", np.nan),
                    ))
            df_n = pd.DataFrame([r for r in rows
                                 if r["target"] == tname and r["n_train"] == n_tr])
            if len(df_n):
                for vname in VIEWS:
                    d = df_n[df_n.view == vname]
                    if not len(d):
                        continue
                    da, ds = d.delta_abl.mean(), d.delta_seed.mean()
                    print(f"  n={n_tr:6d} {vname:16s} ctrl {d.control.mean():.4f} "
                          f"abl {d.ablation.mean():.4f} twin {d.seedtwin.mean():.4f} "
                          f"| D_abl {da:+.4f}+-{d.delta_abl.std(ddof=1) if len(d)>1 else 0:.4f} "
                          f"D_seed {ds:+.4f} | ratio {abs(da)/max(abs(ds),1e-9):6.1f}")
                    sys.stdout.flush()

    if args.dump_subsamples:
        # The meta block is the contract. A subsample file is only valid against
        # a scoring run with the SAME stream-determining flags; the consumer
        # (build_probe_fold_master.py) refuses a mismatch rather than quietly
        # pairing a supervised model against a different draw.
        meta = dict(seed=args.seed, repeats=repeats, n_grid=n_grid,
                    test_frac=TEST_FRAC, min_test=MIN_TEST,
                    targets_arg=args.targets,
                    catalog_targets=args.catalog_targets,
                    targets_order=list(targets), quick=bool(args.quick),
                    dump_only=bool(args.dump_only))
        out_path = Path(args.dump_subsamples)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, meta=np.array(json.dumps(meta)), **sub_store)
        n_sub = sum(1 for k in sub_store if k.endswith("__ids")
                    and "__test__" not in k)
        print(f"\n[dump-subsamples] wrote {out_path} -- {n_sub} subsamples over "
              f"{len({k.split('__')[0] for k in sub_store})} targets, "
              f"n_grid={n_grid}, repeats={repeats}, seed={args.seed}")
        if args.dump_only:
            return

    if args.dump_test_ids:
        with open(args.dump_test_ids, "w") as f:
            json.dump(test_ids, f)
        print(f"\n[dump-test-ids] wrote {args.dump_test_ids} "
              f"({ {k: len(v) for k, v in test_ids.items()} })")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "learning_curve_raw.csv", index=False)

    _agg = dict(control=("control", "mean"), control_sd=("control", "std"),
                ablation=("ablation", "mean"), ablation_sd=("ablation", "std"),
                seedtwin=("seedtwin", "mean"), seedtwin_sd=("seedtwin", "std"),
                zi_pca=("zi_pca", "mean"), zi_pca_sd=("zi_pca", "std"),
                catalog6=("catalog6", "mean"), catalog6_sd=("catalog6", "std"),
                sup_embed=("sup_embed", "mean"), sup_embed_sd=("sup_embed", "std"),
                delta_abl=("delta_abl", "mean"), delta_abl_sd=("delta_abl", "std"),
                delta_seed=("delta_seed", "mean"), delta_seed_sd=("delta_seed", "std"),
                n_rep=("rep", "count"))
    # Aggregate --add-encoders columns too, else they'd reach learning_curve_raw
    # and then vanish from the summary everyone actually reads.
    for e in ENCODERS:
        if e in _BUILTIN_ENC:
            continue
        _agg[e] = (e, "mean")
        _agg[f"{e}_sd"] = (e, "std")
        _agg[f"delta_{e}"] = (f"delta_{e}", "mean")
        _agg[f"delta_{e}_sd"] = (f"delta_{e}", "std")
        if e in SEED_TWINS:
            _agg[f"delta_seedtwin_{e}"] = (f"delta_seedtwin_{e}", "mean")
            _agg[f"delta_seedtwin_{e}_sd"] = (f"delta_seedtwin_{e}", "std")

    g = (df.groupby(["target", "kind", "view", "dim", "n_train", "n_labelled"])
           .agg(**_agg)
           .reset_index())
    # the column that decides whether a row is quotable at all
    g["ratio"] = g.delta_abl.abs() / g.delta_seed.abs().clip(lower=1e-9)
    # ...and the same yardstick for every extra encoder: a naive-vs-adopted gap
    # smaller than the control-vs-seedtwin gap is init noise, not a finding.
    for e in ENCODERS:
        if e in _BUILTIN_ENC:
            continue
        # Prefer the encoder's OWN seed gap. Falling back to the adopted arm's
        # `delta_seed` compares an architecture's offset against a DIFFERENT
        # architecture's init noise, which can be off by an order of magnitude
        # in either direction. `ratio_ref_<e>` records which was used so a
        # borrowed denominator is never mistaken for a measured one.
        if e in SEED_TWINS:
            den = g[f"delta_seedtwin_{e}"].abs()
            g[f"ratio_ref_{e}"] = f"own:{SEED_TWINS[e]}"
        else:
            den = g.delta_seed.abs()
            g[f"ratio_ref_{e}"] = "borrowed:adopted-seedtwin"
        g[f"ratio_{e}"] = g[f"delta_{e}"].abs() / den.clip(lower=1e-9)
    g.to_csv(out_dir / "learning_curve_summary.csv", index=False)

    with open(out_dir / "meta.json", "w") as f:
        json.dump(dict(encoders=ENCODERS, n_grid=n_grid, repeats=repeats,
                       views={k: list(v) for k, v in VIEWS.items()},
                       test_frac=TEST_FRAC, seed=args.seed,
                       elapsed_s=time.time() - t0), f, indent=2)

    print(f"\n[done] {len(df)} fits in {time.time()-t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
