"""Orchestrator for the fine-tune probe matrix.

For each (label, feature_space, probe, split_mode), fits a probe on the
alignment module's frozen features and reports its held-out metric.

Split modes:
  - ``full``  : random 80/20 over the labelled stars. Standard SSL eval.
  - ``clean`` : fit on alignment_train+val labelled stars, test on
    alignment_test labelled stars. Holds out the SSL pretraining "test"
    population — useful for inclination, where Prot (a direct ingredient of
    the inclination label) is a residual-supervised target so there's
    indirect leakage for stars the SSL saw.

Both modes share the same probe families, so you can read their gap as
"how much does using SSL-seen stars at probe-train time help?"
"""
from __future__ import annotations

import argparse
import os
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from util import sky_split
from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records,
)
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint, extract_tokens,
)
from multimodal_alignment.evaluation.checks.check_concept_recovery import (
    _build_spaces,
)
from multimodal_alignment.evaluation.fine_tune.datasets import (
    load_all, load_gaia_aux, load_kinematics_aux, load_cluster_membership,
)
from multimodal_alignment.evaluation.fine_tune.probes import (
    make_probe, ProbeResult,
    cqr_calibrate_and_predict, cqr_evaluate,
    calibrate_probabilities, conformal_binary_sets, conformal_evaluate,
    _bin_calibration,
)
from multimodal_alignment.evaluation.fine_tune.plots import (
    plot_regression_grid, plot_confusion_grid, plot_classification_curves,
    plot_cqr_regression, plot_reliability_and_setsize,
    plot_regression_scatter_uq, plot_classification_confidence,
    plot_regression_scatter_by_category,
)

REGRESSION_PROBES = ("ridge", "mlp", "transformer")
CLASSIFICATION_PROBES = ("logistic", "mlp", "transformer")
FEATURE_SPACES = ("shared", "shared_mean", "residual", "full", "mean_full")
SPLIT_MODES = ("full", "clean")

# Down-selected probe per label (from a fine-tune sweep). mean_full is the chosen fusion space across the board; per-task
# probe is the winner on alignment_test split. Physical-type aggregates
# (phys_*) inherit the transformer choice from their constituent surveys.
SELECTED_PROBE_PER_LABEL: dict[str, tuple[str, str]] = {
    # Regression
    "age":                ("mlp",         "mean_full"),
    "inclination":        ("mlp",         "mean_full"),
    "activity":           ("mlp",         "mean_full"),
    "vsini":              ("mlp",         "mean_full"),
    # Per-survey binarity (kept for the survey-vs-physical-concept diagnostic)
    "eclipsing_kepler":   ("transformer", "mean_full"),
    "eclipsing_tess":     ("transformer", "mean_full"),
    "sb2_apogee":         ("transformer", "mean_full"),
    "sb2_galah":          ("transformer", "mean_full"),
    "astrometric_gaia":   ("transformer", "mean_full"),
    "wide_gaia":          ("transformer", "mean_full"),
    # Physical-type aggregates (headline figures)
    "phys_eclipsing":     ("transformer", "mean_full"),
    "phys_sb2":           ("transformer", "mean_full"),
    "phys_astrometric":   ("transformer", "mean_full"),
    "phys_wide":          ("transformer", "mean_full"),
}

DEFAULT_QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
DEFAULT_CONFORMAL_ALPHAS = (0.1, 0.32)  # 90% + 68% intervals to match CQR pairs


# Per-target output-space transform for CQR quantile heads. Maps a label
# name to a monotone transform applied before fit/calibrate; the inverse is
# applied to every user-visible quantity (preds, quantile bands, scores).
# Lets bounded targets (cos(i) ∈ [0, 1]) train in unbounded space so CQR
# widths are naturally narrower at the boundaries — sigmoid's derivative
# vanishes there — instead of being inflated to satisfy marginal coverage.
_TARGET_TRANSFORMS: dict[str, str] = {
    "inclination": "logit",   # cos(i) ∈ [0, 1]
}
_LOGIT_EPS = 1e-3


def _logit(y: np.ndarray) -> np.ndarray:
    yc = np.clip(np.asarray(y, dtype=np.float64), _LOGIT_EPS, 1.0 - _LOGIT_EPS)
    return np.log(yc / (1.0 - yc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def _identity(x: np.ndarray) -> np.ndarray:
    return x


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------

def _load_split_kids(splits_dir: str, fold: str) -> set[int]:
    if os.environ.get(sky_split.ENV):   # the clean splits then read the sky table (_clean_masks); the legacy list is unused
        return set()
    path = Path(splits_dir) / f"multimodal_{fold}.txt"
    with open(path) as f:
        return {int(line.strip()) for line in f if line.strip()}


def _restrict_to_labelled(dataset: MultimodalRecordDataset,
                          label_kids: set[int]) -> tuple[list[int], np.ndarray]:
    """Indices into dataset that point at labelled stars + their kids array."""
    indices = [i for i, kid in enumerate(dataset.kids) if int(kid) in label_kids]
    kids = np.array([dataset.kids[i] for i in indices], dtype=np.int64)
    return indices, kids


# ---------------------------------------------------------------------------
# Probe runner
# ---------------------------------------------------------------------------

def _split_full(eligible_idx: np.ndarray, test_fraction: float,
                seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    n = len(eligible_idx)
    perm = rng.permutation(n)
    n_te = max(1, int(round(n * test_fraction)))
    te, tr = eligible_idx[perm[:n_te]], eligible_idx[perm[n_te:]]
    return tr, te


def _split_full_with_cal(eligible_idx: np.ndarray,
                          test_fraction: float, cal_fraction: float,
                          seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3-way random split: test, cal, train. cal_fraction is the fraction of
    the FULL eligible set carved out for calibration (not of the post-test
    remainder), so the test set's size stays identical to _split_full."""
    rng = np.random.RandomState(seed)
    n = len(eligible_idx)
    perm = rng.permutation(n)
    n_te = max(1, int(round(n * test_fraction)))
    n_cal = max(1, int(round(n * cal_fraction)))
    te = eligible_idx[perm[:n_te]]
    cal = eligible_idx[perm[n_te:n_te + n_cal]]
    tr = eligible_idx[perm[n_te + n_cal:]]
    return tr, cal, te


def _clean_masks(eligible_idx: np.ndarray, star_ids: np.ndarray,
                 test_kids: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """(test, train-pool) masks over eligible_idx. Under $FAME_SKY_SPLIT: test =
    sky-test stars, pool = sky train + val; buffer and unlisted stars are used
    for nothing. Unset: the legacy alignment-test list and its complement."""
    side = sky_split.table_sides(np.asarray(star_ids)[eligible_idx], "align")
    if side is None:
        in_test = np.array([int(star_ids[i]) in test_kids for i in eligible_idx], dtype=bool)
        return in_test, ~in_test
    return side == "test", np.isin(side, ["train", "val"])


def _split_clean(eligible_idx: np.ndarray, star_ids: np.ndarray,
                 test_kids: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """Train = eligible AND NOT in alignment-test-split; Test = eligible AND in
    alignment-test-split."""
    in_test, in_pool = _clean_masks(eligible_idx, star_ids, test_kids)
    te = eligible_idx[in_test]
    tr = eligible_idx[in_pool]
    return tr, te


def _split_clean_with_cal(eligible_idx: np.ndarray, star_ids: np.ndarray,
                          test_kids: set[int], cal_fraction: float,
                          seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """alignment_test stays the test set; carve cal_fraction out of the train
    remainder so cal is also unseen by the alignment encoder during the SSL
    pretraining (in expectation — cal is drawn uniformly from alignment_train
    ∪ alignment_val labelled stars)."""
    in_test, in_pool = _clean_masks(eligible_idx, star_ids, test_kids)
    te = eligible_idx[in_test]
    tr_pool = eligible_idx[in_pool]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(tr_pool))
    n_cal = max(1, int(round(len(tr_pool) * cal_fraction)))
    cal = tr_pool[perm[:n_cal]]
    tr = tr_pool[perm[n_cal:]]
    return tr, cal, te


def run_probe(probe_name: str, X: np.ndarray, y: np.ndarray,
              tr: np.ndarray, te: np.ndarray, kind: str,
              space_meta: list | None = None,
              sample_weights_tr: np.ndarray | None = None) -> ProbeResult:
    probe = make_probe(probe_name, kind, space_meta=space_meta)
    probe.fit(X[tr], y[tr], sample_weights=sample_weights_tr)
    return probe.score(X[te], y[te])


def _density_weights(y_train: np.ndarray, alpha: float, *,
                     grid: bool | None = None,
                     grid_nodes: int = 4096) -> np.ndarray:
    """Per-sample loss weights ∝ density(y)^(-alpha) on the training fold.

    alpha=0     → uniform (no weighting; identity)
    alpha=0.5   → 1/sqrt(density), gentle balance
    alpha=1.0   → 1/density, full balance

    Uses scipy ``gaussian_kde`` with Scott's bandwidth. Tail weights are
    percentile-clipped (1st/99th) to keep training stable when very-rare
    samples would otherwise dominate the gradient. The resulting weights
    are renormalised so ``mean(w) == 1``, preserving the overall loss scale
    so the AdamW LR doesn't need re-tuning.

    ⏱️ ``gaussian_kde`` evaluated at its own sample points is O(n²), which on the
    ~490k-star full-ages fold is ~45 min — the dominant cost of the whole
    benchmark, spent before a single gradient step. Two changes, neither of
    which alters the returned weights:
      * the density is evaluated ONCE (it used to be computed twice — once in
        full merely to take its mean for the NaN fill);
      * ``grid`` (default on above 50k points) evaluates the 1-D KDE on a dense
        uniform grid and linearly interpolates back. For a 1-D Gaussian kernel
        with 4096 nodes spanning the range ±4 bandwidths this is exact to ~1e-6
        relative — far below the 1st/99th-percentile clip applied two lines
        later. Pass ``grid=False`` to force the original exact evaluation.
    """
    from scipy.stats import gaussian_kde
    y = np.asarray(y_train, dtype=np.float64).reshape(-1)
    finite = np.isfinite(y)
    if finite.sum() < 2 or alpha <= 0:
        return np.ones_like(y, dtype=np.float32)
    yf = y[finite]
    kde = gaussian_kde(yf)
    if grid is None:
        grid = yf.size > 50_000
    if grid:
        bw = float(np.sqrt(kde.covariance[0, 0]))
        lo_g, hi_g = yf.min() - 4.0 * bw, yf.max() + 4.0 * bw
        nodes = np.linspace(lo_g, hi_g, int(grid_nodes))
        dens_f = np.interp(yf, nodes, kde(nodes))
    else:
        dens_f = kde(yf)
    dens = np.full_like(y, dens_f.mean())
    dens[finite] = dens_f
    dens = np.maximum(dens, 1e-12)
    w = np.power(dens, -alpha)
    lo, hi = np.percentile(w, [1.0, 99.0])
    w = np.clip(w, lo, hi)
    w = w / w.mean()
    return w.astype(np.float32)


def _error_weights(std_train: np.ndarray, floor: float, power: float) -> np.ndarray:
    """Inverse-variance per-sample loss weights from per-star label std.

    w ∝ 1 / (std² + floor²)^(power/2)   (power=2 → inverse-variance, the Gaussian
    MLE; power=1 → 1/std, gentler). ``floor`` caps the weight of the best-measured
    stars at the irreducible label-noise level (≈0.05 dex for logR'HK), so a
    near-zero-error star can't dominate the gradient. Non-finite stds get the
    median std (average weight). Percentile-clipped (1/99) and renormalised to
    ``mean(w)==1`` so the loss scale — and thus the AdamW LR — is unchanged, the
    same invariant as ``_density_weights``.

    Statistically this undoes regression dilution: noisy labels (here the inactive
    tail, where R'HK = R_HK − R_phot is a small difference of two larger numbers)
    bias median/quantile regression toward the marginal mean; down-weighting them
    by inverse variance removes that attenuation component.
    """
    s = np.asarray(std_train, dtype=np.float64).reshape(-1)
    finite = np.isfinite(s)
    if finite.sum() < 2:
        return np.ones_like(s, dtype=np.float32)
    s = np.where(finite, s, np.median(s[finite]))
    w = np.power(np.square(s) + floor * floor, -power / 2.0)
    lo, hi = np.percentile(w, [1.0, 99.0])
    w = np.clip(w, lo, hi)
    w = w / w.mean()
    return w.astype(np.float32)


def run_probe_with_uq(probe_name: str, X: np.ndarray, y: np.ndarray,
                       tr: np.ndarray, cal: np.ndarray, te: np.ndarray,
                       kind: str, space_meta: list | None = None,
                       quantiles: tuple = DEFAULT_QUANTILES,
                       conformal_alphas: tuple = DEFAULT_CONFORMAL_ALPHAS,
                       density_alpha: float = 0.0,
                       sample_std: np.ndarray | None = None,
                       error_weight: bool = False,
                       error_weight_floor: float = 0.05,
                       error_weight_power: float = 2.0,
                       cluster_fit_kwargs: dict | None = None,
                       target_transform: str | None = None,
                       modality_dropout: dict | None = None,
                       eval_drop_cols: np.ndarray | None = None,
                       eval_drop_X: np.ndarray | None = None) -> dict:
    """Train probe, score on test, AND produce calibrated UQ on the cal split.

    Regression: quantile MLP/Transformer + split CQR (raw + calibrated bands).
    Classification: isotonic recalibration + split-conformal prediction sets
                    at each requested alpha.

    Returns a dict with the standard ProbeResult fields plus a ``uq`` block.
    Ridge/Logistic regression have no quantile head, so for them the function
    falls back to point predictions only (uq is None).

    ``target_transform`` (regression only) applies a monotone transform to y
    before fit/calibrate (e.g. ``"logit"`` for cos(i) ∈ [0, 1]). The inverse
    is applied to every user-visible quantity. Coverage is monotone-invariant
    so the marginal CQR guarantee is preserved; widths reported in natural
    units are naturally narrower at the boundary. ``None`` is identity and
    is bit-identical to the pre-patch path.
    """
    if kind == "regression":
        # Output-space transform (e.g. logit for bounded cos(i)).
        if target_transform == "logit":
            to_z, from_z = _logit, _sigmoid
        elif target_transform is None:
            to_z = from_z = _identity
        else:
            raise ValueError(
                f"Unknown target_transform: {target_transform!r}")
        y_arr = np.asarray(y, dtype=np.float64)
        y_z = to_z(y_arr)

        # Only the neural probes support quantile heads; Ridge falls back.
        uq_capable = probe_name in ("mlp", "transformer")
        # Modality dropout is an MLP-only training augmentation.
        md = modality_dropout if probe_name == "mlp" else None
        probe = make_probe(probe_name, kind, space_meta=space_meta,
                           quantiles=list(quantiles) if uq_capable else None,
                           modality_dropout=md)
        # Density-balanced loss on the training fold only. Calibration set
        # stays UNWEIGHTED — keeps the marginal CQR coverage guarantee
        # (conformity scores are sampled exchangeably from the same dist
        # as the test set, which is also unweighted). When a transform is
        # active the density is weighted in transformed space (where the
        # model trains and the loss is symmetric).
        sw_tr = None
        if density_alpha > 0:
            sw_tr = _density_weights(y_z[tr], density_alpha)
        # Inverse-variance (error-weighted) loss on the training fold. Combines
        # MULTIPLICATIVELY with density weights (if both on); each is mean-1 so
        # the product is renormalised back to mean-1. Cal stays UNWEIGHTED (CQR
        # exchangeability). No-op unless --error-weight AND a per-star std exist.
        if error_weight and sample_std is not None:
            ew = _error_weights(np.asarray(sample_std)[tr],
                                error_weight_floor, error_weight_power)
            sw_tr = ew if sw_tr is None else (sw_tr * ew)
            sw_tr = (sw_tr / sw_tr.mean()).astype(np.float32)
        # Cluster-equality constraint: only the MLP probe consumes it.
        # Defensive — TransformerProbe & RidgeProbe don't take these kwargs.
        extra_fit = {}
        if cluster_fit_kwargs is not None and probe_name == "mlp":
            cids = cluster_fit_kwargs.get("cluster_ids")
            pmem = cluster_fit_kwargs.get("p_member")
            extra_fit = {
                "cluster_ids": (np.asarray(cids)[tr] if cids is not None else None),
                "p_member":    (np.asarray(pmem)[tr] if pmem is not None else None),
                "cluster_lambda":       cluster_fit_kwargs.get("cluster_lambda", 0.0),
                "cluster_huber_delta":  cluster_fit_kwargs.get("cluster_huber_delta", 0.1),
                "cluster_pack_K":       cluster_fit_kwargs.get("cluster_pack_K", 8),
                "cluster_pack_k":       cluster_fit_kwargs.get("cluster_pack_k", 8),
            }
        probe.fit(X[tr], y_z[tr], sample_weights=sw_tr, **extra_fit)

        # probe.score scores in z-space (the probe's training space). For
        # transformed targets, patch metrics + predictions to natural units
        # so callers see cos(i)-space R²/RMSE/y_pred. Identity transform
        # leaves it untouched (bit-identical to the pre-patch path).
        score_res = probe.score(X[te], y_z[te])
        if target_transform is not None:
            from .probes import regression_scores, r2_score, bootstrap_ci
            y_pred_nat = from_z(score_res.predictions["y_pred"])
            y_true_nat = y_arr[te]
            m = regression_scores(y_true_nat, y_pred_nat)
            lo_ci, hi_ci = bootstrap_ci(
                r2_score, np.asarray(y_true_nat), np.asarray(y_pred_nat))
            m["R2_ci_lo"], m["R2_ci_hi"] = lo_ci, hi_ci
            score_res.metrics = m
            score_res.predictions = {
                "y_true": np.asarray(y_true_nat, dtype=np.float64),
                "y_pred": np.asarray(y_pred_nat, dtype=np.float64),
            }

        # Secondary "modality-dropped" eval: re-score the SAME trained probe on
        # test features with the named modalities removed. Two semantics:
        #
        #   eval_drop_X (FAITHFUL, --drop-eval-ablate) — a parallel feature
        #     matrix built from a SECOND encoder forward with the modalities
        #     ablated from the input. The modality is absent everywhere: its
        #     residual block is empty AND it is excluded from the shared_mean,
        #     because extract_tokens sets modality_mask=False so the masked mean
        #     skips it. This is the same operation the transformer arms in
        #     activity_xgb.py perform (mask[m]=False before the backbone), so
        #     R2_drop is comparable across arms.
        #
        #   eval_drop_cols (FEATURE-ZERO, legacy default) — zero the eligible
        #     modalities' columns in-place (raw zero → the probe standardizes it
        #     to the absent-modality constant, matching training-time dropout).
        #     ⚠️ On mean_full `_cols` covers ONLY the modality's RESIDUAL block:
        #     the leading shared_mean columns are a masked mean that still
        #     INCLUDES the dropped modality, so its information leaks into the
        #     "dropped" eval. R2_drop from this path is an UPPER bound and is
        #     NOT comparable to the transformer arms' testdrop numbers.
        score_dropped = None
        if eval_drop_X is not None or (eval_drop_cols is not None
                                       and len(eval_drop_cols) > 0):
            from .probes import regression_scores, r2_score, bootstrap_ci
            if eval_drop_X is not None:
                X_te_drop = np.asarray(eval_drop_X[te], dtype=np.float32)
            else:
                X_te_drop = np.asarray(X[te], dtype=np.float32).copy()
                X_te_drop[:, eval_drop_cols] = 0.0
            yp_drop = from_z(np.asarray(probe.predict(X_te_drop)))
            yt = y_arr[te]
            md_metrics = regression_scores(yt, yp_drop)
            lo_d, hi_d = bootstrap_ci(r2_score, np.asarray(yt), np.asarray(yp_drop))
            md_metrics["R2_ci_lo"], md_metrics["R2_ci_hi"] = lo_d, hi_d
            score_dropped = {"metrics": md_metrics,
                             "predictions": {"y_true": np.asarray(yt, dtype=np.float64),
                                             "y_pred": np.asarray(yp_drop, dtype=np.float64)}}

            # When the faithful matrix is in use, ALSO score the legacy
            # feature-zero drop on the same probe. No extra extraction, one
            # extra predict — and it measures the shared_mean leak directly
            # (R2_droplegacy - R2_drop) instead of leaving it assumed.
            if eval_drop_X is not None and eval_drop_cols is not None \
                    and len(eval_drop_cols) > 0:
                X_te_leaky = np.asarray(X[te], dtype=np.float32).copy()
                X_te_leaky[:, eval_drop_cols] = 0.0
                yp_leaky = from_z(np.asarray(probe.predict(X_te_leaky)))
                score_dropped["metrics_legacy"] = regression_scores(yt, yp_leaky)

        uq_block = None
        if uq_capable:
            cqr_out = cqr_calibrate_and_predict(
                probe, X[cal], y_z[cal], X[te], list(quantiles))
            # Inverse-transform all 5 quantiles before evaluation — coverage
            # is preserved (monotone transform) and widths land in natural
            # units (e.g. cos(i)), narrower at the boundaries.
            preds_raw_nat = from_z(cqr_out["preds_test_raw"])
            preds_cqr_nat = from_z(cqr_out["preds_test_cqr"])
            ev_raw = cqr_evaluate(preds_raw_nat, y_arr[te], list(quantiles))
            ev_cqr = cqr_evaluate(preds_cqr_nat, y_arr[te], list(quantiles))
            uq_block = {
                "quantiles": list(quantiles),
                "n_cal": int(len(cal)),
                "raw_pairs": ev_raw["pairs"],
                "cqr_pairs": ev_cqr["pairs"],
                "preds_q_raw": preds_raw_nat,    # [n_te, n_q] in natural units
                "preds_q_cqr": preds_cqr_nat,    # [n_te, n_q] in natural units
                "target_transform": target_transform,
            }
        return {"score": score_res, "uq": uq_block, "score_dropped": score_dropped}

    # Classification
    probe = make_probe(probe_name, kind, space_meta=space_meta)
    probe.fit(X[tr], y[tr])
    score_res = probe.score(X[te], y[te])

    p_cal = probe.predict(X[cal])
    p_te = probe.predict(X[te])
    p_te_cal = calibrate_probabilities(p_cal, y[cal], p_te)
    p_cal_cal = calibrate_probabilities(p_cal, y[cal], p_cal)

    rel_raw = _bin_calibration(y[te], p_te)
    rel_cal = _bin_calibration(y[te], p_te_cal)

    conformal_blocks = []
    for alpha in conformal_alphas:
        conf = conformal_binary_sets(p_cal_cal, y[cal], p_te_cal, alpha=alpha)
        ev = conformal_evaluate(conf, y[te])
        conformal_blocks.append({
            "alpha": float(alpha),
            "nominal_coverage": float(1.0 - alpha),
            **ev,
        })

    uq_block = {
        "n_cal": int(len(cal)),
        "ece_raw": rel_raw["ece"],
        "ece_cal": rel_cal["ece"],
        "brier_raw": float(np.mean((p_te - y[te]) ** 2)),
        "brier_cal": float(np.mean((p_te_cal - y[te]) ** 2)),
        "reliability_raw": {k: rel_raw[k] for k in
                             ("bin_centers", "bin_acc", "bin_conf", "bin_count")},
        "reliability_cal": {k: rel_cal[k] for k in
                             ("bin_centers", "bin_acc", "bin_conf", "bin_count")},
        "p_raw": np.asarray(p_te, dtype=np.float64),
        "p_cal": np.asarray(p_te_cal, dtype=np.float64),
        "conformal": conformal_blocks,
    }
    return {"score": score_res, "uq": uq_block}


def run_matrix_selected(spaces: dict[str, np.ndarray],
                        label_entries: list[dict],
                        star_ids: np.ndarray,
                        test_kids: set[int],
                        selected: dict[str, tuple[str, str]],
                        *, space_meta: dict | None = None,
                        test_fraction: float = 0.2,
                        cal_fraction: float = 0.15,
                        seed: int = 42,
                        quantiles: tuple = DEFAULT_QUANTILES,
                        conformal_alphas: tuple = DEFAULT_CONFORMAL_ALPHAS,
                        min_test_per_class: int = 50,
                        min_test_total: int = 200,
                        presence_bits: dict | None = None,
                        density_alpha: float = 0.0,
                        error_weight: bool = False,
                        error_weight_floor: float = 0.05,
                        error_weight_power: float = 2.0,
                        cluster_constraint_kwargs: dict | None = None,
                        modality_dropout_p: float = 0.0,
                        modality_dropout_by_space: dict | None = None,
                        spaces_drop: dict[str, np.ndarray] | None = None,
                        only_labels: set[str] | None = None,
                        ) -> tuple[list[dict], dict, dict]:
    """Selected-mode loop: one probe per label, with 3-way split + UQ.

    Returns (rows, predictions, uq_payloads).
    rows  – flat list of per-(label, mode) result rows including UQ metrics
            (CQR pair coverages, ECE/Brier raw+cal, conformal coverages).
    predictions – { (label, mode): { (probe, space): {y_true, y_pred|y_score} } }
                  Schema matches the full matrix run so the existing scatter /
                  confusion / ROC / PR plotters can be reused 1:1.
    uq_payloads – { (label, mode): uq_block }  raw arrays for the bespoke
                  UQ plotters (CQR bands, reliability, conformal set-size).
    """
    rows: list[dict] = []
    predictions: dict = {}
    uq_payloads: dict = {}

    for entry in label_entries:
        name = entry["name"]
        if name not in selected:
            continue
        if only_labels and name not in only_labels:
            continue
        probe_name, space_name = selected[name]
        kind = entry["kind"]
        y = entry["y"]
        if space_name not in spaces:
            print(f"  skip {name}: space {space_name!r} not in {list(spaces)}")
            continue
        X = spaces[space_name]
        meta_for_space = (space_meta or {}).get(space_name)

        eligible = np.flatnonzero(np.isfinite(y))
        if len(eligible) < 50:
            print(f"  skip {name}: {len(eligible)} < 50 eligible stars")
            continue

        for mode in SPLIT_MODES:
            if mode == "full":
                tr, cal, te = _split_full_with_cal(
                    eligible, test_fraction, cal_fraction, seed)
            else:
                tr, cal, te = _split_clean_with_cal(
                    eligible, star_ids, test_kids, cal_fraction, seed)
            if len(te) < min_test_total or len(tr) < min_test_total \
                    or len(cal) < max(50, min_test_per_class):
                print(f"  skip {name}/{mode}: n_tr={len(tr)} n_cal={len(cal)} "
                      f"n_te={len(te)} (< {min_test_total} / 50)")
                continue
            if kind == "classification":
                y_te = y[te]
                pos = int(np.sum(y_te == 1)); neg = int(np.sum(y_te == 0))
                if min(pos, neg) < min_test_per_class:
                    print(f"  skip {name}/{mode}: test class imbalance pos={pos} neg={neg}")
                    continue

            # Cluster constraint only applies to the age regression target
            # (its physics premise is "co-members are coeval"). All other
            # targets ignore the cluster_fit_kwargs argument.
            cf_kwargs = (cluster_constraint_kwargs
                         if (cluster_constraint_kwargs is not None
                             and name == "age") else None)
            # Modality dropout (MLP regression only). Groups/drop_cols depend
            # on the feature-space column layout, so look them up by space.
            md_spec = None
            drop_cols = None
            drop_X = None
            drop_mode = None
            if (kind == "regression" and probe_name == "mlp"
                    and modality_dropout_by_space):
                ms = modality_dropout_by_space.get(space_name)
                if ms is not None and ms.get("groups"):
                    # Eval-drop fires whenever modalities are named (vanilla or
                    # dropout-trained); training dropout only when p>0.
                    drop_cols = ms.get("drop_cols")
                    drop_mode = "feature_zero"
                    # --drop-eval-ablate supplies a parallel feature matrix from
                    # a second encoder forward with the modalities ablated. It
                    # supersedes the column-zeroing, which cannot remove the
                    # modality from the shared_mean (see run_probe_with_uq).
                    if spaces_drop is not None and space_name in spaces_drop:
                        drop_X = spaces_drop[space_name]
                        drop_mode = "ablate"
                    if modality_dropout_p > 0:
                        md_spec = {"p": modality_dropout_p,
                                   "groups": ms["groups"], "eligible": ms["eligible"]}
            t0 = time.time()
            try:
                out = run_probe_with_uq(
                    probe_name, X, y, tr, cal, te, kind,
                    space_meta=meta_for_space, quantiles=quantiles,
                    conformal_alphas=conformal_alphas,
                    density_alpha=density_alpha,
                    sample_std=entry.get("weight_std"),
                    error_weight=error_weight,
                    error_weight_floor=error_weight_floor,
                    error_weight_power=error_weight_power,
                    cluster_fit_kwargs=cf_kwargs,
                    target_transform=_TARGET_TRANSFORMS.get(name),
                    modality_dropout=md_spec,
                    eval_drop_cols=drop_cols,
                    eval_drop_X=drop_X,
                )
            except Exception as exc:
                print(f"  {name}/{mode}/{space_name}/{probe_name} FAILED: {exc}")
                continue
            res = out["score"]
            uq = out["uq"]
            score_dropped = out.get("score_dropped")

            row = {
                "label": name, "kind": kind, "source": entry["source"],
                "space": space_name, "probe": probe_name, "split_mode": mode,
                "n_train": res.n_train, "n_test": res.n_test,
                "n_cal": (uq["n_cal"] if uq else 0),
                **res.metrics, **{f"_{k}": v for k, v in res.extra.items()},
            }
            # Without-LAMOST (modality-dropped) eval on the SAME probe — the
            # multimodal-recovery number, reported side-by-side as *_drop cols.
            if score_dropped is not None:
                row["modality_dropout_p"] = float(modality_dropout_p)
                # Which drop semantics produced the *_drop cols. "ablate" is the
                # faithful encoder-level removal (comparable to the transformer
                # arms); "feature_zero" leaves the modality in the shared_mean
                # and so over-states recovery. Always recorded — the two are NOT
                # interchangeable and past runs mixed them silently.
                row["drop_eval_mode"] = drop_mode or "feature_zero"
                for mk, mv in score_dropped["metrics"].items():
                    row[f"{mk}_drop"] = mv
                # Legacy feature-zero drop alongside the faithful one; the gap
                # R2_droplegacy - R2_drop IS the shared_mean leak.
                for mk, mv in (score_dropped.get("metrics_legacy") or {}).items():
                    row[f"{mk}_droplegacy"] = mv
            if kind == "classification":
                row.update({"n_pos": entry.get("n_pos"),
                            "n_neg": entry.get("n_neg")})
                if uq is not None:
                    row.update({
                        "ece_raw": uq["ece_raw"], "ece_cal": uq["ece_cal"],
                        "brier_raw": uq["brier_raw"], "brier_cal": uq["brier_cal"],
                    })
                    for blk in uq["conformal"]:
                        a = blk["alpha"]
                        tag = f"conformal_a{a:.2f}"
                        row[f"{tag}_coverage"] = blk["empirical_coverage"]
                        row[f"{tag}_tau"] = blk["tau"]
                        row[f"{tag}_frac_singleton"] = blk["frac_singleton"]
                        row[f"{tag}_frac_both"] = blk["frac_both"]
                        row[f"{tag}_frac_empty"] = blk["frac_empty"]
            elif uq is not None:
                # regression UQ summary cols (per CQR pair)
                for pair_raw, pair_cqr in zip(uq["raw_pairs"], uq["cqr_pairs"]):
                    nom = int(round(pair_raw["nominal"] * 100))
                    row[f"cqr_raw_cov_{nom}"] = pair_raw["coverage"]
                    row[f"cqr_raw_width_{nom}"] = pair_raw["mean_width"]
                    row[f"cqr_cal_cov_{nom}"] = pair_cqr["coverage"]
                    row[f"cqr_cal_width_{nom}"] = pair_cqr["mean_width"]

            rows.append(row)
            if res.predictions is not None:
                # Inject test-row-aligned label-level meta (e.g. age catalog
                # source) into the predictions dict so the NPZ saver picks it
                # up automatically and post-hoc plotters can colour scatters
                # by category. Meta is the SAME across probes for a given
                # (label, mode); injecting per (probe, space) is a small
                # duplication that keeps the I/O contract simple.
                for meta_col, meta_arr in (entry.get("meta") or {}).items():
                    res.predictions[f"meta__{meta_col}"] = np.asarray(meta_arr)[te]
                # Carry the test-row gaia_source_id so the NPZ + CSV dumps can
                # join physical params (dashboard parity with age_regime_split).
                res.predictions["gaia_source_id"] = np.asarray(star_ids)[te]
                # Per-star modality-dropped predictions (same trained probe,
                # dropout modalities zeroed at eval) — enables stratifying
                # R2_drop post-hoc (e.g. by surviving modality) instead of
                # only the pooled *_drop metrics in the summary row.
                if score_dropped is not None:
                    res.predictions["y_pred_drop"] = np.asarray(
                        score_dropped["predictions"]["y_pred"], dtype=np.float64)
                # Per-modality presence bits (encoder input mask), test-row
                # aligned. presence__ prefix (not meta__) keeps them out of
                # the per-category scatter plotter while still reaching the
                # NPZ + CSV dumps.
                for pm, parr in (presence_bits or {}).items():
                    res.predictions[f"presence__{pm}"] = (
                        np.asarray(parr)[te].astype(np.int8))
                predictions.setdefault((name, mode), {})[(probe_name, space_name)] = res.predictions
            if uq is not None:
                uq_payloads[(name, mode)] = {
                    "probe": probe_name, "space": space_name, **uq,
                    "y_true": (res.predictions["y_true"]
                                if res.predictions is not None else None),
                }

            elapsed = time.time() - t0
            primary = "R2" if kind == "regression" else "roc_auc"
            uq_summary = ""
            if uq is not None:
                if kind == "regression":
                    pair = uq["cqr_pairs"][0]
                    uq_summary = f" CQR{int(round(pair['nominal']*100))}={pair['coverage']:.3f}"
                else:
                    blk = uq["conformal"][0]
                    uq_summary = (f" ECE {uq['ece_raw']:.3f}→{uq['ece_cal']:.3f} "
                                  f"conf{int(round((1-blk['alpha'])*100))}="
                                  f"{blk['empirical_coverage']:.3f}")
            drop_summary = (f" | R2_drop={row['R2_drop']:.3f}"
                            if "R2_drop" in row else "")
            print(f"  {name:<22s} {mode:<5s} {space_name:<10s} {probe_name:<8s} "
                  f"n_tr={res.n_train:>6d} n_cal={len(cal):>5d} n_te={res.n_test:>6d} "
                  f"{primary}={row.get(primary, float('nan')):.3f}{uq_summary}"
                  f"{drop_summary} ({elapsed:.1f}s)")
    return rows, predictions, uq_payloads


def run_matrix(spaces: dict[str, np.ndarray],
               label_entries: list[dict],
               star_ids: np.ndarray,
               test_kids: set[int],
               *, space_meta: dict | None = None,
               test_fraction: float = 0.2, seed: int = 42,
               min_test_per_class: int = 50,
               min_test_total: int = 200) -> tuple[list[dict], dict]:
    """Returns (rows, predictions).
    rows: flat list, one per (label, space, probe, mode).
    predictions: { (label, split_mode): { (probe, space): pred_dict } }
                 where pred_dict has y_true and y_pred/y_score.
    """
    rows: list[dict] = []
    predictions: dict = {}
    for entry in label_entries:
        name = entry["name"]
        kind = entry["kind"]
        y = entry["y"]
        eligible = np.flatnonzero(np.isfinite(y))
        if len(eligible) < 50:
            print(f"  skip {name}: {len(eligible)} < 50 eligible stars")
            continue
        probes = REGRESSION_PROBES if kind == "regression" else CLASSIFICATION_PROBES

        for mode in SPLIT_MODES:
            if mode == "full":
                tr, te = _split_full(eligible, test_fraction, seed)
            else:
                tr, te = _split_clean(eligible, star_ids, test_kids)
            if len(te) < min_test_total or len(tr) < min_test_total:
                print(f"  skip {name}/{mode}: n_tr={len(tr)} n_te={len(te)} (< {min_test_total})")
                continue
            if kind == "classification":
                y_te = y[te]
                pos = int(np.sum(y_te == 1)); neg = int(np.sum(y_te == 0))
                if min(pos, neg) < min_test_per_class:
                    print(f"  skip {name}/{mode}: test class imbalance pos={pos} neg={neg}")
                    continue

            for probe_name in probes:
                for space_name, X in spaces.items():
                    t0 = time.time()
                    meta_for_space = (space_meta or {}).get(space_name)
                    try:
                        res = run_probe(probe_name, X, y, tr, te, kind,
                                         space_meta=meta_for_space)
                    except Exception as exc:
                        print(f"  {name}/{mode}/{space_name}/{probe_name} FAILED: {exc}")
                        continue
                    row = {
                        "label": name, "kind": kind, "source": entry["source"],
                        "space": space_name, "probe": probe_name, "split_mode": mode,
                        "n_train": res.n_train, "n_test": res.n_test,
                        **res.metrics, **{f"_{k}": v for k, v in res.extra.items()},
                    }
                    if kind == "classification":
                        row.update({"n_pos": entry.get("n_pos"), "n_neg": entry.get("n_neg")})
                    rows.append(row)
                    if res.predictions is not None:
                        for meta_col, meta_arr in (entry.get("meta") or {}).items():
                            res.predictions[f"meta__{meta_col}"] = np.asarray(meta_arr)[te]
                        res.predictions["gaia_source_id"] = np.asarray(star_ids)[te]
                        predictions.setdefault((name, mode), {})[(probe_name, space_name)] = res.predictions
                    elapsed = time.time() - t0
                    primary = "R2" if kind == "regression" else "roc_auc"
                    print(f"  {name:<22s} {mode:<5s} {space_name:<8s} {probe_name:<8s} "
                          f"n_tr={res.n_train:>6d} n_te={res.n_test:>6d} "
                          f"{primary}={row.get(primary, float('nan')):.3f} "
                          f"({elapsed:.1f}s)")
    return rows, predictions


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render_report(rows: list[dict], run_name: str, ckpt_name: str) -> str:
    """One concept per section, one table per concept."""
    lines = [
        f"# Fine-tune probe report — {run_name}",
        "",
        f"Checkpoint: `{ckpt_name}`",
        f"Feature spaces: {', '.join(FEATURE_SPACES)} "
        f"(shared = 6×d_shared concat; shared_mean = masked mean across mods (d_shared); "
        f"residual = 6×d_res concat; full = shared ⊕ residual; "
        f"mean_full = shared_mean ⊕ residual)",
        f"Probes: regression={list(REGRESSION_PROBES)}, classification={list(CLASSIFICATION_PROBES)}",
        f"Split modes: full (80/20 random), clean (alignment_test held out)",
        "",
    ]
    labels = sorted({r["label"] for r in rows})
    for lbl in labels:
        lrows = [r for r in rows if r["label"] == lbl]
        if not lrows:
            continue
        kind = lrows[0]["kind"]
        lines.append(f"## {lbl}  ({kind}, source={lrows[0]['source']})")
        lines.append("")
        modes = sorted({r["split_mode"] for r in lrows})
        if kind == "regression":
            lines.append("| mode | space | probe | n_train | n_test | R² | RMSE | MAE | bias | r | R² 95% CI |")
            lines.append("|------|-------|-------|---------|--------|----|------|-----|------|---|-----------|")
        else:
            lines.append("| mode | space | probe | n_train | n_test | ROC-AUC | PR-AUC | acc | bal_acc | precision | recall | F1 | ROC-AUC 95% CI |")
            lines.append("|------|-------|-------|---------|--------|---------|--------|-----|---------|-----------|--------|----|----------------|")
        for r in sorted(lrows, key=lambda x: (x["split_mode"], x["space"], x["probe"])):
            if kind == "regression":
                lines.append(
                    f"| {r['split_mode']} | {r['space']} | {r['probe']} | "
                    f"{r['n_train']} | {r['n_test']} | "
                    f"{r.get('R2', float('nan')):.3f} | "
                    f"{r.get('RMSE', float('nan')):.3f} | "
                    f"{r.get('MAE', float('nan')):.3f} | "
                    f"{r.get('bias', float('nan')):+.3f} | "
                    f"{r.get('pearson_r', float('nan')):.3f} | "
                    f"[{r.get('R2_ci_lo', float('nan')):.3f}, {r.get('R2_ci_hi', float('nan')):.3f}] |"
                )
            else:
                lines.append(
                    f"| {r['split_mode']} | {r['space']} | {r['probe']} | "
                    f"{r['n_train']} | {r['n_test']} | "
                    f"{r.get('roc_auc', float('nan')):.3f} | "
                    f"{r.get('pr_auc', float('nan')):.3f} | "
                    f"{r.get('accuracy', float('nan')):.3f} | "
                    f"{r.get('balanced_accuracy', float('nan')):.3f} | "
                    f"{r.get('precision', float('nan')):.3f} | "
                    f"{r.get('recall', float('nan')):.3f} | "
                    f"{r.get('f1', float('nan')):.3f} | "
                    f"[{r.get('roc_auc_ci_lo', float('nan')):.3f}, {r.get('roc_auc_ci_hi', float('nan')):.3f}] |"
                )
        # Plot links for this concept (relative to the run dir).
        for mode in modes:
            if kind == "regression":
                rel = f"fine_tune_plots/regression/{lbl}__{mode}.png"
                lines.append(f"- scatter ({mode}): `{rel}`")
            else:
                base = f"fine_tune_plots/classification/{lbl}__{mode}"
                lines.append(f"- confusion ({mode}): `{base}__confmat.png`")
                lines.append(f"- ROC ({mode}): `{base}__roc.png`")
                lines.append(f"- PR ({mode}): `{base}__pr.png`")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Top-level eval
# ---------------------------------------------------------------------------

def _dump_prediction_csv(label: str, mode: str, pred_dict: dict, uq: dict | None,
                         master_path: str, out_csv: Path, target_name: str) -> None:
    """Per-star TEST-set prediction CSV for the dashboard (regression labels).

    Mirrors age_regime_split's dump: one row per held-out star, carrying
    gaia_source_id, target + point prediction + residual, the CQR-calibrated
    quantile band, any categorical meta, and physical params joined from the
    master table by gaia_source_id. Generic columns — the dashboard needs no
    special-casing.
    """
    import pandas as pd
    sid = np.asarray(pred_dict["gaia_source_id"]).astype(np.int64)
    y_true = np.asarray(pred_dict["y_true"], dtype=float)
    y_pred = np.asarray(pred_dict["y_pred"], dtype=float)
    n = len(sid)
    d: dict = {
        "gaia_source_id": sid,
        "split": np.full(n, mode),
        f"target_{target_name}": y_true,
        f"pred_{target_name}": y_pred,
        "residual": y_pred - y_true,
        "abs_residual": np.abs(y_pred - y_true),
    }
    # Modality-dropped predictions (same probe, dropout modalities zeroed) —
    # lets post-hoc analysis stratify the without-them recovery per star.
    if "y_pred_drop" in pred_dict:
        yp_d = np.asarray(pred_dict["y_pred_drop"], dtype=float)
        d[f"pred_{target_name}_drop"] = yp_d
        d["residual_drop"] = yp_d - y_true
        d["abs_residual_drop"] = np.abs(yp_d - y_true)
    for k, v in pred_dict.items():            # categorical meta (e.g. teff_class)
        if k.startswith("meta__"):
            d[k[len("meta__"):]] = np.asarray(v)
        elif k.startswith("presence__"):      # per-modality encoder-input bits
            d[k[len("presence__"):]] = np.asarray(v).astype(int)
    # CQR-calibrated (+ raw) quantile bands from the UQ payload.
    if uq is not None and uq.get("preds_q_cqr") is not None:
        q = list(uq["quantiles"])
        cqr = np.asarray(uq["preds_q_cqr"], dtype=float)
        raw = np.asarray(uq["preds_q_raw"], dtype=float)
        for j, qq in enumerate(q):
            nm = f"q{int(round(qq * 1000)):03d}"     # 0.025->q025, 0.5->q500
            d[f"pred_{nm}"] = cqr[:, j]
            d[f"pred_{nm}_raw"] = raw[:, j]
        if len(q) == 5:                              # standard 95/68 layout
            d["pred_lo95"], d["pred_lo68"], d["pred_median"], d["pred_hi68"], d["pred_hi95"] = (
                cqr[:, 0], cqr[:, 1], cqr[:, 2], cqr[:, 3], cqr[:, 4])
            d["width95"] = cqr[:, 4] - cqr[:, 0]
            d["width68"] = cqr[:, 3] - cqr[:, 1]
            d["covered_95"] = ((y_true >= cqr[:, 0]) & (y_true <= cqr[:, 4])).astype(int)
    df = pd.DataFrame(d)

    phys_cols = ["teff", "logg", "feh", "ruwe", "teff_gspphot", "logg_gspphot",
                 "mh_gspphot", "phot_g_mean_mag", "phot_bp_mean_mag",
                 "phot_rp_mean_mag", "parallax"]
    try:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(master_path).schema.names)
        cols = [c for c in phys_cols if c in avail]
        m = (pd.read_parquet(master_path, columns=["gaia_source_id"] + cols)
             .drop_duplicates("gaia_source_id").set_index("gaia_source_id"))
        join = m.reindex(df["gaia_source_id"].values).reset_index(drop=True)
        if {"phot_bp_mean_mag", "phot_rp_mean_mag"}.issubset(join.columns):
            join["bp_rp"] = join["phot_bp_mean_mag"] - join["phot_rp_mean_mag"]
        df = pd.concat([df, join], axis=1)
    except Exception as exc:  # noqa: BLE001 - join is best-effort
        print(f"  [dump] master-table join skipped: {exc}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"  [dump] {label}__{mode} → {out_csv} ({len(df)} rows, {df.shape[1]} cols)")


def run_fine_tune(run_dir: Path, checkpoint: str = "best_checkpoint.pt",
                  batch_size: int = 64, num_workers: int = 4,
                  selected_only: bool = False,
                  cal_fraction: float = 0.15,
                  quantiles: tuple = DEFAULT_QUANTILES,
                  conformal_alphas: tuple = DEFAULT_CONFORMAL_ALPHAS,
                  gaia_aux: bool = False,
                  kinematics_aux: bool = False,
                  output_tag: str = "",
                  density_alpha: float = 0.0,
                  error_weight: bool = False,
                  error_weight_floor: float = 0.05,
                  error_weight_power: float = 2.0,
                  cluster_constraint: bool = False,
                  cluster_lambda: float = 1.0,
                  cluster_huber_delta: float = 0.1,
                  cluster_pack_K: int = 8,
                  cluster_pack_k: int = 8,
                  cluster_membership_path: str | None = None,
                  fallback_root: str | None = None,
                  ablate_modalities: set[str] | None = None,
                  modality_dropout_p: float = 0.0,
                  dropout_modalities: set[str] | None = None,
                  dropout_joint: bool = False,
                  drop_eval_ablate: bool = False,
                  only_labels: set[str] | None = None,
                  dump_predictions: bool = False) -> dict:
    print(f"[fine_tune] run_dir={run_dir} ckpt={checkpoint}")
    cfg = json.load(open(run_dir / "config.json"))
    splits_dir = cfg["splits_dir"]

    # Dataset. For v11/v12 (aux_enabled=True in saved cfg) the encoder
    # forward REQUIRES aux input — without it the latent backbone raises
    # "DualStreamBackbone built with aux_dim > 0 but forward() called
    # without aux= argument". So we always honor the saved aux flags even
    # when running fine-tune WITHOUT --gaia-aux/--kinematics-aux (the
    # latter only control whether aux is concat'd to probe FEATURES,
    # independent of whether the encoder consumes it internally).
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"],
        master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"),
        mode="aligned",
        modalities=cfg.get("modalities"),
        cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
        fallback_root=fallback_root,
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)

    # Identify the union of labelled stars to avoid extracting on the full
    # 966k aligned set (extract is the dominant cost). When ``only_labels`` is
    # set, restrict the union to those labels' coverage so we extract only the
    # relevant subset (e.g. ~307k activity stars instead of 966k).
    label_entries_all = load_all(all_kids)
    if only_labels:
        label_entries_all = [e for e in label_entries_all
                             if e["name"] in only_labels]
        if not label_entries_all:
            raise ValueError(f"--only-labels {sorted(only_labels)} matched no "
                             f"known labels")
    label_union = np.zeros(len(all_kids), dtype=bool)
    for e in label_entries_all:
        label_union |= np.isfinite(e["y"])
    scope = (f"label(s) {sorted(only_labels)}" if only_labels
             else "at least one label")
    print(f"[fine_tune] {int(label_union.sum())}/{len(all_kids)} stars have {scope}")

    labelled_idx = np.flatnonzero(label_union).tolist()
    sub_kids = all_kids[label_union]

    val_loader = DataLoader(
        Subset(dataset, labelled_idx), batch_size=batch_size, shuffle=False,
        collate_fn=collate_records, num_workers=num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = run_dir / checkpoint
    print(f"[fine_tune] loading checkpoint {ckpt_path}...")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    # attach_v1_backbone_shim: no-op where a real DualStreamBackbone exists
    # (astro_perceiver). On the backbone-free encoders (align_vanilla_*,
    # align_naive_vicreg/jepa) latent_backbone is None and this path would
    # AttributeError; the shim exposes the shared/residual heads instead.
    module = _build_module_from_checkpoint(
        ckpt, dataset.modality_dims, device, attach_v1_backbone_shim=True)
    print(f"[fine_tune] module: {module.num_parameters():,} params on {device}")

    ablate = set(ablate_modalities or ())
    if ablate:
        print(f"[fine_tune] ABLATING modalities at encode time: {sorted(ablate)} "
              f"(dropped from the encoder input → predicted from the rest)")
    print(f"[fine_tune] extracting tokens on labelled subset...")
    t0 = time.time()
    # include_raw=False: the runner only consumes shared/residual tokens +
    # modality_mask + star_ids (never raw_features). Dropping the frozen
    # encoder z_i accumulation saves ~22 GB on the 966k labelled set — the
    # difference between fitting under a 64 GB cgroup cap and an OOM-kill.
    extracted = extract_tokens(module, val_loader, device, include_raw=False,
                               ablate_modalities=ablate)
    print(f"[fine_tune] tokens extracted in {time.time() - t0:.1f}s")

    star_ids = np.asarray(extracted["star_ids"], dtype=np.int64)
    mods = list(extracted["shared_tokens"].keys())
    def _spaces_from(ex: dict) -> dict:
        """All feature spaces for one extraction (same modality order)."""
        sp = _build_spaces(ex["shared_tokens"], ex["residual_tokens"], mods)
        # Masked mean across modalities — per-mod shared tokens have cos sim
        # >0.99 in v10_smooth1_einv, so the 6×64 concat is mostly redundant.
        # This 64-d vector tests if a single fused shared dimension suffices.
        # NOTE the mask: an ablated modality has modality_mask=False, so it is
        # excluded from BOTH the numerator and the denominator here — which is
        # exactly what makes the --drop-eval-ablate matrix a faithful "modality
        # absent" input rather than a residual-only blanking.
        st = np.stack([ex["shared_tokens"][m] for m in mods], axis=1)   # [N, M, d_shared]
        mm = np.stack([ex["modality_mask"][m] for m in mods], axis=1).astype(np.float32)  # [N, M]
        sp["shared_mean"] = ((st * mm[:, :, None]).sum(axis=1)
                             / mm.sum(axis=1, keepdims=True).clip(min=1.0))
        sp["mean_full"] = np.concatenate([sp["shared_mean"], sp["residual"]], axis=1)
        return sp

    spaces = _spaces_from(extracted)
    shared_stack = np.stack([extracted["shared_tokens"][m] for m in mods], axis=1)  # [N, M, d_shared]
    print(f"[fine_tune] spaces: " + ", ".join(f"{k}={v.shape[1]}d" for k, v in spaces.items()))

    # Per-space modality-token layout for the cross-modality transformer probe.
    # Each entry is a list of (chunk_dim, count) groups; consecutive groups
    # describe the flat-vector layout the same way the spaces were built.
    d_shared = shared_stack.shape[2]
    d_res = extracted["residual_tokens"][mods[0]].shape[1]
    M = len(mods)
    space_meta = {
        "shared":      [(d_shared, M)],
        "shared_mean": [(d_shared, 1)],
        "residual":    [(d_res, M)],
        "full":        [(d_shared, M), (d_res, M)],
        "mean_full":   [(d_shared, 1), (d_res, M)],
    }

    # Per-space modality column groups for fine-tune-time modality dropout.
    # Maps space → {groups: [cols per droppable modality], eligible, drop_cols}.
    # A modality's "droppable" columns are the per-modality blocks attributable
    # to it in that space's layout. In mean_full the shared part is a masked
    # MEAN (not per-modality), so only the modality's RESIDUAL block is
    # droppable — which is exactly where modality-SPECIFIC signal (e.g. the
    # LAMOST Ca II H&K activity) lives; the shared cross-modal part the other
    # modalities also carry is intentionally retained. Aux blocks are appended
    # AFTER these positions, so the indices are valid with or without aux.
    # Built when dropout modalities are named OR a training p is set. Naming
    # modalities WITHOUT p>0 still enables the without-them *_drop eval on a
    # vanilla-trained probe (the A/B baseline for "does dropout TRAINING help
    # recovery?"). p>0 additionally turns on the training-time dropout.
    modality_dropout_by_space: dict | None = None
    drop_names: set[str] = set()
    if modality_dropout_p > 0 or dropout_modalities:
        drop_names = set(dropout_modalities or ())
        if not drop_names or "random" in drop_names or "all" in drop_names:
            drop_names = set(mods)
        drop_idx = [(m, i) for i, m in enumerate(mods) if m in drop_names]

        def _cols(space_name: str, i: int) -> np.ndarray:
            if space_name == "shared":
                return np.arange(i * d_shared, (i + 1) * d_shared)
            if space_name == "residual":
                return np.arange(i * d_res, (i + 1) * d_res)
            if space_name == "full":
                return np.concatenate([
                    np.arange(i * d_shared, (i + 1) * d_shared),
                    M * d_shared + np.arange(i * d_res, (i + 1) * d_res)])
            if space_name == "mean_full":
                return d_shared + np.arange(i * d_res, (i + 1) * d_res)
            return np.array([], dtype=int)  # shared_mean: no per-modality cols

        modality_dropout_by_space = {}
        for sp in space_meta:
            groups = [_cols(sp, i) for _, i in drop_idx]
            groups = [g for g in groups if len(g) > 0]
            if not groups:
                continue
            # The per-sample dropout picks ONE eligible group; with several
            # named modalities that never trains the all-of-them-absent
            # condition the *_drop eval measures. --dropout-joint merges the
            # named modalities into a single droppable unit so train-time
            # dropout matches the eval (single-modality tasks unaffected).
            if dropout_joint and len(groups) > 1:
                groups = [np.concatenate(groups)]
            modality_dropout_by_space[sp] = {
                "groups": groups,
                "eligible": list(range(len(groups))),
                "drop_cols": np.concatenate(groups),
            }
        print(f"[fine_tune] modality_dropout p={modality_dropout_p} on "
              f"{sorted(drop_names)}{' (joint)' if dropout_joint else ''} "
              f"(MLP regression probes); per-space cols "
              f"built for {sorted(modality_dropout_by_space)}")

    # FAITHFUL drop eval (--drop-eval-ablate): a SECOND encoder forward with the
    # dropout modalities ablated from the input, giving a parallel feature
    # matrix on which the trained probe is re-scored. Without this the *_drop
    # metrics come from zeroing the modality's residual columns, which leaves it
    # inside the mean_full shared_mean and so over-states cross-modal recovery.
    # Only this version is comparable to the transformer arms' testdrop numbers
    # (activity_xgb.py masks the modality before the backbone the same way).
    # Costs one extra extraction pass (the dominant runtime), hence opt-in.
    spaces_drop: dict | None = None
    if drop_eval_ablate:
        if not drop_names:
            raise ValueError("--drop-eval-ablate requires --dropout-modalities")
        print(f"[fine_tune] drop-eval-ablate: 2nd extraction with "
              f"{sorted(drop_names)} ablated at encode time...")
        t0 = time.time()
        extracted_drop = extract_tokens(module, val_loader, device,
                                        include_raw=False,
                                        ablate_modalities=set(drop_names))
        print(f"[fine_tune] drop tokens extracted in {time.time() - t0:.1f}s")
        drop_ids = np.asarray(extracted_drop["star_ids"], dtype=np.int64)
        if not np.array_equal(drop_ids, star_ids):
            raise RuntimeError(
                "drop-eval-ablate: 2nd extraction returned a different star "
                "order — the drop matrix would be row-misaligned with y/splits")
        spaces_drop = _spaces_from(extracted_drop)
        for m in sorted(drop_names):
            if m in extracted_drop["modality_mask"]:
                frac = float(np.mean(extracted_drop["modality_mask"][m]))
                if frac > 0:
                    raise RuntimeError(
                        f"drop-eval-ablate: {m} still present in {frac:.1%} of "
                        f"rows after ablation — the drop is not faithful")
        surv = np.mean([extracted_drop["modality_mask"][m]
                        for m in mods if m not in drop_names], axis=0)
        print(f"[fine_tune] drop-eval-ablate: after ablation "
              f"{float(np.mean(surv > 0)) * 100:.1f}% of stars keep >=1 "
              f"other modality")

    # Gaia astrometric aux features (RUWE, AEN, parallax, PM, G-mag, ...).
    # NSS-informative DR3 columns NOT seen by the Gaia encoder (XP→TEFF) — see
    # datasets.load_gaia_aux. Appended to every feature space; for the
    # transformer probe each space picks up an extra (chunk_dim=8, count=1)
    # token, so aux participates as another "modality" alongside the 6
    # existing ones.
    gaia_aux_meta: dict | None = None
    master_path = cfg["master_path"]  # also used by the --dump-predictions join
    if gaia_aux:
        print(f"[fine_tune] gaia_aux: loading from {master_path}")
        aux = load_gaia_aux(star_ids, master_path)
        aux_X = aux["X"]
        n_aux = aux_X.shape[1]
        print(f"[fine_tune] gaia_aux: shape={aux_X.shape}, "
              f"features={aux['feature_names']}")
        for name in list(spaces.keys()):
            spaces[name] = np.concatenate([spaces[name], aux_X], axis=1)
            space_meta[name] = list(space_meta[name]) + [(n_aux, 1)]
            # The drop matrix must stay column-identical to the primary one —
            # the probe is trained on the latter and scored on the former.
            if spaces_drop is not None:
                spaces_drop[name] = np.concatenate([spaces_drop[name], aux_X],
                                                   axis=1)
        gaia_aux_meta = {"feature_names": aux["feature_names"], "n_features": n_aux}
        print(f"[fine_tune] spaces (with aux): " +
              ", ".join(f"{k}={v.shape[1]}d" for k, v in spaces.items()))

    # Kinematics aux: U, V, W, sigma derived from Gaia astrometry + RV via
    # scripts/build_kinematics_table.py. Kinematic-age proxy via disk-heating
    # (sigma grows with stellar age). Independent of gaia_aux — appended as a
    # SEPARATE modality token so the transformer probe can attend to it
    # distinctly from the astrometric-quality aux.
    kinematics_aux_meta: dict | None = None
    if kinematics_aux:
        print(f"[fine_tune] kinematics_aux: loading from labeled_datasets/kinematics_dataset.parquet")
        kin = load_kinematics_aux(star_ids)
        kin_X = kin["X"]
        n_kin = kin_X.shape[1]
        print(f"[fine_tune] kinematics_aux: shape={kin_X.shape}, "
              f"features={kin['feature_names']}")
        for name in list(spaces.keys()):
            spaces[name] = np.concatenate([spaces[name], kin_X], axis=1)
            space_meta[name] = list(space_meta[name]) + [(n_kin, 1)]
            if spaces_drop is not None:
                spaces_drop[name] = np.concatenate([spaces_drop[name], kin_X],
                                                   axis=1)
        kinematics_aux_meta = {"feature_names": kin["feature_names"], "n_features": n_kin}
        print(f"[fine_tune] spaces (with kinematics_aux): " +
              ", ".join(f"{k}={v.shape[1]}d" for k, v in spaces.items()))

    # Re-derive label entries against this exact star_ids order so indices align.
    label_entries = load_all(star_ids)

    # Open-cluster membership for the within-cluster equality constraint
    # (regularizer applied to the age MLP probe at training time only). When
    # disabled this is None; the runner only reads it for the "age" target
    # inside run_matrix_selected.
    cluster_constraint_kwargs = None
    cluster_membership_meta: dict | None = None
    if cluster_constraint:
        cm = load_cluster_membership(star_ids, cluster_path=cluster_membership_path)
        cluster_constraint_kwargs = {
            "cluster_ids":          cm["cluster_id_int"],
            "p_member":             cm["p_member"],
            "cluster_lambda":       float(cluster_lambda),
            "cluster_huber_delta":  float(cluster_huber_delta),
            "cluster_pack_K":       int(cluster_pack_K),
            "cluster_pack_k":       int(cluster_pack_k),
        }
        cluster_membership_meta = {
            "n_members": int(cm["n_members"]),
            "n_clusters": int(cm["n_clusters"]),
            "cluster_lambda": float(cluster_lambda),
            "cluster_huber_delta": float(cluster_huber_delta),
            "cluster_pack_K": int(cluster_pack_K),
            "cluster_pack_k": int(cluster_pack_k),
        }
        print(f"[fine_tune] cluster_constraint enabled: "
              f"{cm['n_members']:,} cluster stars / {cm['n_clusters']:,} clusters "
              f"in labelled subset; lambda={cluster_lambda} delta={cluster_huber_delta}")

    test_kids = _load_split_kids(splits_dir, "test")
    print(f"[fine_tune] alignment_test split: {len(test_kids)} stars")
    if selected_only:
        print(f"[fine_tune] running selected-only matrix with UQ "
              f"(cal_fraction={cal_fraction}, quantiles={list(quantiles)}, "
              f"conformal_alphas={list(conformal_alphas)})...")
        rows, predictions, uq_payloads = run_matrix_selected(
            spaces, label_entries, star_ids, test_kids,
            selected=SELECTED_PROBE_PER_LABEL, space_meta=space_meta,
            cal_fraction=cal_fraction, quantiles=quantiles,
            conformal_alphas=conformal_alphas,
            presence_bits={f"has_{m}": extracted["modality_mask"][m]
                           for m in mods},
            density_alpha=density_alpha,
            error_weight=error_weight,
            error_weight_floor=error_weight_floor,
            error_weight_power=error_weight_power,
            cluster_constraint_kwargs=cluster_constraint_kwargs,
            modality_dropout_p=modality_dropout_p,
            modality_dropout_by_space=modality_dropout_by_space,
            spaces_drop=spaces_drop,
            only_labels=only_labels,
        )
    else:
        print(f"[fine_tune] running probe matrix...")
        rows, predictions = run_matrix(spaces, label_entries, star_ids, test_kids,
                                        space_meta=space_meta)
        uq_payloads = {}

    # Persist. ``output_tag`` is appended to every artifact filename so that
    # ablation variants (e.g. ``--gaia-aux``) don't clobber the baseline run.
    tag_suffix = f"_{output_tag}" if output_tag else ""
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": checkpoint,
        "feature_spaces": list(FEATURE_SPACES),
        "regression_probes": list(REGRESSION_PROBES),
        "classification_probes": list(CLASSIFICATION_PROBES),
        "split_modes": list(SPLIT_MODES),
        "n_labelled_stars": int(label_union.sum()),
        "selected_only": selected_only,
        "cal_fraction": cal_fraction if selected_only else None,
        "quantiles": list(quantiles) if selected_only else None,
        "conformal_alphas": list(conformal_alphas) if selected_only else None,
        "selected_probe_per_label": (
            SELECTED_PROBE_PER_LABEL if selected_only else None),
        "gaia_aux": bool(gaia_aux),
        "gaia_aux_features": (gaia_aux_meta["feature_names"] if gaia_aux_meta else None),
        "kinematics_aux": bool(kinematics_aux),
        "kinematics_aux_features": (kinematics_aux_meta["feature_names"]
                                    if kinematics_aux_meta else None),
        "density_alpha": float(density_alpha) if density_alpha > 0 else 0.0,
        "cluster_constraint": bool(cluster_constraint),
        "cluster_constraint_meta": cluster_membership_meta,
        "ablate_modalities": sorted(ablate) if ablate else [],
        "modality_dropout_p": float(modality_dropout_p) if modality_dropout_p > 0 else 0.0,
        "dropout_modalities": (sorted(dropout_modalities)
                               if (modality_dropout_p > 0 and dropout_modalities) else []),
        # How the *_drop metrics were produced. "ablate" = faithful 2nd encoder
        # forward without the modality (comparable to the transformer arms);
        # "feature_zero" = residual columns blanked, modality still inside the
        # mean_full shared_mean, so R2_drop is an upper bound.
        "drop_eval_mode": ("ablate" if drop_eval_ablate else "feature_zero"),
        "dropout_joint": bool(dropout_joint),
        "only_labels": sorted(only_labels) if only_labels else [],
        "output_tag": output_tag,
        "rows": rows,
    }
    out_json = run_dir / f"fine_tune_summary{tag_suffix}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[fine_tune] summary → {out_json}")

    report_md = render_report(rows, run_dir.name, checkpoint)
    out_md = run_dir / f"fine_tune_report{tag_suffix}.md"
    out_md.write_text(report_md)
    print(f"[fine_tune] report → {out_md}")

    # Plots + raw prediction NPZs (grouped per label × split_mode).
    plots_dir = run_dir / f"fine_tune_plots{tag_suffix}"
    preds_dir = run_dir / f"fine_tune_predictions{tag_suffix}"
    plots_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    by_group: dict = {}
    for row in rows:
        by_group.setdefault((row["label"], row["split_mode"]), []).append(row)

    for (label, mode), grp_rows in by_group.items():
        kind = grp_rows[0]["kind"]
        target_name = next((e.get("target_name", label) for e in label_entries
                            if e.get("name") == label), label)
        preds_for_group = predictions.get((label, mode), {})

        # Persist predictions per group as a single NPZ for re-plotting.
        npz_payload: dict = {}
        for (probe, space), p in preds_for_group.items():
            tag = f"{probe}__{space}"
            for k, v in p.items():
                npz_payload[f"{tag}__{k}"] = v
        if npz_payload:
            np.savez_compressed(
                preds_dir / f"{label}__{mode}.npz", **npz_payload,
            )

        if not preds_for_group:
            continue
        try:
            if kind == "regression":
                plot_regression_grid(
                    preds_for_group, grp_rows, label, mode, target_name,
                    plots_dir / "regression" / f"{label}__{mode}.png",
                )
            else:
                plot_confusion_grid(
                    preds_for_group, grp_rows, label, mode,
                    plots_dir / "classification" / f"{label}__{mode}__confmat.png",
                )
                plot_classification_curves(
                    preds_for_group, grp_rows, label, mode,
                    plots_dir / "classification" / f"{label}__{mode}__roc.png",
                    plots_dir / "classification" / f"{label}__{mode}__pr.png",
                )
        except Exception as exc:
            print(f"  [plots] {label}/{mode} FAILED: {exc}")

        # Selected-mode UQ plots and richer payload persistence.
        uq = uq_payloads.get((label, mode))
        if uq is None:
            continue
        # Persist the UQ arrays alongside the predictions NPZ.
        uq_npz: dict = {}
        if kind == "regression":
            uq_npz["preds_q_raw"] = uq["preds_q_raw"]
            uq_npz["preds_q_cqr"] = uq["preds_q_cqr"]
            uq_npz["quantiles"] = np.asarray(uq["quantiles"], dtype=np.float64)
        else:
            uq_npz["p_raw"] = uq["p_raw"]
            uq_npz["p_cal"] = uq["p_cal"]
            for k in ("bin_centers", "bin_acc", "bin_conf", "bin_count"):
                uq_npz[f"reliability_raw_{k}"] = uq["reliability_raw"][k]
                uq_npz[f"reliability_cal_{k}"] = uq["reliability_cal"][k]
        if uq.get("y_true") is not None:
            uq_npz["y_true"] = uq["y_true"]
        np.savez_compressed(preds_dir / f"{label}__{mode}__uq.npz", **uq_npz)

        # Optional per-star dashboard CSV (gaia_source_id + bands + physical
        # join), for regression labels. Pulls the selected probe/space pred dict.
        if dump_predictions and kind == "regression":
            pdict = preds_for_group.get((uq.get("probe"), uq.get("space")))
            if pdict is not None and "gaia_source_id" in pdict:
                try:
                    _dump_prediction_csv(
                        label, mode, pdict, uq, master_path,
                        preds_dir / f"{label}__{mode}.csv", target_name)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [dump] {label}/{mode} CSV FAILED: {exc}")
            else:
                print(f"  [dump] {label}/{mode}: no gaia_source_id in preds; skip CSV")

        try:
            if kind == "regression":
                plot_cqr_regression(
                    uq, target_name=target_name, label=label, split_mode=mode,
                    out_path=plots_dir / "regression_uq" / f"{label}__{mode}__cqr.png",
                )
                # UQ-aware median scatter coloured by CQR 95% width.
                preds_q = np.asarray(uq["preds_q_cqr"], dtype=np.float64)
                quantiles = list(uq["quantiles"])
                n_q = len(quantiles); n_pairs = n_q // 2
                median_idx = int(np.argmin([abs(q - 0.5) for q in quantiles]))
                width_outer = preds_q[:, -1] - preds_q[:, 0]
                inner_lo, inner_hi = (1, -2) if n_pairs >= 2 else (0, -1)
                width_inner = preds_q[:, inner_hi] - preds_q[:, inner_lo]
                outer_pct = int(round((quantiles[-1] - quantiles[0]) * 100))
                inner_pct = int(round((quantiles[inner_hi] - quantiles[inner_lo]) * 100))
                cqr_pairs = uq.get("cqr_pairs") or []
                outer_cov = next((p["coverage"] for p in cqr_pairs
                                   if int(round(p["nominal"] * 100)) == outer_pct), None)
                inner_cov = next((p["coverage"] for p in cqr_pairs
                                   if int(round(p["nominal"] * 100)) == inner_pct), None)
                plot_regression_scatter_uq(
                    np.asarray(uq["y_true"], dtype=np.float64),
                    preds_q[:, median_idx], width_outer, width_inner,
                    target_name=target_name, label=label, split_mode=mode,
                    out_path=plots_dir / "regression_uq" / f"{label}__{mode}__scatter_uq.png",
                    probe=uq.get("probe", "?"), space=uq.get("space", "?"),
                    outer_pct=outer_pct, inner_pct=inner_pct,
                    outer_cov=outer_cov, inner_cov=inner_cov,
                )
                # Categorical scatter(s) — one per meta column injected by
                # the runner (e.g. age_consensus_source). Same CQR-median
                # y_pred as scatter_uq above for direct comparability.
                meta_keys_seen: set[str] = set()
                for (_pn, _sp), p in preds_for_group.items():
                    for k in p:
                        if not k.startswith("meta__"):
                            continue
                        col_name = k[len("meta__"):]
                        if col_name in meta_keys_seen:
                            continue
                        meta_keys_seen.add(col_name)
                        plot_regression_scatter_by_category(
                            np.asarray(uq["y_true"], dtype=np.float64),
                            preds_q[:, median_idx],
                            categories=p[k],
                            target_name=target_name, label=label,
                            split_mode=mode, probe=uq.get("probe", "?"),
                            space=uq.get("space", "?"), category_name=col_name,
                            out_path=plots_dir / "regression_uq"
                                / f"{label}__{mode}__scatter_by_{col_name}.png",
                        )
            else:
                plot_reliability_and_setsize(
                    uq, label=label, split_mode=mode,
                    out_path=plots_dir / "classification_uq" / f"{label}__{mode}__uq.png",
                )
                plot_classification_confidence(
                    np.asarray(uq["p_cal"], dtype=np.float64),
                    np.asarray(uq["y_true"], dtype=np.int32),
                    label=label, split_mode=mode,
                    out_path=plots_dir / "classification_uq" / f"{label}__{mode}__confidence.png",
                    probe=uq.get("probe", "?"), space=uq.get("space", "?"),
                )
        except Exception as exc:
            print(f"  [plots] UQ {label}/{mode} FAILED: {exc}")

    print(f"[fine_tune] plots → {plots_dir}")
    print(f"[fine_tune] predictions → {preds_dir}")
    return summary


def _parse_floats(s: str) -> tuple:
    return tuple(float(x) for x in s.split(",") if x.strip())


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune probe matrix on an alignment checkpoint.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", default="best_checkpoint.pt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--selected-only", action="store_true",
                   help="Skip the full matrix; only fit SELECTED_PROBE_PER_LABEL "
                        "entries, with 3-way splits + CQR + cls calibration.")
    p.add_argument("--cal-fraction", type=float, default=0.15,
                   help="Fraction of (eligible | non-test) used for the "
                        "calibration split. Only used with --selected-only.")
    p.add_argument("--quantiles", type=_parse_floats,
                   default=DEFAULT_QUANTILES,
                   help="Comma-separated ascending quantiles for CQR "
                        "(e.g. 0.025,0.16,0.5,0.84,0.975).")
    p.add_argument("--conformal-alphas", type=_parse_floats,
                   default=DEFAULT_CONFORMAL_ALPHAS,
                   help="Comma-separated mis-coverage targets for classification "
                        "conformal sets (e.g. 0.1,0.32 → 90%% + 68%%).")
    p.add_argument("--gaia-aux", action="store_true",
                   help="Concat NSS-informative Gaia DR3 features (RUWE, AEN, "
                        "parallax, PM, G-mag, parallax_over_error) to every "
                        "feature space. The Gaia encoder was trained on BP/RP "
                        "XP spectra → TEFF only, so these astrometric-quality "
                        "channels are absent from the alignment features. "
                        "Transformer probe consumes aux as a new modality token.")
    p.add_argument("--kinematics-aux", action="store_true",
                   help="Concat Galactic kinematic features (U, V, W, sigma) "
                        "from labeled_datasets/kinematics_dataset.parquet to "
                        "every feature space. Disk-heating velocity dispersion "
                        "is an age proxy independent of any chronology catalog. "
                        "Independent of --gaia-aux; can be combined. "
                        "Appears as its own modality token to the transformer probe.")
    p.add_argument("--output-tag", default="",
                   help="Suffix appended to every output artifact name "
                        "(fine_tune_summary_<tag>.json, fine_tune_report_<tag>.md, "
                        "fine_tune_plots_<tag>/, fine_tune_predictions_<tag>/). "
                        "Use to keep ablation variants from clobbering each other.")
    p.add_argument("--density-alpha", type=float, default=0.0,
                   help="Density-balanced regression loss: per-sample weight "
                        "∝ density(y_train)^(-alpha). alpha=0 (default) is "
                        "uniform; alpha=0.5 is 1/sqrt(density) (gentle "
                        "balance); alpha=1.0 is 1/density (full balance). "
                        "Only applies to regression probes (age, inclination). "
                        "Calibration split stays unweighted to preserve "
                        "marginal CQR coverage.")
    p.add_argument("--error-weight", action="store_true",
                   help="Inverse-variance (error-weighted) regression loss: "
                        "per-sample weight ∝ 1/(std²+floor²)^(power/2) from a "
                        "per-star label std (currently activity's e_logRpHKcl). "
                        "Undoes regression dilution from noisy labels (the "
                        "inactive R'HK tail). Combines multiplicatively with "
                        "--density-alpha. Cal split stays unweighted. No-op for "
                        "labels without a per-star std.")
    p.add_argument("--error-weight-floor", type=float, default=0.05,
                   help="Label-noise floor (dex) capping the weight of the "
                        "best-measured stars; ≈ irreducible logR'HK noise. "
                        "Default 0.05.")
    p.add_argument("--error-weight-power", type=float, default=2.0,
                   help="2.0 = inverse-variance (Gaussian MLE); 1.0 = 1/std "
                        "(gentler). Default 2.0.")
    p.add_argument("--cluster-constraint", action="store_true",
                   help="Apply a within-cluster equality penalty to the age "
                        "MLP probe at training time. Members of an open "
                        "cluster are coeval, so their log-age predictions "
                        "should agree. Uses labeled_datasets/"
                        "cluster_membership.parquet (Hunt+2023 + ChronoFlow). "
                        "Each batch reserves K cluster-packs of k members so "
                        "the constraint actually fires (otherwise the OC "
                        "fraction <1%% of training pool wouldn't surface).")
    p.add_argument("--cluster-lambda", type=float, default=1.0,
                   help="Weight on the within-cluster penalty term (default "
                        "1.0). Only consumed when --cluster-constraint is set.")
    p.add_argument("--cluster-huber-delta", type=float, default=0.1,
                   help="Huber delta for the within-cluster penalty (in "
                        "log10(Gyr) dex units). 0.1 dex ≈ 25%% age "
                        "uncertainty. Internally rescaled to the z-scored "
                        "prediction space.")
    p.add_argument("--cluster-pack-K", type=int, default=8,
                   help="Number of cluster packs reserved per batch (default "
                        "8 → 64 / 1024 cluster stars per batch when "
                        "--cluster-pack-k=8).")
    p.add_argument("--cluster-pack-k", type=int, default=8,
                   help="Number of members per cluster pack (default 8).")
    p.add_argument("--cluster-membership-path", default=None,
                   help="Override cluster_membership.parquet path; defaults "
                        "to labeled_datasets/cluster_membership.parquet.")
    p.add_argument("--ablate-modalities", default="",
                   help="Comma-separated modalities to DROP from the encoder "
                        "input at feature-extraction time (e.g. 'lamost'). The "
                        "probe must then recover the target from the remaining "
                        "modalities through the aligned representation. Use with "
                        "--output-tag to keep the ablated run from clobbering the "
                        "all-modalities baseline. Primary use: test whether a "
                        "natively single-modality target (logR'HK from LAMOST "
                        "Ca II H&K) is genuinely multimodal — recoverable from "
                        "photometric variability / other spectra when its source "
                        "modality is absent.")
    p.add_argument("--only-labels", default="",
                   help="Comma-separated label names to run (e.g. 'activity'). "
                        "Restricts BOTH the token extraction (only stars with "
                        "these labels) and the probe matrix to these labels. "
                        "Empty (default) runs the full selected matrix.")
    p.add_argument("--finetune-modality-dropout", type=float, default=0.0,
                   help="Per-sample probability of dropping a modality during "
                        "PROBE TRAINING (MLP regression probes only). A dropped "
                        "modality's per-modality block is overwritten with the "
                        "absent-modality constant (= -mean/std), bit-identical "
                        "to a naturally-missing modality. Forces the probe to "
                        "recover the target from the remaining modalities. Each "
                        "row also gets *_drop metrics: the same probe evaluated "
                        "with the dropout modalities zeroed (the without-them "
                        "recovery number). For activity, pair with "
                        "--dropout-modalities lamost.")
    p.add_argument("--dropout-modalities", default="",
                   help="Comma-separated modalities eligible for "
                        "--finetune-modality-dropout (e.g. 'lamost'). "
                        "'random'/'all' (or empty) makes every modality "
                        "eligible (general augmentation). On mean_full only the "
                        "modality's residual block is dropped (the shared mean "
                        "is not per-modality attributable) — which is where "
                        "modality-specific signal lives.")
    p.add_argument("--dropout-joint", action="store_true",
                   help="Merge the named --dropout-modalities into a SINGLE "
                        "droppable unit: a dropped training sample loses ALL "
                        "of them at once, matching the *_drop eval condition "
                        "(which zeroes all named modalities together). Use "
                        "when naming 2+ modalities (e.g. vsini with "
                        "apogee,galah); no-op for a single modality.")
    p.add_argument("--drop-eval-ablate", action="store_true",
                   help="Compute the *_drop metrics FAITHFULLY: run a second "
                        "encoder forward with --dropout-modalities ablated from "
                        "the input and re-score the trained probe on it. "
                        "Without this the drop only zeroes the modality's "
                        "RESIDUAL columns, leaving it inside the mean_full "
                        "shared_mean (a masked mean over all modalities), so "
                        "R2_drop over-states cross-modal recovery and is NOT "
                        "comparable to the transformer arms in activity_xgb.py "
                        "/ vsini_xgb.py, which mask the modality before the "
                        "backbone. Costs one extra extraction pass. Recorded as "
                        "drop_eval_mode='ablate' in the summary and rows.")
    p.add_argument("--dump-predictions", action="store_true",
                   help="Write a per-star TEST-set CSV per regression label "
                        "(fine_tune_predictions_<tag>/<label>__<mode>.csv): "
                        "gaia_source_id + target + point prediction + residual + "
                        "CQR-calibrated quantile bands + categorical meta + "
                        "physical params (Teff/logg/[Fe/H]/RUWE/mags/parallax) "
                        "joined from the master table. Dashboard-ready, matching "
                        "the age_regime_split per-star CSVs.")
    p.add_argument("--fallback-root", default=None,
                   help="Optional supplementary cache directory produced by "
                        "scripts/build_inclination_features.py. For each "
                        "modality m, MultimodalRecordDataset will overlay "
                        "{fallback_root}/{m}/features.npy + ids.parquet on "
                        "top of the canonical cache, recovering features "
                        "for stars excluded by the master `_min2` cut "
                        "(GALAH-only, APOGEE-only, etc.). Canonical "
                        "features take precedence on overlap.")
    args = p.parse_args()
    run_fine_tune(args.run_dir, args.checkpoint, args.batch_size, args.num_workers,
                  selected_only=args.selected_only,
                  cal_fraction=args.cal_fraction,
                  quantiles=tuple(args.quantiles),
                  conformal_alphas=tuple(args.conformal_alphas),
                  gaia_aux=args.gaia_aux,
                  kinematics_aux=args.kinematics_aux,
                  output_tag=args.output_tag,
                  density_alpha=args.density_alpha,
                  error_weight=args.error_weight,
                  error_weight_floor=args.error_weight_floor,
                  error_weight_power=args.error_weight_power,
                  cluster_constraint=args.cluster_constraint,
                  cluster_lambda=args.cluster_lambda,
                  cluster_huber_delta=args.cluster_huber_delta,
                  cluster_pack_K=args.cluster_pack_K,
                  cluster_pack_k=args.cluster_pack_k,
                  cluster_membership_path=args.cluster_membership_path,
                  fallback_root=args.fallback_root,
                  ablate_modalities={m.strip() for m in args.ablate_modalities.split(",")
                                     if m.strip()},
                  modality_dropout_p=args.finetune_modality_dropout,
                  dropout_modalities={m.strip() for m in args.dropout_modalities.split(",")
                                      if m.strip()},
                  dropout_joint=args.dropout_joint,
                  drop_eval_ablate=args.drop_eval_ablate,
                  only_labels={m.strip() for m in args.only_labels.split(",")
                               if m.strip()},
                  dump_predictions=args.dump_predictions)


if __name__ == "__main__":
    main()
