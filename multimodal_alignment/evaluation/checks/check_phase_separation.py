"""Stage 2 — Check 5: phase-diagram signal/noise separation (gating).

A good alignment should
    (a) push the cross-modally-correlated **signal** into the shared subspace
        — measured by the mean canonical correlation ρ̄_signal across the
        components that the elbow detector flags as signal-bearing on
        (s_a, s_b) under the oracle label;
    (b) push the modality-specific / nuisance content into the **residual**
        subspace — measured by the *reduction* of Δ_CA and Δ_CP on the
        residuals (r_a, r_b) relative to the raw encoder baseline cached by
        Stage 1.8.

Per-pair pass conditions (all must hold; pair status is FAIL otherwise):
    1. ρ̄_signal(s_a, s_b) ≥ rho_threshold               (default 0.7)
    2. Δ_CA(r_a, r_b)     ≤ alpha · Δ_CA_raw            (default α = 0.5)
    3. Δ_CP(r_a, r_b)     ≤ alpha · Δ_CP_raw

Overall PASS iff at least one pair was evaluated and every evaluated pair
passed (pairs missing a baseline or with too few co-present labeled stars
SKIP without failing the overall).

Spec:
    - User-driven amendment 2026-05-07 to Check 4 (which remains diagnostic).
    - ``specs/prompts/03_alignment_training.md`` §"Check 4" (phase-diagram
      framework these metrics build on).
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Optional

import numpy as np

from multimodal_alignment.alignment.phase_diagram import (
    _cca_direct, estimate_phase_direct, prereduce_and_center, _make_cv_folds,
)
from multimodal_alignment.evaluation.types import CheckResult


# ---------------------------------------------------------------------------
# Stage 1.8 raw baseline lookup
# ---------------------------------------------------------------------------

def load_phase_baseline(
    csv_path: str | Path = "reports/phase_diagram_results.csv",
    oracle: str = "logg",
) -> dict[frozenset[str], dict[str, float]]:
    """Load the cached Stage 1.8 raw-encoder phase-diagram values.

    Returns a dict keyed by ``frozenset({mod_a, mod_b})`` with the values
    needed by Check 5: ``{"delta_ca", "delta_cp", "rho_mean", "rho_max",
    "n_matched"}``. Pairs whose row was ``status != "ok"`` are skipped.
    """
    import csv as _csv

    path = Path(csv_path)
    if not path.exists():
        return {}

    def _maybe_float(v: str) -> float:
        try:
            return float(v) if v not in ("", None) else float("nan")
        except ValueError:
            return float("nan")

    out: dict[frozenset[str], dict[str, float]] = {}
    with open(path) as f:
        reader = _csv.DictReader(f)
        for row in reader:
            if row.get("oracle") != oracle:
                continue
            if row.get("status") != "ok":
                continue
            try:
                key = frozenset({row["mod_a"], row["mod_b"]})
                out[key] = {
                    "delta_ca": float(row["delta_ca"]),
                    "delta_cp": float(row["delta_cp"]),
                    "rho_min":  _maybe_float(row.get("rho_min", "")),
                    "rho_mean": _maybe_float(row.get("rho_mean", "")),
                    "rho_max":  _maybe_float(row.get("rho_max", "")),
                    "nu_min":   _maybe_float(row.get("nu_min", "")),
                    "nu_mean":  _maybe_float(row.get("nu_mean", "")),
                    "nu_max":   _maybe_float(row.get("nu_max", "")),
                    "n_matched": int(row["n_matched"]),
                }
            except (KeyError, ValueError):
                continue
    return out


# ---------------------------------------------------------------------------
# Pure-CCA top-k spectrum (no oracle)
# ---------------------------------------------------------------------------

def top_k_cca_correlations(
    Z1: np.ndarray, Z2: np.ndarray,
    k: int = 5,
    pca_prereduce: int | None = 100,
    reg: float = 1e-6,
    seed: int = 0,
) -> np.ndarray:
    """Top-k canonical correlations between Z1 and Z2 (no labels involved).

    Equivalent to the SVD of Σ_xx^{-1/2} Σ_xy Σ_yy^{-1/2}. Returns the largest
    ``k`` singular values, clipped to [0, 1].
    """
    Z1, Z2 = prereduce_and_center(Z1, Z2, pca_prereduce=pca_prereduce, seed=seed)
    n = Z1.shape[0]
    Sxx = Z1.T @ Z1 / n + reg * np.eye(Z1.shape[1])
    Syy = Z2.T @ Z2 / n + reg * np.eye(Z2.shape[1])
    Sxy = Z1.T @ Z2 / n
    from multimodal_alignment.alignment.phase_diagram import _eigh_inv_sqrt
    Sx_isqrt = _eigh_inv_sqrt(Sxx)
    Sy_isqrt = _eigh_inv_sqrt(Syy)
    M = Sx_isqrt @ Sxy @ Sy_isqrt
    phi = np.linalg.svd(M, compute_uv=False)
    nc = min(k, len(phi))
    return np.clip(phi[:nc], 0.0, 1.0)


# ---------------------------------------------------------------------------
# Check 5
# ---------------------------------------------------------------------------

def check_phase_separation(
    shared_tokens: dict[str, np.ndarray],
    residual_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    oracle_labels: np.ndarray,
    *,
    oracle_name: str = "logg",
    baseline: Optional[dict[frozenset[str], dict[str, float]]] = None,
    baseline_csv: str | Path = "reports/phase_diagram_results.csv",
    rho_threshold: float = 0.7,
    delta_reduction_factor: float = 0.5,
    min_pairs_per_pair: int = 100,
    n_components: int = 50,
    pca_prereduce: int | None = 100,
) -> CheckResult:
    """Run Check 5.

    Parameters
    ----------
    shared_tokens, residual_tokens
        Per-modality post-alignment tokens, ``{mod: array(N, d)}``. Same row
        order across both dicts and ``modality_mask``.
    modality_mask
        ``{mod: array(N) bool}``.
    oracle_labels
        Length-N oracle label values (NaN for missing).
    oracle_name
        Which oracle the baseline was cached against — used for the lookup.
    baseline
        Optional pre-loaded baseline. If ``None``, loaded from ``baseline_csv``.
    baseline_csv
        Path to the Stage 1.8 cached phase-diagram CSV. Pairs missing from this
        file SKIP without failing.
    rho_threshold
        Minimum acceptable mean canonical correlation across the components
        flagged as signal-bearing on (s_a, s_b) under the oracle.
    delta_reduction_factor
        α — residual Δ values must be ≤ α · raw_Δ to count as nuisance reduction.
    """
    if baseline is None:
        baseline = load_phase_baseline(baseline_csv, oracle=oracle_name)

    oracle = np.asarray(oracle_labels, dtype=float)
    mod_names = sorted(shared_tokens.keys())

    per_pair: dict[str, dict[str, Any]] = {}
    pair_diags: dict[str, dict[str, Any]] = {}
    rho_means: list[float] = []
    delta_ca_ratios: list[float] = []
    delta_cp_ratios: list[float] = []

    for mod_a, mod_b in combinations(mod_names, 2):
        if mod_a not in modality_mask or mod_b not in modality_mask:
            continue
        eligible = (
            modality_mask[mod_a].astype(bool)
            & modality_mask[mod_b].astype(bool)
            & np.isfinite(oracle)
        )
        n = int(eligible.sum())
        pair_key = f"{mod_a}|{mod_b}"

        if n < min_pairs_per_pair:
            per_pair[pair_key] = {
                "n": n, "status": "SKIP",
                "reason": f"only {n} < {min_pairs_per_pair} co-present labeled stars",
            }
            continue

        baseline_row = baseline.get(frozenset({mod_a, mod_b}))
        if baseline_row is None:
            per_pair[pair_key] = {
                "n": n, "status": "SKIP",
                "reason": (
                    f"no Stage-1.8 baseline for ({mod_a}, {mod_b}) at oracle="
                    f"{oracle_name}; expected in {baseline_csv}"
                ),
            }
            continue

        # d_res == 0 runs (the naive VICReg / JEPA baselines) have no residual
        # subspace at all, so conditions 2-3 — "did the nuisance move into the
        # residual?" — are not questions that can be asked. Skip rather than
        # feed a 0-column matrix to estimate_phase_direct, which dies with
        # IndexError in classify_signal_by_elbow on the empty R² spectrum.
        # Checks 3, 6 and 9 already skip on the same condition.
        d_res = min(residual_tokens[mod_a].shape[1], residual_tokens[mod_b].shape[1])
        if d_res == 0:
            per_pair[pair_key] = {
                "n": n, "status": "SKIP",
                "reason": "d_res == 0 — no residual subspace to separate into",
            }
            continue

        idx = np.flatnonzero(eligible)
        s_a = shared_tokens[mod_a][idx]
        s_b = shared_tokens[mod_b][idx]
        r_a = residual_tokens[mod_a][idx]
        r_b = residual_tokens[mod_b][idx]
        y = oracle[idx]

        # Shared signal: phase-diagram on (s_a, s_b) under the oracle gives us
        # both ρ̄ (signal CCs) and ν̄ (nuisance CCs).
        shared_est = estimate_phase_direct(
            s_a, s_b, y[:, None],
            name_a=mod_a, name_b=mod_b,
            n_components=n_components, pca_prereduce=pca_prereduce,
        )
        shared_summary = shared_est.to_summary()
        # Use 0.0 as a "no-signal" sentinel for the gate so a degenerate shared
        # subspace fails rather than NaN-propagates.
        rho_mean_signal_shared = (
            float(shared_summary["rho_mean"])
            if np.isfinite(shared_summary["rho_mean"]) else 0.0
        )

        # Residual: same machinery on (r_a, r_b).
        res_est = estimate_phase_direct(
            r_a, r_b, y[:, None],
            name_a=mod_a, name_b=mod_b,
            n_components=n_components, pca_prereduce=pca_prereduce,
        )
        res_summary = res_est.to_summary()
        delta_ca_res = float(res_est.delta_ca)
        delta_cp_res = float(max(res_est.delta_cp_x_to_y, res_est.delta_cp_y_to_x))

        delta_ca_raw = float(baseline_row["delta_ca"])
        delta_cp_raw = float(baseline_row["delta_cp"])
        ca_target = delta_reduction_factor * delta_ca_raw
        cp_target = delta_reduction_factor * delta_cp_raw

        passed_rho = rho_mean_signal_shared >= rho_threshold
        passed_ca = delta_ca_res <= ca_target
        passed_cp = delta_cp_res <= cp_target
        status = "PASS" if (passed_rho and passed_ca and passed_cp) else "FAIL"

        # Useful normalized "reduction ratios": 1 − res/raw. Higher = better.
        ca_reduction = 1.0 - (delta_ca_res / delta_ca_raw) if delta_ca_raw > 0 else float("nan")
        cp_reduction = 1.0 - (delta_cp_res / delta_cp_raw) if delta_cp_raw > 0 else float("nan")

        per_pair[pair_key] = {
            "n": n,
            # ρ̄ / ν̄ across raw / shared / residual (signal vs nuisance CCs).
            "rho_mean_raw":        float(baseline_row.get("rho_mean", float("nan"))),
            "rho_max_raw":         float(baseline_row.get("rho_max", float("nan"))),
            "nu_mean_raw":         float(baseline_row.get("nu_mean", float("nan"))),
            "nu_max_raw":          float(baseline_row.get("nu_max", float("nan"))),
            "rho_mean_shared":     float(shared_summary["rho_mean"]),
            "rho_max_shared":      float(shared_summary["rho_max"]),
            "nu_mean_shared":      float(shared_summary["nu_mean"]),
            "nu_max_shared":       float(shared_summary["nu_max"]),
            "rho_mean_residual":   float(res_summary["rho_mean"]),
            "rho_max_residual":    float(res_summary["rho_max"]),
            "nu_mean_residual":    float(res_summary["nu_mean"]),
            "nu_max_residual":     float(res_summary["nu_max"]),
            "n_signal_cca_shared":   int(shared_summary["n_signal_cca"]),
            "n_signal_cca_residual": int(res_summary["n_signal_cca"]),
            # Δ values + gate accounting.
            "delta_ca_residual": delta_ca_res,
            "delta_ca_raw":      delta_ca_raw,
            "delta_ca_target":   ca_target,
            "delta_ca_reduction": ca_reduction,
            "delta_cp_residual": delta_cp_res,
            "delta_cp_raw":      delta_cp_raw,
            "delta_cp_target":   cp_target,
            "delta_cp_reduction": cp_reduction,
            "passed_rho":      bool(passed_rho),
            "passed_delta_ca": bool(passed_ca),
            "passed_delta_cp": bool(passed_cp),
            "status": status,
        }
        pair_diags[pair_key] = {
            "shared_regime":   shared_est.regime,
            "residual_regime": res_est.regime,
        }
        rho_means.append(rho_mean_signal_shared)
        if delta_ca_raw > 0:
            delta_ca_ratios.append(delta_ca_res / delta_ca_raw)
        if delta_cp_raw > 0:
            delta_cp_ratios.append(delta_cp_res / delta_cp_raw)

    if not rho_means:
        status = "SKIP"
    elif all(per_pair[p]["status"] in ("PASS", "SKIP") for p in per_pair) and any(
        per_pair[p]["status"] == "PASS" for p in per_pair
    ):
        status = "PASS"
    else:
        status = "FAIL"

    metric = {
        "min_rho_signal":         float(min(rho_means)) if rho_means else float("nan"),
        "mean_rho_signal":        float(np.mean(rho_means)) if rho_means else float("nan"),
        "max_delta_ca_ratio":     float(max(delta_ca_ratios)) if delta_ca_ratios else float("nan"),
        "max_delta_cp_ratio":     float(max(delta_cp_ratios)) if delta_cp_ratios else float("nan"),
        "mean_delta_ca_reduction": (
            float(1 - np.mean(delta_ca_ratios)) if delta_ca_ratios else float("nan")
        ),
        "mean_delta_cp_reduction": (
            float(1 - np.mean(delta_cp_ratios)) if delta_cp_ratios else float("nan")
        ),
    }
    return CheckResult(
        name="Check 5: phase-diagram signal/noise separation",
        status=status,
        metric=metric,
        threshold={
            "rho_signal": rho_threshold,
            "delta_reduction_factor": delta_reduction_factor,
            "min_pairs_per_pair": min_pairs_per_pair,
            "oracle": oracle_name,
        },
        per_modality=per_pair,
        diagnostics={"oracle_name": oracle_name, "pair_internals": pair_diags},
    )
