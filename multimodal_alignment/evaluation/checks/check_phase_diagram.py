"""Stage 2 — Check 4: phase-diagram regime per pair (post-alignment).

Runs the direct-spectral diagnostic from ``multimodal_alignment.alignment.diagnostics`` on the
**post-alignment** shared tokens of every modality pair with sufficient
co-presence and finite oracle labels (``logg`` by default). Reports Δ_CA, Δ_CP
(both directions), the inferred regime, and the selected source modality.

This check is **diagnostic only** — never gates Stage 2 progression. Compare
the post-alignment regime to the cached pre-alignment values from Stage 1.8 to
detect alignment-induced regime changes (e.g. a pair shifting from "CP only"
to "Both" after training).

Spec: ``specs/prompts/03_alignment_training.md`` §"Check 4".
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from multimodal_alignment.alignment.diagnostics import run_pair_diagnostic
from multimodal_alignment.evaluation.types import CheckResult


def check_phase_diagram(
    shared_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    oracle_labels: np.ndarray,
    *,
    oracle_name: str = "logg",
    min_pairs_per_pair: int = 100,
    n_components: int = 50,
    pca_prereduce: int | None = 100,
) -> CheckResult:
    """Run Check 4.

    Parameters
    ----------
    shared_tokens
        ``{modality_name: array(N, d_shared)}``.
    modality_mask
        ``{modality_name: array(N) bool}``.
    oracle_labels
        Length-N oracle label values (NaN for missing). Same row order as the
        token arrays.
    oracle_name
        Cosmetic — recorded in the diagnostics so reports know which oracle
        was used.
    min_pairs_per_pair
        Skip a pair with fewer than this many co-present, oracle-labeled stars.
    n_components, pca_prereduce
        Forwarded to :func:`run_pair_diagnostic`.
    """
    oracle = np.asarray(oracle_labels, dtype=float)
    mod_names = sorted(shared_tokens.keys())

    per_pair: dict[str, dict[str, Any]] = {}
    pair_diags: dict[str, dict[str, Any]] = {}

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

        idx = np.flatnonzero(eligible)
        z_a = shared_tokens[mod_a][idx]
        z_b = shared_tokens[mod_b][idx]
        y = oracle[idx]

        diag = run_pair_diagnostic(
            z_a, z_b, y, mod_a, mod_b,
            n_components=n_components, pca_prereduce=pca_prereduce,
        )

        per_pair[pair_key] = {
            "n": n,
            "delta_ca": float(diag.delta_ca),
            "delta_cp": float(diag.delta_cp),
            "delta_cp_a_to_b": float(diag.delta_cp_a_to_b),
            "delta_cp_b_to_a": float(diag.delta_cp_b_to_a),
            "regime": diag.regime,
            "selected_direction": diag.selected_direction,
            "n_signal_cca": int(diag.n_signal_cca),
            "status": "DIAGNOSTIC",
        }
        pair_diags[pair_key] = {
            "elbow_strength_cca": float(diag.elbow_strength_cca),
            "elbow_strength_cp_a_to_b": float(diag.elbow_strength_cp_a_to_b),
            "elbow_strength_cp_b_to_a": float(diag.elbow_strength_cp_b_to_a),
        }

    return CheckResult(
        name="Check 4: phase-diagram regime",
        status="DIAGNOSTIC",
        metric={"oracle": oracle_name, "n_pairs": len(per_pair)},
        threshold={"min_pairs_per_pair": min_pairs_per_pair},
        per_modality=per_pair,
        diagnostics={"oracle_name": oracle_name, "pair_internals": pair_diags},
    )
