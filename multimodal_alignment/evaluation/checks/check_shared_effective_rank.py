"""Stage 2 — Shared-token effective rank.

The v3 cross-modal channel is deliberately capped at ``K × d_lat``; this
check measures how much of that capacity the trained shared tokens actually
*use*. For each modality it computes the **participation ratio** of the
shared-token covariance spectrum:

    eff_rank = (Σ λ_d)² / Σ (λ_d²)

(equal eigenvalues ⇒ eff_rank = d_shared; one dominant direction ⇒ → 1).
``ratio = eff_rank / d_shared`` near 0 means the shared token has collapsed
onto a low-dimensional subspace — a failure mode the duality + covariance
terms are supposed to prevent (and the covariance term collapsed to ~0.01 in
run 11744, so this is worth watching).

DIAGNOSTIC ONLY — does not gate progression.

Spec: user-driven amendment, 2026-05-14.
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult


def _participation_ratio(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (effective_rank, explained_variance_ratio) for rows of ``x``."""
    x = x - x.mean(axis=0, keepdims=True)
    # Covariance eigenvalues via SVD of the centred matrix (numerically safer
    # than forming x.T @ x for wide tokens).
    sv = np.linalg.svd(x, full_matrices=False, compute_uv=False)
    lam = (sv ** 2) / max(x.shape[0] - 1, 1)          # covariance eigenvalues
    total = float(lam.sum())
    if total <= 0.0:
        return 0.0, np.zeros_like(lam)
    eff_rank = float(total ** 2 / float((lam ** 2).sum()))
    return eff_rank, lam / total


def check_shared_effective_rank(
    shared_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    *,
    min_stars: int = 500,
) -> CheckResult:
    """Run the shared-token effective-rank check.

    Parameters
    ----------
    shared_tokens
        ``{modality_name: array(N, d_shared)}``.
    modality_mask
        ``{modality_name: array(N) bool}``.
    min_stars
        Skip a modality with fewer present stars.
    """
    per_mod: dict[str, dict] = {}
    ratios: list[float] = []

    for mod_name, tokens in sorted(shared_tokens.items()):
        if mod_name not in modality_mask:
            continue
        present = modality_mask[mod_name].astype(bool)
        n = int(present.sum())
        d_shared = tokens.shape[1]
        if n < min_stars:
            per_mod[mod_name] = {
                "n": n, "status": "SKIP",
                "reason": f"only {n} < {min_stars} present stars",
            }
            continue
        eff_rank, ev_ratio = _participation_ratio(
            tokens[present].astype(np.float64)
        )
        ratio = eff_rank / d_shared if d_shared else 0.0
        ratios.append(ratio)
        per_mod[mod_name] = {
            "n": n,
            "d_shared": int(d_shared),
            "effective_rank": float(eff_rank),
            "ratio": float(ratio),
            "status": "DIAGNOSTIC",
            "explained_variance_ratio": ev_ratio.astype(np.float32),
        }

    metric = {
        "mean_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        "min_ratio": float(np.min(ratios)) if ratios else float("nan"),
    }
    status = "DIAGNOSTIC" if ratios else "SKIP"
    return CheckResult(
        name="Shared-token effective rank",
        status=status,
        metric=metric,
        threshold={},
        per_modality=per_mod,
        diagnostics={},
    )
