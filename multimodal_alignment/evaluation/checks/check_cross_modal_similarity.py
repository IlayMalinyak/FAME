"""Stage 2 — Check 2: cross-modal token similarity.

For each pair of modalities (i, j) and each star with both modalities present,
compute ``cos(s_i, s_j)`` (within-star similarity). Compare to a between-star
distribution where ``s_j`` is shuffled across stars. The check passes iff:

    mean(within) ≥ mean_threshold       AND
    var(within)  ≤ var(between) / variance_ratio

across **all** pairs that have at least ``min_pairs_per_pair`` stars with both
modalities present.

Spec: ``specs/prompts/03_alignment_training.md`` §"Check 2".
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult


def _normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def _pair_similarities(
    s_i: np.ndarray, s_j: np.ndarray, rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (within_star_cos, between_star_cos) for an aligned pair."""
    s_i_n = _normalize(s_i)
    s_j_n = _normalize(s_j)
    within = (s_i_n * s_j_n).sum(axis=1)

    # Between-star: shuffle s_j; reject the identity permutation if it occurs.
    n = s_j_n.shape[0]
    perm = rng.permutation(n)
    if n > 1 and np.array_equal(perm, np.arange(n)):
        # Rotate by 1 so we never align star k with itself.
        perm = np.roll(perm, 1)
    between = (s_i_n * s_j_n[perm]).sum(axis=1)
    return within, between


def check_cross_modal_similarity(
    shared_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    *,
    mean_threshold: float = 0.7,
    variance_ratio: float = 4.0,
    min_pairs_per_pair: int = 100,
    seed: int = 42,
) -> CheckResult:
    """Run Check 2.

    Parameters
    ----------
    shared_tokens
        ``{modality_name: array(N, d_shared)}`` — same row order across modalities.
    modality_mask
        ``{modality_name: array(N) bool}``.
    mean_threshold
        Minimum acceptable mean within-star cosine similarity.
    variance_ratio
        Within-star variance must not exceed between-star variance / this ratio.
    min_pairs_per_pair
        Skip a pair with fewer than this many stars present in both modalities.
    seed
        Permutation seed for the between-star baseline.
    """
    rng = np.random.RandomState(seed)
    mod_names = sorted(shared_tokens.keys())

    per_pair: dict[str, dict] = {}
    pair_diags: dict[str, dict[str, np.ndarray]] = {}
    pair_means: list[float] = []
    pair_var_within: list[float] = []
    pair_var_between: list[float] = []

    for mod_a, mod_b in combinations(mod_names, 2):
        if mod_a not in modality_mask or mod_b not in modality_mask:
            continue
        both = modality_mask[mod_a].astype(bool) & modality_mask[mod_b].astype(bool)
        n = int(both.sum())
        pair_key = f"{mod_a}|{mod_b}"

        if n < min_pairs_per_pair:
            per_pair[pair_key] = {
                "n": n, "status": "SKIP",
                "reason": f"only {n} < {min_pairs_per_pair} co-present stars",
            }
            continue

        idx = np.flatnonzero(both)
        s_a = shared_tokens[mod_a][idx]
        s_b = shared_tokens[mod_b][idx]

        within, between = _pair_similarities(s_a, s_b, rng)
        mean_w = float(within.mean())
        var_w = float(within.var())
        var_b = float(between.var())

        passed_mean = mean_w >= mean_threshold
        # Avoid dividing by ~0 when between-star variance is degenerate.
        passed_var = var_w * variance_ratio <= var_b if var_b > 0 else False

        per_pair[pair_key] = {
            "n": n,
            "mean_within": mean_w,
            "var_within": var_w,
            "var_between": var_b,
            "mean_between": float(between.mean()),
            "passed_mean": bool(passed_mean),
            "passed_var": bool(passed_var),
            "status": "PASS" if (passed_mean and passed_var) else "FAIL",
        }
        pair_diags[pair_key] = {
            "within": within.astype(np.float32),
            "between": between.astype(np.float32),
        }
        pair_means.append(mean_w)
        pair_var_within.append(var_w)
        pair_var_between.append(var_b)

    if not pair_means:
        status = "SKIP"
    elif all(per_pair[p]["status"] in ("PASS", "SKIP") for p in per_pair) and any(
        per_pair[p]["status"] == "PASS" for p in per_pair
    ):
        status = "PASS"
    else:
        status = "FAIL"

    metric = {
        "min_mean_within": float(min(pair_means)) if pair_means else float("nan"),
        "mean_mean_within": float(np.mean(pair_means)) if pair_means else float("nan"),
        "max_var_within": float(max(pair_var_within)) if pair_var_within else float("nan"),
    }
    return CheckResult(
        name="Check 2: cross-modal token similarity",
        status=status,
        metric=metric,
        threshold={
            "mean_within": mean_threshold,
            "variance_ratio": variance_ratio,
            "min_pairs_per_pair": min_pairs_per_pair,
        },
        per_modality=per_pair,
        diagnostics={"pair_similarities": pair_diags},
    )
