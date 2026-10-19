"""Stage 2 — Cross-modal retrieval (recall@k).

The practical "are the shared tokens actually aligned?" test, complementary
to Check 2's within-/between-star cosine histograms: for each modality pair
``(a, b)``, take the stars present in BOTH, use star ``i``'s shared token
from modality ``a`` as a query and rank every star's shared token from
modality ``b`` by cosine similarity. A well-aligned space puts star ``i``'s
own ``b`` token at (or near) rank 0.

Reported per pair and averaged: recall@1 / @5 / @10 and the median rank of
the true match. DIAGNOSTIC ONLY — does not gate progression.

Spec: user-driven amendment, 2026-05-14.
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, 1e-8, None)


def check_cross_modal_retrieval(
    shared_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    min_pair_stars: int = 200,
    max_gallery: int = 20_000,
    seed: int = 42,
) -> CheckResult:
    """Run cross-modal retrieval.

    Parameters
    ----------
    shared_tokens
        ``{modality_name: array(N, d_shared)}``.
    modality_mask
        ``{modality_name: array(N) bool}``.
    ks
        Recall cutoffs to report.
    min_pair_stars
        Skip a modality pair with fewer than this many co-present stars.
    max_gallery
        Cap the gallery (and query) set per pair — the similarity matrix is
        ``n × n``; subsample deterministically above this to bound memory.
    seed
        RNG seed for the subsample.
    """
    rng = np.random.RandomState(seed)
    mods = sorted(shared_tokens.keys())
    per_pair: dict[str, dict] = {}
    agg: dict[str, list[float]] = {f"recall@{k}": [] for k in ks}
    agg["median_rank"] = []

    for i in range(len(mods)):
        for j in range(i + 1, len(mods)):
            a, b = mods[i], mods[j]
            valid = modality_mask[a].astype(bool) & modality_mask[b].astype(bool)
            n = int(valid.sum())
            pair_key = f"{a}__{b}"
            if n < min_pair_stars:
                per_pair[pair_key] = {
                    "n": n, "status": "SKIP",
                    "reason": f"only {n} < {min_pair_stars} co-present stars",
                }
                continue

            idx = np.flatnonzero(valid)
            if n > max_gallery:
                idx = idx[rng.permutation(n)[:max_gallery]]
                n = max_gallery
            ta = _l2_normalize(shared_tokens[a][idx].astype(np.float64))
            tb = _l2_normalize(shared_tokens[b][idx].astype(np.float64))

            # sim[q, g] = cosine(query_a_q, gallery_b_g). Rank of the true
            # match = #gallery tokens strictly more similar than the diagonal.
            sim = ta @ tb.T                                  # (n, n)
            true_sim = np.diag(sim)[:, None]                 # (n, 1)
            ranks = (sim > true_sim).sum(axis=1)             # (n,) rank, 0 = best

            row: dict[str, float | int | str] = {"n": n, "status": "DIAGNOSTIC"}
            for k in ks:
                rec = float((ranks < k).mean())
                row[f"recall@{k}"] = rec
                agg[f"recall@{k}"].append(rec)
            med = float(np.median(ranks))
            row["median_rank"] = med
            agg["median_rank"].append(med)
            per_pair[pair_key] = row

    metric: dict[str, float] = {}
    for k in ks:
        vals = agg[f"recall@{k}"]
        metric[f"mean_recall@{k}"] = float(np.mean(vals)) if vals else float("nan")
    metric["mean_median_rank"] = (
        float(np.mean(agg["median_rank"])) if agg["median_rank"] else float("nan")
    )

    status = "DIAGNOSTIC" if any(
        v.get("status") == "DIAGNOSTIC" for v in per_pair.values()
    ) else "SKIP"
    return CheckResult(
        name="Cross-modal retrieval",
        status=status,
        metric=metric,
        threshold={},
        per_modality=per_pair,
        diagnostics={"ks": list(ks)},
    )
