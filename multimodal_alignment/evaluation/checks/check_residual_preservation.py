"""Stage 2 — Check 3: residual-token information preservation.

For each modality, fit a linear probe ``r_i → modality_specific_targets[i]`` on
80 % of validation rows where the modality is present and the target is finite,
and report R² on the remaining 20 %. The check passes per-modality iff the
**mean R² across that modality's targets** is ≥ ``threshold`` (skipping any
target with fewer than ``min_target_stars`` finite values). The overall check
passes iff every evaluable modality passes.

This guards against residual tokens collapsing to noise.

Spec: ``specs/prompts/03_alignment_training.md`` §"Check 3".
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult
from multimodal_alignment.evaluation.checks.check_logg_recovery import _fit_linear_probe, _r2_score


def check_residual_preservation(
    residual_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    catalog: np.ndarray,
    catalog_labels: list[str],
    modality_targets: dict[str, list[str]],
    *,
    modality_cache_targets: dict[str, dict[str, np.ndarray]] | None = None,
    threshold: float = 0.7,
    min_target_stars: int = 2_000,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> CheckResult:
    """Run Check 3.

    Parameters
    ----------
    residual_tokens
        ``{modality_name: array(N, d_res)}``.
    modality_mask
        ``{modality_name: array(N) bool}``.
    catalog
        ``array(N, n_labels)`` of label values (NaN for missing). Same row
        order as the residual tokens.
    catalog_labels
        Length-``n_labels`` list naming each catalog column.
    modality_targets
        ``{modality_name: [target_label, ...]}`` — which catalog columns each
        modality's residual is expected to predict.
    threshold
        R² threshold for the **per-modality mean** across that modality's
        targets.
    min_target_stars
        Skip an individual target if fewer than this many rows are eligible.
    test_fraction
        Held-out fraction within evaluable rows.
    seed
        Determines the per-(modality, target) split.
    """
    rng = np.random.RandomState(seed)
    label_idx = {name: i for i, name in enumerate(catalog_labels)}
    cache_targets = modality_cache_targets or {}

    per_mod: dict[str, dict] = {}
    diag_scatter: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    mod_mean_r2s: list[float] = []

    for mod_name, targets in modality_targets.items():
        if not targets or mod_name not in residual_tokens or mod_name not in modality_mask:
            continue
        # d_res=0 encoders (the naive single-latent VICReg/JEPA baselines) have
        # no residual stream at all — there is nothing to probe, and a 0-column
        # design matrix would silently degenerate to an intercept-only fit.
        if residual_tokens[mod_name].shape[1] == 0:
            per_mod[mod_name] = {
                "status": "SKIP", "reason": "no residual stream (d_res=0)",
            }
            continue
        present = modality_mask[mod_name].astype(bool)
        tokens = residual_tokens[mod_name]
        mod_cache_targets = cache_targets.get(mod_name, {})

        target_results: dict[str, dict] = {}
        evaluated_r2s: list[float] = []
        diag_scatter[mod_name] = {}

        for tgt in targets:
            # Prefer the encoder's own cached training label when present —
            # the master's repacked catalog column can be a different version
            # (different consistency filter, catalog priority, or unit) than
            # what the encoder learned, which artificially deflates R².
            source = None
            if tgt in mod_cache_targets:
                y = np.asarray(mod_cache_targets[tgt], dtype=float)
                source = "cache_target"
            elif tgt in label_idx:
                y = catalog[:, label_idx[tgt]].astype(float)
                source = "catalog"
            else:
                target_results[tgt] = {
                    "n": 0, "R2": None, "status": "SKIP",
                    "reason": f"label {tgt} not in catalog or cache targets",
                }
                continue
            eligible = present & np.isfinite(y)
            n = int(eligible.sum())
            if n < min_target_stars:
                target_results[tgt] = {
                    "n": n, "R2": None, "status": "SKIP",
                    "reason": f"only {n} < {min_target_stars} eligible stars",
                }
                continue

            idx = np.flatnonzero(eligible)
            perm = rng.permutation(len(idx))
            n_test = max(1, int(round(len(idx) * test_fraction)))
            test_idx = idx[perm[:n_test]]
            train_idx = idx[perm[n_test:]]

            y_pred = _fit_linear_probe(tokens[train_idx], y[train_idx], tokens[test_idx])
            r2 = _r2_score(y[test_idx], y_pred)
            evaluated_r2s.append(r2)
            target_results[tgt] = {
                "n": n, "R2": float(r2),
                "status": "PASS" if r2 >= threshold else "FAIL",
                "source": source,
            }
            diag_scatter[mod_name][tgt] = {
                "y_true": y[test_idx].astype(np.float32),
                "y_pred": y_pred.astype(np.float32),
            }

        if not evaluated_r2s:
            per_mod[mod_name] = {
                "n_targets_evaluated": 0,
                "mean_R2": None,
                "status": "SKIP",
                "targets": target_results,
                "reason": "no targets had ≥ min_target_stars eligible rows",
            }
            continue

        mean_r2 = float(np.mean(evaluated_r2s))
        mod_mean_r2s.append(mean_r2)
        per_mod[mod_name] = {
            "n_targets_evaluated": len(evaluated_r2s),
            "mean_R2": mean_r2,
            "status": "PASS" if mean_r2 >= threshold else "FAIL",
            "targets": target_results,
        }

    if not mod_mean_r2s:
        status = "SKIP"
    elif all(per_mod[m]["status"] in ("PASS", "SKIP") for m in per_mod) and any(
        per_mod[m]["status"] == "PASS" for m in per_mod
    ):
        status = "PASS"
    else:
        status = "FAIL"

    metric = {
        "min_mean_R2": float(min(mod_mean_r2s)) if mod_mean_r2s else float("nan"),
        "mean_mean_R2": float(np.mean(mod_mean_r2s)) if mod_mean_r2s else float("nan"),
    }
    return CheckResult(
        name="Check 3: residual preservation",
        status=status,
        metric=metric,
        threshold={"mean_R2": threshold, "min_target_stars": min_target_stars},
        per_modality=per_mod,
        diagnostics={"scatter": diag_scatter},
    )
