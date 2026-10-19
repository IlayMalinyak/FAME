"""Stage 2 — Check 6: residual token vs. raw-encoder-feature ceiling.

The frozen unimodal encoders were already trained to predict their
modality-specific labels, so a flat residual MSE during alignment training
is not by itself evidence of a problem — the residual may simply be at the
information ceiling the encoder features support.

For each ``(modality, target)`` this fits the *same* linear probe (identical
80/20 val split, same closed-form OLS as Checks 1 & 3) on two inputs:

  - **z_i** — the raw frozen encoder feature (the unimodal ceiling).
  - **r_i** — the alignment module's residual token.

``gap = R²(z_i) − R²(r_i)`` is how much modality-specific information the
alignment *lost* into the shared stream / discarded. gap ≈ 0 ⇒ the residual
is already at the ceiling and is NOT the thing to improve; a large gap ⇒ the
residual stream is genuinely leaking modality-specific signal.

DIAGNOSTIC ONLY — does not gate progression (Checks 1–3 do). Reuses the
probe + split machinery from ``check_residual_preservation``.

Spec: user-driven amendment, 2026-05-14.
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.checks.check_logg_recovery import _fit_linear_probe, _r2_score
from multimodal_alignment.evaluation.types import CheckResult


def check_residual_vs_features(
    raw_features: dict[str, np.ndarray],
    residual_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    catalog: np.ndarray,
    catalog_labels: list[str],
    modality_targets: dict[str, list[str]],
    *,
    modality_cache_targets: dict[str, dict[str, np.ndarray]] | None = None,
    min_target_stars: int = 2_000,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> CheckResult:
    """Run Check 6.

    Parameters
    ----------
    raw_features
        ``{modality_name: array(N, d_encoder_i)}`` — the frozen encoder output
        ``z_i`` (the alignment module's input).
    residual_tokens
        ``{modality_name: array(N, d_res)}`` — the module's residual token.
    modality_mask
        ``{modality_name: array(N) bool}``.
    catalog
        ``array(N, n_labels)`` of label values (NaN for missing), same row
        order as the token arrays.
    catalog_labels
        Length-``n_labels`` list naming each catalog column.
    modality_targets
        ``{modality_name: [target_label, ...]}`` — which catalog columns each
        modality's residual is supervised on.
    min_target_stars
        Skip a ``(modality, target)`` with fewer eligible rows.
    test_fraction, seed
        Held-out fraction + RNG seed for the deterministic 80/20 split. The
        SAME split is used for the z_i and r_i probes of a given target, so
        the only thing that varies is the probe input.
    """
    rng = np.random.RandomState(seed)
    label_idx = {name: i for i, name in enumerate(catalog_labels)}
    cache_targets = modality_cache_targets or {}

    per_mod: dict[str, dict] = {}
    bars: list[dict] = []          # flat list for plotting
    all_gaps: list[float] = []

    for mod_name, targets in modality_targets.items():
        if (not targets or mod_name not in residual_tokens
                or mod_name not in raw_features or mod_name not in modality_mask):
            continue
        # No residual stream (d_res=0, the naive single-latent baselines) ⇒ the
        # residual-vs-feature gap is undefined rather than zero. Skip loudly.
        if residual_tokens[mod_name].shape[1] == 0:
            per_mod[mod_name] = {
                "status": "SKIP", "reason": "no residual stream (d_res=0)",
            }
            continue
        present = modality_mask[mod_name].astype(bool)
        z = raw_features[mod_name]
        r = residual_tokens[mod_name]
        mod_cache_targets = cache_targets.get(mod_name, {})

        target_results: dict[str, dict] = {}
        for tgt in targets:
            # Same target-source resolution as Check 3 — cache_target wins
            # over catalog so the gap reflects encoder-vs-residual on the
            # labels the encoder was actually trained against.
            source = None
            if tgt in mod_cache_targets:
                y = np.asarray(mod_cache_targets[tgt], dtype=float)
                source = "cache_target"
            elif tgt in label_idx:
                y = catalog[:, label_idx[tgt]].astype(float)
                source = "catalog"
            else:
                target_results[tgt] = {
                    "n": 0, "status": "SKIP",
                    "reason": f"label {tgt} not in catalog or cache targets",
                }
                continue
            eligible = present & np.isfinite(y)
            n = int(eligible.sum())
            if n < min_target_stars:
                target_results[tgt] = {
                    "n": n, "status": "SKIP",
                    "reason": f"only {n} < {min_target_stars} eligible stars",
                }
                continue

            idx = np.flatnonzero(eligible)
            perm = rng.permutation(len(idx))
            n_test = max(1, int(round(len(idx) * test_fraction)))
            test_idx = idx[perm[:n_test]]
            train_idx = idx[perm[n_test:]]

            r2_feat = _r2_score(
                y[test_idx],
                _fit_linear_probe(z[train_idx], y[train_idx], z[test_idx]),
            )
            r2_res = _r2_score(
                y[test_idx],
                _fit_linear_probe(r[train_idx], y[train_idx], r[test_idx]),
            )
            gap = r2_feat - r2_res
            all_gaps.append(gap)
            target_results[tgt] = {
                "n": n,
                "R2_feature": float(r2_feat),
                "R2_residual": float(r2_res),
                "gap": float(gap),
                "status": "DIAGNOSTIC",
                "source": source,
            }
            bars.append({
                "key": f"{mod_name}/{tgt}",
                "R2_feature": float(r2_feat),
                "R2_residual": float(r2_res),
                "gap": float(gap),
            })

        evaluated = [t for t in target_results.values() if "gap" in t]
        if evaluated:
            mod_mean_gap = float(np.mean([t["gap"] for t in evaluated]))
        else:
            mod_mean_gap = None
        per_mod[mod_name] = {
            "n_targets_evaluated": len(evaluated),
            "mean_gap": mod_mean_gap,
            "status": "DIAGNOSTIC" if evaluated else "SKIP",
            "targets": target_results,
        }

    metric = {
        "mean_gap": float(np.mean(all_gaps)) if all_gaps else float("nan"),
        "max_gap": float(np.max(all_gaps)) if all_gaps else float("nan"),
    }
    return CheckResult(
        name="Check 6: residual vs feature ceiling",
        status="DIAGNOSTIC",
        metric=metric,
        threshold={},
        per_modality=per_mod,
        diagnostics={"bars": bars},
    )
