"""Stage 2 — Check 1: logg recovery from each modality's shared token.

For each modality with ≥ ``min_stars`` validation samples that have a finite
``logg`` label, fit a linear regression ``s_i → logg`` on a deterministic 80/20
split *of the validation set* and report R² on the held-out 20%. The check
passes iff R² ≥ ``threshold`` for **every** evaluated modality.

Spec: ``specs/prompts/03_alignment_training.md`` §"Check 1".
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination, R² = 1 − SS_res / SS_tot."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 0.0:
        # Constant target — R² is ill-defined; treat as 0 to fail the check.
        return 0.0
    return 1.0 - ss_res / ss_tot


def _fit_linear_probe(
    x_train: np.ndarray, y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:
    """Closed-form OLS with bias column and a tiny ridge for stability."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)

    # Augment with bias.
    x_train_b = np.hstack([x_train, np.ones((x_train.shape[0], 1))])
    x_test_b = np.hstack([x_test, np.ones((x_test.shape[0], 1))])

    # Ridge term avoids singularity when d > n or near-degenerate features.
    d = x_train_b.shape[1]
    reg = 1e-6 * np.eye(d)
    reg[-1, -1] = 0.0  # don't regularize the bias
    xtx = x_train_b.T @ x_train_b + reg
    xty = x_train_b.T @ y_train
    w = np.linalg.solve(xtx, xty)
    return x_test_b @ w


def check_logg_recovery(
    shared_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    logg: np.ndarray,
    *,
    min_stars: int = 5_000,
    threshold: float = 0.85,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> CheckResult:
    """Run Check 1.

    Parameters
    ----------
    shared_tokens
        ``{modality_name: array(N, d_shared)}``. Rows where ``modality_mask`` is
        False are ignored.
    modality_mask
        ``{modality_name: array(N) bool}``.
    logg
        Length-N array of logg labels (NaN for missing). Same row order as the
        token arrays.
    min_stars
        Skip a modality if it has fewer than this many stars with both the
        modality present and finite logg.
    threshold
        R² threshold the held-out 20% must clear.
    test_fraction
        Fraction of evaluable stars used for the held-out probe test split.
    seed
        Determines the 80/20 split.
    """
    rng = np.random.RandomState(seed)
    logg = np.asarray(logg, dtype=float)

    per_mod: dict[str, dict] = {}
    diag_calibration: dict[str, dict[str, np.ndarray]] = {}
    evaluated_r2s: list[float] = []

    for mod_name, tokens in shared_tokens.items():
        if mod_name not in modality_mask:
            continue
        present = modality_mask[mod_name].astype(bool)
        finite = np.isfinite(logg)
        eligible = present & finite
        n = int(eligible.sum())

        if n < min_stars:
            per_mod[mod_name] = {
                "n": n, "R2": None, "status": "SKIP",
                "reason": f"only {n} < {min_stars} eligible stars",
            }
            continue

        idx = np.flatnonzero(eligible)
        # Deterministic 80/20 split within eligible rows.
        perm = rng.permutation(len(idx))
        n_test = max(1, int(round(len(idx) * test_fraction)))
        test_idx = idx[perm[:n_test]]
        train_idx = idx[perm[n_test:]]

        x_train = tokens[train_idx]
        x_test = tokens[test_idx]
        y_train = logg[train_idx]
        y_test = logg[test_idx]

        y_pred = _fit_linear_probe(x_train, y_train, x_test)
        r2 = _r2_score(y_test, y_pred)
        evaluated_r2s.append(r2)
        per_mod[mod_name] = {
            "n": n,
            "n_train": int(len(train_idx)),
            "n_test": int(n_test),
            "R2": float(r2),
            "status": "PASS" if r2 >= threshold else "FAIL",
        }
        diag_calibration[mod_name] = {
            "y_true": y_test.astype(np.float32),
            "y_pred": y_pred.astype(np.float32),
        }

    # Overall: PASS only if at least one modality was evaluated AND all evaluated
    # modalities pass. If everything skipped, status is SKIP.
    if not evaluated_r2s:
        status = "SKIP"
    elif all(per_mod[m]["status"] in ("PASS", "SKIP") for m in per_mod) and any(
        per_mod[m]["status"] == "PASS" for m in per_mod
    ):
        status = "PASS"
    else:
        status = "FAIL"

    metric = {
        "min_R2": float(min(evaluated_r2s)) if evaluated_r2s else float("nan"),
        "mean_R2": float(np.mean(evaluated_r2s)) if evaluated_r2s else float("nan"),
    }
    return CheckResult(
        name="Check 1: logg recovery",
        status=status,
        metric=metric,
        threshold={"R2": threshold, "min_stars": min_stars},
        per_modality=per_mod,
        diagnostics={"calibration": diag_calibration},
    )
