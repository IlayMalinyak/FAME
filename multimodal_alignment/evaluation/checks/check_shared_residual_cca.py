"""Stage 2 diagnostic — shared/residual redundancy via CCA and CKA.

For each modality, measure how much information the shared token ``s_i``
and the residual token ``r_i`` share, on rows where the modality is present.
Two complementary scores are reported:

* **CCA** — the canonical correlations. The top one is the maximum linear
  correlation between any linear combination of ``s_i`` and any linear
  combination of ``r_i``; if the two were linearly independent, every
  canonical correlation would be 0.
* **CKA** — linear Centered Kernel Alignment, a scale-free redundancy
  score in ``[0, 1]`` (the normalized Hilbert-Schmidt Independence
  Criterion). It is 0 iff the two streams are linearly uncorrelated and
  1 iff one is a linear image of the other. CKA is exactly the quantity
  the training-time cross-stream penalty minimizes, so it is the
  loss-aligned companion to the basis-invariant CCA spectrum.

Sample-size caveat: with ``d_s + d_r`` total dimensions and ``N`` samples,
finite-sample noise produces non-zero scores even for genuinely independent
inputs (the spurious top CC scales roughly with ``sqrt((d_s + d_r) / N)``).
We therefore compute a **permutation baseline** by row-shuffling the
residual within each modality and reporting the same CCA/CKA — the gaps
``ρ̄_top_k − ρ̄_top_k^{shuf}`` and ``cka − cka^{shuf}`` are the signal
above noise.

DIAGNOSTIC ONLY — does not gate progression.

Spec: 2026-05-19 user request (post-hoc independence audit of stellar
``align_v3_full_vicreg_covHi_long``); CKA added 2026-05-20 alongside the
CKA cross-stream training penalty.
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult


def _canonical_correlations(Xs: np.ndarray, Xr: np.ndarray) -> np.ndarray:
    """Return canonical correlations between two column-aligned arrays.

    Numerically stable QR-based CCA: thin-QR each side, then SVD the
    cross-product of the orthonormal bases — singular values are the
    canonical correlations. Zero-variance columns are dropped before QR.
    """
    Xs = Xs - Xs.mean(axis=0, keepdims=True)
    Xr = Xr - Xr.mean(axis=0, keepdims=True)
    Xs = Xs[:, Xs.std(axis=0) > 0]
    Xr = Xr[:, Xr.std(axis=0) > 0]
    if Xs.shape[1] == 0 or Xr.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)

    Qs, _ = np.linalg.qr(Xs, mode="reduced")
    Qr, _ = np.linalg.qr(Xr, mode="reduced")
    sv = np.linalg.svd(Qs.T @ Qr, compute_uv=False)
    return np.clip(sv, 0.0, 1.0)


def _linear_cka(Xs: np.ndarray, Xr: np.ndarray) -> float:
    """Linear Centered Kernel Alignment between two column-aligned arrays.

    Scale-free redundancy score in ``[0, 1]``: ``HSIC(s, r) / sqrt(HSIC(s, s)
    · HSIC(r, r))`` with the linear kernel. 0 iff the two are linearly
    uncorrelated, 1 iff one is a linear image of the other. This is exactly
    the training-time cross-stream penalty (``OptionCLoss._cka_loss``).
    """
    Xs = Xs - Xs.mean(axis=0, keepdims=True)
    Xr = Xr - Xr.mean(axis=0, keepdims=True)
    hsic = float(((Xs.T @ Xr) ** 2).sum())
    norm = float(np.linalg.norm(Xs.T @ Xs) * np.linalg.norm(Xr.T @ Xr))
    return hsic / norm if norm > 0.0 else 0.0


def check_shared_residual_cca(
    shared_tokens: dict[str, np.ndarray],
    residual_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    *,
    min_stars: int = 500,
    top_k: int = 8,
    n_permutations: int = 1,
    seed: int = 42,
) -> CheckResult:
    """Run the shared/residual CCA diagnostic.

    Parameters
    ----------
    shared_tokens, residual_tokens
        ``{modality_name: array(N, d_*)}`` with the same row order.
    modality_mask
        ``{modality_name: array(N) bool}``.
    min_stars
        Skip a modality with fewer present stars (CCA on tiny N is
        dominated by sampling noise).
    top_k
        Number of leading canonical correlations to summarize. Capped to
        ``min(d_shared, d_res)`` per modality.
    n_permutations
        Number of row-shuffles of residual to estimate the noise floor.
        ``1`` is typically enough for a stable mean; bump for smoother
        diagnostics on small N.
    seed
        Permutation RNG seed.
    """
    rng = np.random.RandomState(seed)
    per_mod: dict[str, dict] = {}
    diag_curves: dict[str, dict[str, np.ndarray]] = {}
    gap_top_k: list[float] = []
    rho_top_k: list[float] = []
    cka_vals: list[float] = []
    cka_gaps: list[float] = []

    for mod_name in sorted(shared_tokens.keys()):
        if mod_name not in residual_tokens or mod_name not in modality_mask:
            continue
        present = modality_mask[mod_name].astype(bool)
        n = int(present.sum())
        s = shared_tokens[mod_name][present].astype(np.float64)
        r = residual_tokens[mod_name][present].astype(np.float64)
        d_s, d_r = s.shape[1], r.shape[1]
        k_eff = int(min(top_k, d_s, d_r))

        if n < min_stars or k_eff == 0:
            per_mod[mod_name] = {
                "n": n, "status": "SKIP",
                "reason": (
                    f"only {n} < {min_stars} present stars"
                    if n < min_stars else "no usable dimensions"
                ),
            }
            continue

        ccs = _canonical_correlations(s, r)
        cka = _linear_cka(s, r)
        # Noise floor: same CCA + CKA on row-shuffled residual.
        shuf_ccs_list: list[np.ndarray] = []
        shuf_cka_list: list[float] = []
        for _ in range(max(n_permutations, 1)):
            perm = rng.permutation(n)
            shuf_ccs_list.append(_canonical_correlations(s, r[perm]))
            shuf_cka_list.append(_linear_cka(s, r[perm]))
        shuf_ccs = np.mean(np.stack(shuf_ccs_list, axis=0), axis=0)
        cka_shuf = float(np.mean(shuf_cka_list))
        cka_gap = cka - cka_shuf
        cka_vals.append(cka)
        cka_gaps.append(cka_gap)

        top_obs = ccs[:k_eff]
        top_shuf = shuf_ccs[:k_eff]
        mean_top_k = float(top_obs.mean())
        mean_top_k_shuf = float(top_shuf.mean())
        gap = mean_top_k - mean_top_k_shuf
        gap_top_k.append(gap)
        rho_top_k.append(mean_top_k)

        per_mod[mod_name] = {
            "n": n,
            "d_shared": int(d_s),
            "d_res": int(d_r),
            "top_k": k_eff,
            "rho_top1": float(ccs[0]),
            "rho_top_k_mean": mean_top_k,
            "rho_top_k_mean_shuffled": mean_top_k_shuf,
            "rho_gap_top_k": gap,
            "rho_mean_all": float(ccs.mean()),
            "cka_linear": cka,
            "cka_linear_shuffled": cka_shuf,
            "cka_gap": cka_gap,
            "status": "DIAGNOSTIC",
        }
        diag_curves[mod_name] = {
            "rho": ccs.astype(np.float32),
            "rho_shuffled": shuf_ccs.astype(np.float32),
        }

    metric = {
        "max_gap_top_k": float(max(gap_top_k)) if gap_top_k else float("nan"),
        "mean_gap_top_k": float(np.mean(gap_top_k)) if gap_top_k else float("nan"),
        "max_rho_top_k": float(max(rho_top_k)) if rho_top_k else float("nan"),
        "max_cka": float(max(cka_vals)) if cka_vals else float("nan"),
        "mean_cka": float(np.mean(cka_vals)) if cka_vals else float("nan"),
        "max_cka_gap": float(max(cka_gaps)) if cka_gaps else float("nan"),
    }
    status = "DIAGNOSTIC" if gap_top_k else "SKIP"
    return CheckResult(
        name="Shared/residual CCA",
        status=status,
        metric=metric,
        threshold={"top_k": top_k, "min_stars": min_stars},
        per_modality=per_mod,
        diagnostics={"curves": diag_curves},
    )
