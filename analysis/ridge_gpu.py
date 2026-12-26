"""GPU ridge with exact-LOO alpha selection — a drop-in for `ridge_loocv`.

WHY THIS EXISTS
---------------
The AION size sweep probes 5 views (768/1024/2048/256/1536-d) at n_train up to
20,000. On this node we are pinned to 8 logical CPUs (4 physical cores) of a
160-core box, where a single 4000x2048 float64 SVD measured 129 s — putting the
full sweep at ~28 h. The B200 sits idle the whole time and the work is nothing
but SVD, so it belongs there.

NUMERICALLY EQUIVALENT, NOT MERELY SIMILAR
------------------------------------------
Same algorithm as `probe_lsmooth_learning_curve.ridge_loocv`, same float64, same
effective-dof guard. Two details that would silently change results if missed:

  * `np.std` defaults to ddof=0 but `torch.std` defaults to ddof=1. We force
    `correction=0`. Getting this wrong rescales every column and shifts the
    selected alpha.
  * The alpha search is vectorised over all alphas at once instead of looped.
    That is an ordering change only; ties break toward the SMALLEST alpha in
    both versions (`np.argmin` and `torch.argmin` both return the first
    minimum, and the alpha grid is ascending in both).

`--verify` in the callers compares against the numpy path on real data.
"""
from __future__ import annotations

import numpy as np
import torch


def ridge_loocv_torch(Xtr, ytr, Xte, alphas, device="cuda", col_scale=None):
    """Ridge, alpha by exact LOO. Returns test predictions as a numpy array.

    Mirrors ridge_loocv(): standardise on the TRAIN moments, one SVD, closed-form
    LOO residual r_i/(1-h_ii), reject any alpha whose effective dof exceeds n/2.
    """
    dev = torch.device(device)
    Xtr = torch.as_tensor(np.ascontiguousarray(Xtr), dtype=torch.float64, device=dev)
    Xte = torch.as_tensor(np.ascontiguousarray(Xte), dtype=torch.float64, device=dev)
    ytr = torch.as_tensor(np.ascontiguousarray(ytr), dtype=torch.float64, device=dev)
    al = torch.as_tensor(np.asarray(alphas), dtype=torch.float64, device=dev)

    mu = Xtr.mean(0)
    sd = Xtr.std(0, correction=0)          # 🔑 ddof=0, to match np.std
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    Xs = (Xtr - mu) / sd
    Xt = (Xte - mu) / sd
    if col_scale is not None:              # per-column weight after standardising (block-scaled concatenation)
        c = torch.as_tensor(np.asarray(col_scale), dtype=torch.float64, device=dev)
        Xs, Xt = Xs * c, Xt * c
    ym = ytr.mean()
    yc = ytr - ym

    U, s, Vh = torch.linalg.svd(Xs, full_matrices=False)
    s2 = s ** 2
    Uty = U.T @ yc                                     # [k]
    U2 = U ** 2                                        # [n,k]

    # all alphas at once: f[a,k] = s2_k / (s2_k + alpha_a)
    f = s2[None, :] / (s2[None, :] + al[:, None])      # [A,k]
    yhat = (f * Uty[None, :]) @ U.T                    # [A,n]
    h = f @ U2.T                                       # [A,n]
    denom = 1.0 - h
    err = (((yc[None, :] - yhat) / denom) ** 2).mean(dim=1)   # [A]

    # effective-dof guard: reject alphas whose fit is not well-posed. Identical
    # to the `if f.sum() > 0.5 * len(yc): continue` branch in the numpy version.
    bad = f.sum(dim=1) > 0.5 * yc.numel()
    err = torch.where(bad | ~torch.isfinite(err),
                      torch.full_like(err, float("inf")), err)
    best_a = al[-1] if bool(torch.isinf(err).all()) else al[int(torch.argmin(err))]

    w = Vh.T @ ((s / (s2 + best_a)) * (U.T @ yc))
    return (Xt @ w + ym).cpu().numpy()


def ridge_cv_torch(Xtr, ytr, Xte, alphas, device="cuda"):
    """GPU port of the SIMPLER `ridge_cv` used by probe_aion_age_regime.py and
    probe_desa_vs_fame.py.

    🚩 NOT interchangeable with ridge_loocv_torch above. That one standardises
    with `sd[sd<1e-8]=1`, and rejects alphas whose effective dof exceeds n/2.
    This one uses `sd + 1e-8` and instead clips the LOO denominator at 1e-6 with
    no dof guard. Substituting one for the other silently changes the selected
    alpha, so each caller keeps its own.
    """
    dev = torch.device(device)
    Xtr = torch.as_tensor(np.ascontiguousarray(Xtr), dtype=torch.float64, device=dev)
    Xte = torch.as_tensor(np.ascontiguousarray(Xte), dtype=torch.float64, device=dev)
    ytr = torch.as_tensor(np.ascontiguousarray(ytr), dtype=torch.float64, device=dev)
    al = torch.as_tensor(np.asarray(alphas), dtype=torch.float64, device=dev)

    mu = Xtr.mean(0)
    sd = Xtr.std(0, correction=0) + 1e-8    # 🔑 ddof=0, and ADDITIVE eps
    Xs, Xt = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    yc = ytr - ym

    U, s, Vh = torch.linalg.svd(Xs, full_matrices=False)
    Uty = U.T @ yc
    d = s[None, :] / (s[None, :] ** 2 + al[:, None])        # [A,k]
    sd_ = s[None, :] * d                                     # [A,k]
    hat = (U[None, :, :] ** 2 * sd_[:, None, :]).sum(-1) \
        if U.shape[0] * al.numel() * s.numel() < 2e9 else None
    if hat is None:                                          # memory-safe path
        hat = torch.stack([(U ** 2 * sd_[i]).sum(1) for i in range(al.numel())])
    fit = sd_ * Uty[None, :] @ U.T                           # [A,n]
    resid = yc[None, :] - fit
    err = ((resid / torch.clamp(1.0 - hat, min=1e-6)) ** 2).mean(dim=1)
    err = torch.where(torch.isfinite(err), err, torch.full_like(err, float("inf")))
    i = int(torch.argmin(err))
    bp = Vh.T @ (d[i] * Uty)
    return (Xt @ bp + ym).cpu().numpy()


def make_ridge(device: str):
    """Return a ridge_loocv-compatible callable bound to `device`."""
    if device == "cpu":
        from probe_lsmooth_learning_curve import ridge_loocv
        return ridge_loocv
    return lambda Xtr, ytr, Xte, alphas: ridge_loocv_torch(
        Xtr, ytr, Xte, alphas, device)


def ridge_loocv_torch_eigh(Xtr, ytr, Xte, alphas, device="cuda", col_scale=None):
    """ridge_loocv_torch with the SVD replaced by eigh of the smaller Gram side (same U, s up to rounding).
    Exists because torch's GPU SVD of a 20,000 x 15,000 design takes minutes; eigh takes seconds."""
    dev = torch.device(device)
    Xtr = torch.as_tensor(np.ascontiguousarray(Xtr), dtype=torch.float64, device=dev)
    Xte = torch.as_tensor(np.ascontiguousarray(Xte), dtype=torch.float64, device=dev)
    ytr = torch.as_tensor(np.ascontiguousarray(ytr), dtype=torch.float64, device=dev)
    al = torch.as_tensor(np.asarray(alphas), dtype=torch.float64, device=dev)
    mu = Xtr.mean(0)
    sd = Xtr.std(0, correction=0)
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    Xs = (Xtr - mu) / sd
    Xt = (Xte - mu) / sd
    if col_scale is not None:
        c = torch.as_tensor(np.asarray(col_scale), dtype=torch.float64, device=dev)
        Xs, Xt = Xs * c, Xt * c
    ym = ytr.mean()
    yc = ytr - ym
    n, p = Xs.shape
    if n <= p:
        s2, U = torch.linalg.eigh(Xs @ Xs.T)
        keep = s2 > s2.max() * 1e-12
        s2, U = s2[keep], U[:, keep]
        G = Xt @ Xs.T                                      # test predictions via the dual: Xt Xs^T U diag(1/(s2+a)) U^T y
    else:
        s2, V = torch.linalg.eigh(Xs.T @ Xs)
        keep = s2 > s2.max() * 1e-12
        s2, V = s2[keep], V[:, keep]
        U = (Xs @ V) / torch.sqrt(s2)
        G = None
    Uty = U.T @ yc
    U2 = U ** 2
    f = s2[None, :] / (s2[None, :] + al[:, None])
    yhat = (f * Uty[None, :]) @ U.T
    h = f @ U2.T
    err = (((yc[None, :] - yhat) / (1.0 - h)) ** 2).mean(dim=1)
    bad = f.sum(dim=1) > 0.5 * yc.numel()
    err = torch.where(bad | ~torch.isfinite(err), torch.full_like(err, float("inf")), err)
    best_a = al[-1] if bool(torch.isinf(err).all()) else al[int(torch.argmin(err))]
    coef = U @ (Uty / (s2 + best_a))
    pred = G @ coef if G is not None else Xt @ (V @ (torch.sqrt(s2) / (s2 + best_a) * Uty))
    return (pred + ym).cpu().numpy()
