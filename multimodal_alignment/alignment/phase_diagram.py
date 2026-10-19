"""Direct-spectral phase-diagram estimator.

Mirrors the direct-spectral path of MultiDESA's
``analysis/analyze_phase_diagram.py``: estimate Δ_CA from the CCA spectrum and
Δ_CP from the SVD of the regression matrix A = Σ_yx · Σ_xx^{-1/2}, classifying
signal/nuisance components via piecewise-linear elbow detection on a
cross-validated R² oracle.

Spec reference: ``/home/ilay.kamai/work/multimodal-ML/src/logs/PARAMETER_ESTIMATION.md``
sections 1.4 (direct-spectral), 3.4 (CCA), 3.5 (elbow), 3.7 (CP-direct).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------------
# CV folds + Ridge R²
# ---------------------------------------------------------------------------

def _make_cv_folds(n: int, cv: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    sizes = np.full(cv, n // cv)
    sizes[: n % cv] += 1
    folds = []
    s = 0
    for fs in sizes:
        folds.append(idx[s : s + fs])
        s += fs
    return folds


def _r2_ridge_1d(score: np.ndarray, labels: np.ndarray,
                 folds: list[np.ndarray], alpha: float = 1.0) -> np.ndarray:
    """Cross-validated R² of a 1-D score against each label column."""
    n = len(score)
    L = labels.shape[1]
    ss_res = np.zeros(L)
    ss_tot = np.zeros(L)
    train_mask = np.ones(n, dtype=bool)
    for test_idx in folds:
        train_mask[:] = True
        train_mask[test_idx] = False
        x_tr, x_te = score[train_mask], score[test_idx]
        y_tr, y_te = labels[train_mask], labels[test_idx]
        x_m = x_tr.mean()
        y_m = y_tr.mean(axis=0)
        x_c = x_tr - x_m
        denom = np.dot(x_c, x_c) + alpha
        W = x_c @ (y_tr - y_m) / denom
        y_pred = np.outer(x_te - x_m, W) + y_m
        ss_res += np.sum((y_te - y_pred) ** 2, axis=0)
        ss_tot += np.sum((y_te - y_te.mean(axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / ss_tot, 0.0)
    return np.nan_to_num(r2, nan=0.0)


def _r2_ridge_2d(X_score: np.ndarray, labels: np.ndarray,
                 folds: list[np.ndarray], alpha: float = 1.0) -> np.ndarray:
    """Cross-validated R² of a 2-D joint score (n×p) against each label column."""
    n, p = X_score.shape
    L = labels.shape[1]
    ss_res = np.zeros(L)
    ss_tot = np.zeros(L)
    train_mask = np.ones(n, dtype=bool)
    for test_idx in folds:
        train_mask[:] = True
        train_mask[test_idx] = False
        X_tr, X_te = X_score[train_mask], X_score[test_idx]
        y_tr, y_te = labels[train_mask], labels[test_idx]
        X_m = X_tr.mean(axis=0)
        y_m = y_tr.mean(axis=0)
        X_c = X_tr - X_m
        y_c = y_tr - y_m
        A = X_c.T @ X_c + alpha * np.eye(p)
        W = np.linalg.solve(A, X_c.T @ y_c)
        y_pred = (X_te - X_m) @ W + y_m
        ss_res += np.sum((y_te - y_pred) ** 2, axis=0)
        ss_tot += np.sum((y_te - y_te.mean(axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / ss_tot, 0.0)
    return np.nan_to_num(r2, nan=0.0)


# ---------------------------------------------------------------------------
# Elbow classification
# ---------------------------------------------------------------------------

def classify_signal_by_elbow(r_squared: np.ndarray) -> dict:
    """Piecewise-linear elbow classifier on sorted R² values.

    Returns dict with ``is_signal`` (bool mask in original index order),
    ``n_signal``, ``elbow_strength`` ∈ [0, 1], ``elbow_r2``.
    """
    d = len(r_squared)
    r2_fit = np.maximum(r_squared, 0.0)
    order = np.argsort(r2_fit)[::-1]
    sorted_r2 = r2_fit[order]

    if sorted_r2[0] <= 0:
        return {
            "is_signal": np.zeros(d, dtype=bool),
            "n_signal": 0,
            "elbow_strength": 0.0,
            "elbow_r2": 0.0,
        }

    def _segment_rss(vals: np.ndarray, start: int, end: int) -> float:
        seg = vals[start:end]
        n = len(seg)
        if n <= 1:
            return 0.0
        t = np.arange(n, dtype=float)
        t_mean = t.mean()
        y_mean = seg.mean()
        b_num = np.dot(t - t_mean, seg - y_mean)
        b_den = max(np.dot(t - t_mean, t - t_mean), 1e-30)
        b = b_num / b_den
        pred = y_mean + b * (t - t_mean)
        return float(np.sum((seg - pred) ** 2))

    rss_single = _segment_rss(sorted_r2, 0, d)
    best_k, best_rss = 1, float("inf")
    for k in range(1, d):
        rss = _segment_rss(sorted_r2, 0, k) + _segment_rss(sorted_r2, k, d)
        if rss < best_rss:
            best_rss = rss
            best_k = k

    elbow_strength = max(1.0 - best_rss / rss_single, 0.0) if rss_single > 1e-15 else 0.0
    elbow_r2 = float(sorted_r2[best_k - 1])
    is_signal = np.zeros(d, dtype=bool)
    is_signal[order[:best_k]] = True
    return {
        "is_signal": is_signal,
        "n_signal": best_k,
        "elbow_strength": float(elbow_strength),
        "elbow_r2": elbow_r2,
    }


# ---------------------------------------------------------------------------
# Linear-algebra helpers
# ---------------------------------------------------------------------------

def count_recovered(spectrum: np.ndarray, is_signal: np.ndarray) -> dict:
    """Count how many signal components clear the nuisance floor.

    ``k`` is the number of signal components the elbow found; ``r_hat`` is how
    many of them have a spectral value strictly above the largest *nuisance*
    value. Recovery is all-or-nothing only at the extremes, so the class is

    ``none``    r_hat = 0     — every signal direction is buried in the bulk
    ``partial`` 0 < r_hat < k — the leading signal directions detach, the rest do not
    ``full``    r_hat = k     — exactly the Delta > 1 condition

    Note ``full`` is equivalent to Delta > 1 by construction; the point of the
    count is that it resolves the interior of the ``Delta <= 1`` half-plane,
    which the regime label collapses to a single "Neither"/"CP only" verdict.
    """
    k = int(np.count_nonzero(is_signal))
    if k == 0:
        return {"k": 0, "r_hat": 0, "recovery_class": "none"}
    nuisance = spectrum[~is_signal]
    if nuisance.size == 0:
        # Nothing was classified as nuisance: no floor to clear.
        return {"k": k, "r_hat": k, "recovery_class": "full"}
    floor = float(nuisance.max())
    r_hat = int(np.count_nonzero(spectrum[is_signal] > floor))
    cls = "none" if r_hat == 0 else ("full" if r_hat == k else "partial")
    return {"k": k, "r_hat": r_hat, "recovery_class": cls}


def _eigh_inv_sqrt(M: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, 1e-12)
    return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


# ---------------------------------------------------------------------------
# CCA: Δ_CA direct
# ---------------------------------------------------------------------------

def _cca_direct(Z1: np.ndarray, Z2: np.ndarray, labels: np.ndarray,
                n_components: int, folds: list[np.ndarray],
                reg: float = 1e-6) -> dict:
    n = Z1.shape[0]
    Z1c = Z1 - Z1.mean(axis=0)
    Z2c = Z2 - Z2.mean(axis=0)

    Sxx = Z1c.T @ Z1c / n + reg * np.eye(Z1.shape[1])
    Syy = Z2c.T @ Z2c / n + reg * np.eye(Z2.shape[1])
    Sxy = Z1c.T @ Z2c / n

    Sx_isqrt = _eigh_inv_sqrt(Sxx)
    Sy_isqrt = _eigh_inv_sqrt(Syy)
    M = Sx_isqrt @ Sxy @ Sy_isqrt
    P, phi, Qt = np.linalg.svd(M, full_matrices=False)

    nc = min(n_components, len(phi))
    phi = np.clip(phi[:nc], 0.0, 1.0)
    W_x = Sx_isqrt @ P[:, :nc]
    W_y = Sy_isqrt @ Qt[:nc, :].T

    r2 = np.zeros((nc, labels.shape[1]))
    for j in range(nc):
        joint = np.column_stack([Z1c @ W_x[:, j], Z2c @ W_y[:, j]])
        r2[j] = _r2_ridge_2d(joint, labels, folds)
    sum_r2 = r2.sum(axis=1)
    elbow = classify_signal_by_elbow(sum_r2)
    is_signal = elbow["is_signal"]

    if is_signal.any() and (~is_signal).any():
        min_signal = float(phi[is_signal].min())
        max_nuisance = float(phi[~is_signal].max())
        delta_ca = min_signal / max_nuisance if max_nuisance > 0 else float("inf")
    elif is_signal.any():
        delta_ca = float("inf")
    else:
        delta_ca = 0.0

    return {
        "phi": phi,
        "r2_matrix": r2,
        "sum_r2": sum_r2,
        "is_signal": is_signal,
        "n_signal": int(is_signal.sum()),
        "elbow_strength": elbow["elbow_strength"],
        "elbow_r2": elbow["elbow_r2"],
        "delta_ca": delta_ca,
        **count_recovered(phi, is_signal),
    }


# ---------------------------------------------------------------------------
# Regression matrix: Δ_CP direct
# ---------------------------------------------------------------------------

def _cp_direct(Z1: np.ndarray, Z2: np.ndarray, labels: np.ndarray,
               n_components: int, folds: list[np.ndarray],
               reg: float = 1e-6) -> dict:
    n = Z1.shape[0]
    Z1c = Z1 - Z1.mean(axis=0)
    Z2c = Z2 - Z2.mean(axis=0)

    Sxx = Z1c.T @ Z1c / n + reg * np.eye(Z1.shape[1])
    Syx = Z2c.T @ Z1c / n
    Sx_isqrt = _eigh_inv_sqrt(Sxx)
    A = Syx @ Sx_isqrt
    _, sigma_a, Vt_a = np.linalg.svd(A, full_matrices=False)
    nc = min(n_components, len(sigma_a))
    sigma_a = sigma_a[:nc]
    V_a = Vt_a[:nc, :].T  # source-side directions, (d_x, nc)

    W_source = Sx_isqrt @ V_a  # (d_x, nc)
    r2 = np.zeros((nc, labels.shape[1]))
    for j in range(nc):
        score = Z1c @ W_source[:, j]
        r2[j] = _r2_ridge_1d(score, labels, folds)
    sum_r2 = r2.sum(axis=1)
    elbow = classify_signal_by_elbow(sum_r2)
    is_signal = elbow["is_signal"]

    if is_signal.any() and (~is_signal).any():
        min_signal = float(sigma_a[is_signal].min())
        max_nuisance = float(sigma_a[~is_signal].max())
        delta_cp = min_signal / max_nuisance if max_nuisance > 0 else float("inf")
    elif is_signal.any():
        delta_cp = float("inf")
    else:
        delta_cp = 0.0

    return {
        "sigma_a": sigma_a,
        "r2_matrix": r2,
        "sum_r2": sum_r2,
        "is_signal": is_signal,
        "n_signal": int(is_signal.sum()),
        "elbow_strength": elbow["elbow_strength"],
        "delta_cp": delta_cp,
        **count_recovered(sigma_a, is_signal),
    }


# ---------------------------------------------------------------------------
# Regime + driver
# ---------------------------------------------------------------------------

def regime_from_deltas(delta_ca: float, delta_cp: float) -> str:
    if delta_ca > 1 and delta_cp > 1:
        return "Both"
    if delta_ca > 1:
        return "CA only"
    if delta_cp > 1:
        return "CP only"
    return "Neither"


@dataclass
class PhaseEstimate:
    pair_label: str
    n_matched: int
    n_components: int
    delta_ca: float
    delta_cp_x_to_y: float
    delta_cp_y_to_x: float
    regime: str
    n_signal_cca: int
    n_signal_cp_x_to_y: int
    n_signal_cp_y_to_x: int
    elbow_strength_cca: float
    elbow_strength_cp_x_to_y: float
    elbow_strength_cp_y_to_x: float
    selected_direction: str  # source modality with higher Δ_CP
    # r_hat = signal components above the nuisance floor, out of k signal
    # components. r_hat == k is exactly Delta > 1; r_hat resolves the rest.
    r_hat_ca: int
    k_ca: int
    recovery_class_ca: str
    r_hat_cp_x_to_y: int
    k_cp_x_to_y: int
    recovery_class_cp_x_to_y: str
    r_hat_cp_y_to_x: int
    k_cp_y_to_x: int
    recovery_class_cp_y_to_x: str
    cca_phi: np.ndarray = field(repr=False)
    cca_is_signal: np.ndarray = field(repr=False)
    cca_sum_r2: np.ndarray = field(repr=False)
    cp_xy_sigma_a: np.ndarray = field(repr=False)
    cp_xy_is_signal: np.ndarray = field(repr=False)
    cp_xy_sum_r2: np.ndarray = field(repr=False)
    cp_yx_sigma_a: np.ndarray = field(repr=False)
    cp_yx_is_signal: np.ndarray = field(repr=False)
    cp_yx_sum_r2: np.ndarray = field(repr=False)

    def to_summary(self) -> dict:
        # Per-spectrum parameter summaries.
        # ρ = signal canonical correlations (CCA)
        # ν = nuisance canonical correlations (CCA)
        # τ = signal SVD-A singular values
        # ξ = nuisance SVD-A singular values
        rho = self.cca_phi[self.cca_is_signal]
        nu = self.cca_phi[~self.cca_is_signal]
        tau_xy = self.cp_xy_sigma_a[self.cp_xy_is_signal]
        xi_xy = self.cp_xy_sigma_a[~self.cp_xy_is_signal]
        tau_yx = self.cp_yx_sigma_a[self.cp_yx_is_signal]
        xi_yx = self.cp_yx_sigma_a[~self.cp_yx_is_signal]

        def _stats(a: np.ndarray) -> tuple[float, float, float]:
            if a.size == 0:
                return float("nan"), float("nan"), float("nan")
            return float(a.min()), float(a.mean()), float(a.max())

        rho_min, rho_mean, rho_max = _stats(rho)
        nu_min, nu_mean, nu_max = _stats(nu)
        tau_xy_min, tau_xy_mean, _ = _stats(tau_xy)
        xi_xy_min, xi_xy_mean, xi_xy_max = _stats(xi_xy)
        tau_yx_min, tau_yx_mean, _ = _stats(tau_yx)
        xi_yx_min, xi_yx_mean, xi_yx_max = _stats(xi_yx)

        return {
            "pair_label": self.pair_label,
            "n_matched": self.n_matched,
            "n_components": self.n_components,
            "delta_ca": self.delta_ca,
            "delta_cp_x_to_y": self.delta_cp_x_to_y,
            "delta_cp_y_to_x": self.delta_cp_y_to_x,
            "delta_cp": max(self.delta_cp_x_to_y, self.delta_cp_y_to_x),
            "regime": self.regime,
            "n_signal_cca": self.n_signal_cca,
            "n_signal_cp_x_to_y": self.n_signal_cp_x_to_y,
            "n_signal_cp_y_to_x": self.n_signal_cp_y_to_x,
            "elbow_strength_cca": self.elbow_strength_cca,
            "elbow_strength_cp_x_to_y": self.elbow_strength_cp_x_to_y,
            "elbow_strength_cp_y_to_x": self.elbow_strength_cp_y_to_x,
            "selected_direction": self.selected_direction,
            # Recovered-component counts.
            "r_hat_ca": self.r_hat_ca,
            "k_ca": self.k_ca,
            "recovery_class_ca": self.recovery_class_ca,
            "r_hat_cp_x_to_y": self.r_hat_cp_x_to_y,
            "k_cp_x_to_y": self.k_cp_x_to_y,
            "recovery_class_cp_x_to_y": self.recovery_class_cp_x_to_y,
            "r_hat_cp_y_to_x": self.r_hat_cp_y_to_x,
            "k_cp_y_to_x": self.k_cp_y_to_x,
            "recovery_class_cp_y_to_x": self.recovery_class_cp_y_to_x,
            # CCA spectrum summaries (ρ, ν).
            "rho_min": rho_min,
            "rho_mean": rho_mean,
            "rho_max": rho_max,
            "nu_min": nu_min,
            "nu_mean": nu_mean,
            "nu_max": nu_max,
            # SVD-A spectrum summaries (τ, ξ) — both directions.
            "tau_min_x_to_y": tau_xy_min,
            "tau_mean_x_to_y": tau_xy_mean,
            "xi_max_x_to_y": xi_xy_max,
            "xi_mean_x_to_y": xi_xy_mean,
            "xi_min_x_to_y": xi_xy_min,
            "tau_min_y_to_x": tau_yx_min,
            "tau_mean_y_to_x": tau_yx_mean,
            "xi_max_y_to_x": xi_yx_max,
            "xi_mean_y_to_x": xi_yx_mean,
            "xi_min_y_to_x": xi_yx_min,
        }


def prereduce_and_center(Z1: np.ndarray, Z2: np.ndarray,
                         pca_prereduce: Optional[int] = 100,
                         seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if pca_prereduce is not None:
        if Z1.shape[1] > pca_prereduce:
            Z1 = PCA(n_components=pca_prereduce, random_state=seed).fit_transform(Z1)
        if Z2.shape[1] > pca_prereduce:
            Z2 = PCA(n_components=pca_prereduce, random_state=seed).fit_transform(Z2)
    Z1 = Z1 - Z1.mean(axis=0)
    Z2 = Z2 - Z2.mean(axis=0)
    return Z1, Z2


def estimate_phase_direct(
    Z1: np.ndarray,
    Z2: np.ndarray,
    labels: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
    n_components: int = 50,
    cv: int = 5,
    pca_prereduce: Optional[int] = 100,
    seed: int = 42,
) -> PhaseEstimate:
    """Run the direct-spectral phase-diagram estimation on one modality pair.

    Parameters
    ----------
    Z1, Z2
        Matched embeddings, shape (N, d_a) and (N, d_b). Same row order.
    labels
        Oracle labels, shape (N, L). Use a single column for logg-only.
    n_components
        Number of CCA / SVD-A components to retain.
    pca_prereduce
        If set, PCA-reduce each modality to this many components before estimation.

    Returns
    -------
    PhaseEstimate with Δ_CA, Δ_CP (both directions), regime, and per-step
    spectra / signal masks for plotting.
    """
    if labels.ndim == 1:
        labels = labels[:, None]
    if Z1.shape[0] != Z2.shape[0] or Z1.shape[0] != labels.shape[0]:
        raise ValueError(f"Row mismatch: Z1={Z1.shape}, Z2={Z2.shape}, labels={labels.shape}")
    n = Z1.shape[0]

    Z1, Z2 = prereduce_and_center(Z1, Z2, pca_prereduce=pca_prereduce, seed=seed)
    folds = _make_cv_folds(n, cv=cv, seed=seed)

    cca = _cca_direct(Z1, Z2, labels, n_components=n_components, folds=folds)
    cp_xy = _cp_direct(Z1, Z2, labels, n_components=n_components, folds=folds)
    cp_yx = _cp_direct(Z2, Z1, labels, n_components=n_components, folds=folds)

    delta_ca = cca["delta_ca"]
    delta_cp = max(cp_xy["delta_cp"], cp_yx["delta_cp"])
    regime = regime_from_deltas(delta_ca, delta_cp)
    selected = name_a if cp_xy["delta_cp"] >= cp_yx["delta_cp"] else name_b

    return PhaseEstimate(
        pair_label=f"{name_a} x {name_b}",
        n_matched=n,
        n_components=int(min(n_components, Z1.shape[1], Z2.shape[1])),
        delta_ca=delta_ca,
        delta_cp_x_to_y=cp_xy["delta_cp"],
        delta_cp_y_to_x=cp_yx["delta_cp"],
        regime=regime,
        n_signal_cca=cca["n_signal"],
        n_signal_cp_x_to_y=cp_xy["n_signal"],
        n_signal_cp_y_to_x=cp_yx["n_signal"],
        elbow_strength_cca=cca["elbow_strength"],
        elbow_strength_cp_x_to_y=cp_xy["elbow_strength"],
        elbow_strength_cp_y_to_x=cp_yx["elbow_strength"],
        selected_direction=selected,
        r_hat_ca=cca["r_hat"],
        k_ca=cca["k"],
        recovery_class_ca=cca["recovery_class"],
        r_hat_cp_x_to_y=cp_xy["r_hat"],
        k_cp_x_to_y=cp_xy["k"],
        recovery_class_cp_x_to_y=cp_xy["recovery_class"],
        r_hat_cp_y_to_x=cp_yx["r_hat"],
        k_cp_y_to_x=cp_yx["k"],
        recovery_class_cp_y_to_x=cp_yx["recovery_class"],
        cca_phi=cca["phi"],
        cca_is_signal=cca["is_signal"],
        cca_sum_r2=cca["sum_r2"],
        cp_xy_sigma_a=cp_xy["sigma_a"],
        cp_xy_is_signal=cp_xy["is_signal"],
        cp_xy_sum_r2=cp_xy["sum_r2"],
        cp_yx_sigma_a=cp_yx["sigma_a"],
        cp_yx_is_signal=cp_yx["is_signal"],
        cp_yx_sum_r2=cp_yx["sum_r2"],
    )
