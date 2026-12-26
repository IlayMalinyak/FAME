"""Marginal-shape statistics: kurtosis, Hartigan dip, Epps-Pulley, null bands.

Every statistic is computed on a STANDARDISED 1-D projection (centre + unit
variance). Kurtosis is scale-invariant, but the dip and Epps-Pulley are not, and
Epps-Pulley in particular is only meaningful against a N(0,1) target.
"""
from __future__ import annotations

import numpy as np

# np.trapz was removed in numpy 2.4 (the cu130 image); trapezoid is the same rule
_trapz = getattr(np, "trapezoid", None) or np.trapz

from analysis.gaussianity.config import (CLIP_SIGMA, EP_T_HI, EP_T_LO, EP_T_N,
                                         EP_T_N_DENSE, N_RANDOM, VAR_FLOOR)

try:
    import diptest as _diptest
except ImportError:                                    # pragma: no cover
    _diptest = None


# --------------------------------------------------------------------------- #
# projections
# --------------------------------------------------------------------------- #
def pca_directions(X: np.ndarray, n_pc: int,
                   with_total: bool = False):
    """PCA fit ONCE on the analysis sample. Returns (components, eigenvalues),
    or (components, eigenvalues, total_variance) when with_total.

    Directions with variance below VAR_FLOOR * leading variance are dropped --
    they are numerical noise and their standardised marginal is meaningless.
    `total_variance` is over ALL retained directions, so var_frac in summary.csv
    is a fraction of the retained variance, not of the truncated head.
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    n = len(Xc)
    if n > Xc.shape[1]:
        # n >> d in every arm here, so eigendecompose the d x d covariance
        # instead of taking a full economy SVD of the n x d matrix. Identical
        # eigenvalues (agree to <1e-8) and identical directions up to sign,
        # 3-10x faster -- the null band refits PCA 100 times per panel, so this
        # is the difference between a 2.5 h and a ~1 h run.
        C = (Xc.T @ Xc) / max(n - 1, 1)
        w, V = np.linalg.eigh(C)
        var, Vt = w[::-1], V[:, ::-1].T
        var = np.maximum(var, 0.0)
    else:
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = s ** 2 / max(n - 1, 1)
    keep = var >= VAR_FLOOR * var[0]
    Vt, var = Vt[keep], var[keep]
    if with_total:
        return Vt[:n_pc], var[:n_pc], float(var.sum())
    return Vt[:n_pc], var[:n_pc]


def random_directions(d: int, m: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((m, d))
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def project(X: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """(n, d) x (k, d) -> (k, n) standardised projections."""
    P = (X - X.mean(axis=0, keepdims=True)) @ dirs.T
    sd = P.std(axis=0, ddof=1)
    sd[sd <= 0] = 1.0
    return (P / sd).T


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def excess_kurtosis(P: np.ndarray) -> np.ndarray:
    """Fisher excess kurtosis per row of P. 0 = Gaussian, -1.5 = arcsine,
    -1.2 = uniform. Population (biased) estimator, the convention the -1.5
    reference is quoted in."""
    x = P - P.mean(axis=1, keepdims=True)
    m2 = (x ** 2).mean(axis=1)
    m4 = (x ** 4).mean(axis=1)
    return m4 / np.maximum(m2 ** 2, 1e-300) - 3.0


def excess_kurtosis_clipped(P: np.ndarray, sigma: float = CLIP_SIGMA) -> np.ndarray:
    """Robustness twin. Real-data outliers push kurtosis POSITIVE and can mask a
    platykurtic head, so every kurtosis is reported both ways."""
    return excess_kurtosis(np.clip(P, -sigma, sigma))


def dip(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartigan dip statistic + p-value per row. Kurtosis alone cannot separate
    bimodal from uniform; the dip can (uniform is the least-favourable unimodal
    null, so a uniform marginal does NOT reject)."""
    if _diptest is None:
        return (np.full(len(P), np.nan), np.full(len(P), np.nan))
    d = np.empty(len(P))
    p = np.empty(len(P))
    for i, row in enumerate(P):
        d[i], p[i] = _diptest.diptest(np.ascontiguousarray(row, dtype=np.float64))
    return d, p


def epps_pulley(P: np.ndarray, n_knots: int = EP_T_N) -> np.ndarray:
    """The Epps-Pulley statistic exactly as algorithm 1 of Balestriero & LeCun 2025 implements it
    (arXiv:2511.08544, read directly -- not from memory of the paper):

        t      = linspace(-5, 5, 17)
        exp_f  = exp(-0.5 * t**2)            # N(0,1) CF *and* the weight
        ecf    = mean_n exp(1j * x_n * t)
        err    = |ecf - exp_f|**2 * exp_f
        T      = trapz(err, t) * N

    Note the paper's TEXT says w(t) = exp(-t^2/sigma^2) with sigma = 1, while
    the CODE weights by exp_f = exp(-t^2/2), i.e. sigma^2 = 2. We follow the
    code, since that is the operational definition of what their regulariser optimises.

    Large EP = far from N(0,1). This is the statistic that objective
    drives to zero, so it is the direct like-for-like readout: a Fourier
    manifold should show LARGE EP exactly where that objective would push hardest.
    """
    t = np.linspace(EP_T_LO, EP_T_HI, n_knots)
    exp_f = np.exp(-0.5 * t ** 2)
    N = P.shape[1]
    out = np.empty(len(P))
    for lo in range(0, len(P), 32):             # chunk to bound peak memory
        X = P[lo:lo + 32][:, :, None] * t[None, None, :]    # (k, N, T)
        re = np.cos(X).mean(axis=1)
        im = np.sin(X).mean(axis=1)
        err = ((re - exp_f) ** 2 + im ** 2) * exp_f
        out[lo:lo + 32] = _trapz(err, t, axis=1) * N
    return out


def epps_pulley_quadrature_error(P: np.ndarray) -> float:
    """Max relative difference between the paper's 17-knot quadrature and a
    129-knot one. 17 knots is a training-speed choice, not an accuracy claim, so
    we check it rather than inherit it."""
    a = epps_pulley(P, EP_T_N)
    b = epps_pulley(P, EP_T_N_DENSE)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


# --------------------------------------------------------------------------- #
# finite-sample null
# --------------------------------------------------------------------------- #
def _band(A: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    return np.nanpercentile(A, lo, axis=0), np.nanpercentile(A, hi, axis=0)


def null_band_pc(eigvals: np.ndarray, n: int, n_draws: int, lo: float, hi: float,
                 rng: np.random.Generator, with_dip: int = 0,
                 with_ep: int = 0) -> dict:
    """Moment-matched Gaussian null for the PC-rank curves.

    Draw n_draws synthetic samples of the SAME n from N(0, diag(eigvals)) --
    i.e. the arm's own covariance spectrum -- and push each through the
    IDENTICAL pipeline, *including re-fitting PCA on the synthetic sample*.
    Band = the lo-hi percentile per PC rank.

    Re-fitting PCA per draw is the whole point: a sample eigenvector is a
    data-selected direction, and selecting the max-variance direction of a
    finite sample biases its marginal. A band computed in a fixed basis would be
    too tight and would manufacture significance at the head, which is exactly
    where the registered prediction lives.

    Working in the eigenbasis (rather than the raw d-dimensional space) is
    exact, not an approximation: the pipeline -- centre, PCA, standardise -- is
    equivariant under the orthogonal change of basis that diagonalises Sigma,
    so the distribution of the statistics is unchanged. It just makes the null
    cost O(n K^2) instead of O(n d^2).
    """
    K = len(eigvals)
    sd = np.sqrt(np.maximum(eigvals, 0.0))
    k = np.full((n_draws, K), np.nan)
    kc = np.full((n_draws, K), np.nan)
    dp = np.full((n_draws, with_dip), np.nan) if with_dip else None
    ep = np.full((n_draws, min(with_ep, K)), np.nan) if with_ep else None
    for b in range(n_draws):
        Y = rng.standard_normal((n, K)) * sd
        V, _ = pca_directions(Y, K)
        P = project(Y, V)
        m = P.shape[0]
        k[b, :m] = excess_kurtosis(P)
        kc[b, :m] = excess_kurtosis_clipped(P)
        if with_dip:
            dp[b, :min(with_dip, m)] = dip(P[:with_dip])[0]
        if with_ep:
            ep[b, :min(with_ep, m)] = epps_pulley(P[:with_ep])
    out = dict(kurtosis=_band(k, lo, hi), kurtosis_clipped=_band(kc, lo, hi))
    if with_dip:
        out["dip"] = _band(dp, lo, hi)
    if with_ep:
        out["ep"] = _band(ep, lo, hi)
    return out


_RANDOM_NULL_CACHE: dict = {}


def null_band_random(n: int, n_dirs: int, n_draws: int, lo: float, hi: float,
                     rng: np.random.Generator, with_dip: bool = False,
                     with_ep: bool = False) -> dict:
    """Cached wrapper -- see _null_band_random_uncached.

    🔑 This null depends ONLY on n: a random projection of a Gaussian is exactly
    Gaussian and the direction is data-independent, so there is nothing
    arm-specific to recompute. Panels share a handful of distinct n values, so
    caching removes ~40 redundant recomputations of the same numbers.
    """
    key = (n, n_dirs, n_draws, lo, hi, with_dip, with_ep)
    if key not in _RANDOM_NULL_CACHE:
        _RANDOM_NULL_CACHE[key] = _null_band_random_uncached(
            n, n_dirs, n_draws, lo, hi, rng, with_dip, with_ep)
    return _RANDOM_NULL_CACHE[key]


def _null_band_random_uncached(n: int, n_dirs: int, n_draws: int, lo: float,
                               hi: float, rng: np.random.Generator,
                               with_dip: bool = False,
                               with_ep: bool = False) -> dict:
    """Null for the RANDOM-direction set. A random projection of a Gaussian is
    exactly Gaussian and the direction is data-independent, so the null is just
    the finite-n sampling distribution of each statistic on N(0,1) -- no PCA
    selection to model. Returns a single (lo, hi) pair per statistic, not a
    per-rank curve."""
    m = min(n_dirs, 64)                       # 64 x n_draws draws is plenty
    k = np.empty((n_draws, m))
    kc = np.empty((n_draws, m))
    dp = np.empty((n_draws, m)) if with_dip else None
    ep = np.empty((n_draws, m)) if with_ep else None
    for b in range(n_draws):
        P = rng.standard_normal((m, n))
        P = (P - P.mean(axis=1, keepdims=True)) / P.std(axis=1, ddof=1, keepdims=True)
        k[b] = excess_kurtosis(P)
        kc[b] = excess_kurtosis_clipped(P)
        if with_dip:
            dp[b] = dip(P)[0]
        if with_ep:
            ep[b] = epps_pulley(P)
    out = dict(kurtosis=_band(k.ravel()[:, None], lo, hi),
               kurtosis_clipped=_band(kc.ravel()[:, None], lo, hi))
    if with_dip:
        out["dip"] = _band(dp.ravel()[:, None], lo, hi)
    if with_ep:
        out["ep"] = _band(ep.ravel()[:, None], lo, hi)
    return out


# --------------------------------------------------------------------------- #
# verdict (decision rules fixed in REGISTERED_PREDICTIONS.md, section
# "Decision rules, fixed in advance")
# --------------------------------------------------------------------------- #
def arcsine_depth(kurt: np.ndarray, null_lo: np.ndarray) -> int:
    """Largest D such that PC1..PCD are ALL below the Gaussian null band.

    Reported alongside the registered median-based verdict because a median over
    PC1-8 hides rank structure: an arm whose PC1-2 are at -1.4 and whose PC5-8
    are heavy-tailed has a POSITIVE median while still carrying two clean
    arcsine-like modes. The honest comparison is depth-vs-depth against the
    measured-density control, which is itself limited to a few modes.
    """
    d = 0
    for i in range(len(kurt)):
        if kurt[i] < null_lo[i]:
            d += 1
        else:
            break
    return d


def bulk_inside(kurt: np.ndarray, null_lo: np.ndarray, null_hi: np.ndarray,
                first_bulk_rank: int = 17) -> float:
    """Fraction of BULK PCs (rank >= first_bulk_rank) inside the Gaussian band.
    The registered prediction asks for this explicitly ('bulk PCs inside the
    Gaussian band'), so it is measured rather than eyeballed off a figure."""
    k = kurt[first_bulk_rank - 1:]
    lo = null_lo[first_bulk_rank - 1:]
    hi = null_hi[first_bulk_rank - 1:]
    if not len(k):
        return float("nan")
    return float(np.mean((k >= lo) & (k <= hi)))


def outlier_fraction(P: np.ndarray, sigma: float = CLIP_SIGMA) -> np.ndarray:
    """Fraction of |z| > sigma per direction. A kurtosis of 400 on n ~ 2000 is a
    handful of stars, not a distribution shape -- this is the column that says
    which is which."""
    return (np.abs(P) > sigma).mean(axis=1)


def head_verdict(kurt: np.ndarray, kurt_clipped: np.ndarray,
                 null_lo: np.ndarray, null_hi: np.ndarray,
                 dip_p: np.ndarray, dip_alpha: float) -> tuple[str, str]:
    """Rule 3 of the preregistration, applied to PC1-PC8 (+ top-16 dip)."""
    h = slice(0, min(8, len(kurt)))
    k, kc = kurt[h], kurt_clipped[h]
    lo, hi = null_lo[h], null_hi[h]
    sign_flip = np.sum(np.sign(k) != np.sign(kc))
    below = int(np.sum(k < lo))
    above = int(np.sum(k > hi))
    outside = below + above
    nd = int(np.sum(np.asarray(dip_p)[:16] < dip_alpha)) if len(dip_p) else 0
    note = (f"PC1-8: {below} below / {above} above the null band; "
            f"median excess kurtosis {np.median(k):+.3f}; "
            f"{nd}/{min(16, len(dip_p))} top PCs reject dip unimodality")
    if sign_flip:
        return "AMBIGUOUS", (note + f"; 🚨 {sign_flip} of PC1-8 FLIP SIGN "
                                    "between clipped and unclipped")
    if below >= 4 and np.median(k) <= -0.5 and nd >= 4:
        return "ARCSINE", note
    if below >= 4:
        return "PLATYKURTIC", note
    if above >= 4:
        return "LEPTOKURTIC", note
    if outside <= 1:
        return "GAUSSIAN", note
    return "MIXED", note
