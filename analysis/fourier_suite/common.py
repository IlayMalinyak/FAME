"""Shared machinery: binning, Gram/Toeplitz, eigenmodes, sinusoid fits,
kernel fits, quantization solver, principal angles, results writer, figures."""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from analysis.fourier_suite.config import ARR, FIG, MIN_PER_BIN, RESULTS

INK, MUTED = "#1f2937", "#9ca3af"
MODE_COLORS = ["#2563eb", "#b45309", "#0e9f6e", "#7c3aed",
               "#be185d", "#0369a1", "#65a30d", "#92400e"]
TEFF_CMAP = ListedColormap(plt.cm.plasma(np.linspace(0.02, 0.90, 256)))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "figure.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.18,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 13, "axes.labelweight": "bold",
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def savefig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {FIG / name}.png/.pdf")


def save_arrays(name: str, **arrs) -> None:
    ARR.mkdir(parents=True, exist_ok=True)
    np.savez(ARR / f"{name}.npz", **arrs)
    print(f"[arr] {ARR / name}.npz")


class Results:
    """Running results.md: sections appended in task order, one file."""

    def __init__(self):
        self.sections: list[str] = []
        self._t0 = time.time()

    def add(self, md: str) -> None:
        self.sections.append(md)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text("\n\n".join(self.sections) + "\n")
        print(f"[results] section written ({len(self.sections)} total)")


# ---------------------------------------------------------------- binning ---

def equal_count_edges(x: np.ndarray, nbins: int) -> np.ndarray:
    e = np.quantile(x, np.linspace(0, 1, nbins + 1))
    e[0], e[-1] = e[0] - 1e-9, e[-1] + 1e-9
    return np.unique(e)


def equal_width_edges(lo: float, hi: float, nbins: int) -> np.ndarray:
    return np.linspace(lo, hi, nbins + 1)


def bin_latents(x: np.ndarray, S: np.ndarray, edges: np.ndarray,
                min_per_bin: int = MIN_PER_BIN):
    """Bin-mean latents along x. Returns centers (mean x/bin), W, counts."""
    which = np.digitize(x, edges) - 1
    nb = len(edges) - 1
    centers, W, counts = [], [], []
    for bi in range(nb):
        r = np.where(which == bi)[0]
        if len(r) < min_per_bin:
            continue
        centers.append(float(x[r].mean()))
        W.append(S[r].mean(axis=0))
        counts.append(len(r))
    return np.array(centers), np.stack(W), np.array(counts)


def fast_bin_means(assign: np.ndarray, S: np.ndarray, nb: int):
    """Vectorized per-bin means for bootstrap loops. assign in [0, nb).
    Returns (means, counts, kept-bin indices)."""
    sums = np.zeros((nb, S.shape[1]))
    np.add.at(sums, assign, S)
    cnt = np.bincount(assign, minlength=nb).astype(float)
    ok = cnt > 0
    return sums[ok] / cnt[ok, None], cnt[ok], np.where(ok)[0]


# ------------------------------------------------------- Gram / Toeplitz ---

def center_rows(W: np.ndarray, counts: np.ndarray | None = None) -> np.ndarray:
    if counts is None:
        return W - W.mean(axis=0)
    w = counts / counts.sum()
    return W - (w[:, None] * W).sum(axis=0)


def toeplitz_average(G: np.ndarray) -> np.ndarray:
    n = len(G)
    lag = np.abs(np.arange(n)[None, :] - np.arange(n)[:, None])
    T = np.zeros_like(G)
    for l in np.unique(lag):
        m = lag == l
        T[m] = G[m].mean()
    return T


def toeplitz_r2(G: np.ndarray) -> float:
    T = toeplitz_average(G)
    return 1.0 - float(((G - T) ** 2).sum() / (G ** 2).sum())


def gram_r2(W: np.ndarray, counts: np.ndarray | None = None) -> float:
    # counts intentionally UNUSED for centering: the lattice kernel theory
    # assumes the uniform measure on the ordered coordinate; population-
    # weighted centering re-introduces the sampling density (verified to
    # corrupt mode 1: nodes [2,2,..], R2 0.87 -> 0.74). Counts are still
    # propagated to bootstraps and the GP-null noise model.
    Wc = center_rows(W, None)
    return toeplitz_r2(Wc @ Wc.T)


def boot_r2(x: np.ndarray, S: np.ndarray, edges: np.ndarray, nboot: int,
            rng: np.random.Generator, min_per_bin: int = MIN_PER_BIN):
    """Star-bootstrap of R2_Toep with FIXED bin edges. Returns samples."""
    n = len(x)
    nb = len(edges) - 1
    base_assign = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    out = np.empty(nboot)
    for b in range(nboot):
        idx = rng.integers(0, n, n)
        W, cnt, _ = fast_bin_means(base_assign[idx], S[idx], nb)
        keep = cnt >= min_per_bin
        out[b] = gram_r2(W[keep], cnt[keep])
    return out


def ci68(samples: np.ndarray):
    return float(np.percentile(samples, 16)), float(np.percentile(samples, 84))


# ------------------------------------------------------------ eigenmodes ---

def eigenmodes(W: np.ndarray, counts: np.ndarray | None = None, kmax: int = 12):
    """SVD of the centered bin-mean matrix. Returns phi (nb,k) with
    ||phi_n||^2 = nb, Gram eigenvalues lam, amplitudes a=sqrt(lam), Vt.
    Centering is unweighted (uniform coordinate measure; see gram_r2)."""
    Wc = center_rows(W, None)
    U, Sv, Vt = np.linalg.svd(Wc, full_matrices=False)
    k = min(kmax, len(Sv))
    nb = len(W)
    phi = U[:, :k] * np.sqrt(nb)
    lam = Sv[:k] ** 2
    return phi, lam, Sv[:k], Vt[:k]


def count_nodes(phi: np.ndarray, frac: float = 0.05) -> int:
    thr = frac * np.abs(phi).max()
    s = np.sign(phi[np.abs(phi) > thr])
    return int((s[1:] != s[:-1]).sum()) if len(s) else 0


# --------------------------------------------------------- sinusoid fits ---

def rescale_x(centers: np.ndarray) -> np.ndarray:
    mid = 0.5 * (centers.max() + centers.min())
    half = 0.5 * (centers.max() - centers.min())
    return (centers - mid) / half


def _basis(k: float, x: np.ndarray, parity: str) -> np.ndarray:
    if parity == "odd":
        return np.sin(k * x)
    return np.cos(k * x) - np.sin(k) / k


def fit_mode(x: np.ndarray, phi: np.ndarray, parity: str, kmax: float = 25.0,
             ngrid: int = 4000, refine: bool = True):
    """LS fit phi ~ A * basis(k, x); vectorized k-scan (+ optional refine).
    Returns k, A, R2."""
    grid = np.linspace(0.2, kmax, ngrid)
    if parity == "odd":
        B = np.sin(np.outer(grid, x))
    else:
        B = np.cos(np.outer(grid, x)) - (np.sin(grid) / grid)[:, None]
    bb = (B ** 2).sum(axis=1)
    pb = B @ phi
    var = float((phi ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - (var - pb ** 2 / np.maximum(bb, 1e-12)) / var
    i = int(np.argmax(r2))
    k, A, best = float(grid[i]), float(pb[i] / bb[i]), float(r2[i])
    if refine:
        from scipy.optimize import minimize_scalar

        def neg_r2(kk):
            b = _basis(kk, x, parity)
            s = float((b ** 2).sum())
            return -(1.0 - (var - float(phi @ b) ** 2 / max(s, 1e-12)) / var)

        res = minimize_scalar(neg_r2, bounds=(max(0.05, k - 0.3), k + 0.3),
                              method="bounded")
        if -res.fun > best:
            k, best = float(res.x), float(-res.fun)
            b = _basis(k, x, parity)
            A = float(phi @ b) / float((b ** 2).sum())
    return k, A, best


def parity_of(n: int) -> str:
    """Mode index n = 1, 2, ...: odd n -> sin, even n -> mean-centered cos."""
    return "odd" if n % 2 == 1 else "even"


# --------------------------------------------------------- kernel models ---

def a_lorentz(k, A, sig):
    return A / np.sqrt(1.0 + (sig * k) ** 2)


def a_gauss(k, A, sig):
    return A * np.exp(-(sig * k) ** 2 / 4.0)


def fit_amplitude_spectrum(kn: np.ndarray, an: np.ndarray, sa: np.ndarray):
    """Chi^2 fits of both kernel families. Returns dict per family."""
    from scipy.optimize import curve_fit
    out = {}
    for name, f in (("exponential", a_lorentz), ("gaussian", a_gauss)):
        p0 = (an[0], 1.0 / max(kn[0], 0.5))
        try:
            popt, pcov = curve_fit(f, kn, an, p0=p0, sigma=sa,
                                   absolute_sigma=True, maxfev=20000)
            chi2 = float((((an - f(kn, *popt)) / sa) ** 2).sum())
            m = len(kn)
            out[name] = dict(A=float(popt[0]), sigma=float(abs(popt[1])),
                             sigma_err=float(np.sqrt(pcov[1, 1])),
                             chi2=chi2, aic=chi2 + 2 * 2,
                             bic=chi2 + 2 * np.log(m))
        except Exception as e:  # noqa: BLE001
            out[name] = dict(error=str(e))
    return out


def k_quantized(n: int, sigma: float, iters: int = 400) -> float:
    """Open-BC quantization condition for the exponential kernel (prompt Eq.)."""
    k = n * np.pi / 2.0 + 0.3
    for _ in range(iters):
        if n % 2 == 1:
            k_new = (n + 1) * np.pi / 2.0 - np.arctan(sigma * k)
        else:
            k_new = n * np.pi / 2.0 + np.arctan(
                k / (1.0 + sigma * (1.0 + sigma) * k ** 2))
        k = 0.5 * k + 0.5 * k_new
    return float(k)


# ------------------------------------------------------ subspace algebra ---

def principal_angles(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Principal angles (rad, ascending) between column spans (orthonormalized)."""
    Qu, _ = np.linalg.qr(U)
    Qv, _ = np.linalg.qr(V)
    s = np.clip(np.linalg.svd(Qu.T @ Qv, compute_uv=False), -1, 1)
    return np.arccos(s)  # ascending angles (s is descending); [-1] = largest
