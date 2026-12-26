"""Positive controls — a synthetic pure-Fourier manifold through the identical
pipeline.

Rule 4 of the preregistration: if the uniform-coordinate control does not come
out ARCSINE, the pipeline is wrong and no verdict on the real arms may be
reported.

Two controls, because the -1.5 reference is the pure-1-D-UNIFORM limit and our
stars are not uniform in Teff:

  fourier_uniform    c ~ U(0,1), embedding = sum_k a_k cos(k*pi*c) + iso noise.
                     The textbook case. Its head MUST be arcsine-like.
  fourier_measured   identical, except c is the MEASURED Teff distribution of
                     the analysis sample, linearly rescaled to [0,1]. This is
                     the honest expectation for our data: it quantifies how far
                     from -1.5 a perfect Fourier manifold would land here, given
                     the star density we actually have.

Both are built at the SNR measured off the real arm, so the dilution from
star-level scatter (the lattice program works on BIN MEANS; this analysis works
on individual stars) is reproduced rather than assumed away.
"""
from __future__ import annotations

import numpy as np

from analysis.gaussianity.config import CTRL_D, CTRL_N_MODES, TEFF_RANGE


def measure_snr(X: np.ndarray, coord: np.ndarray, n_pc: int = 4,
                n_bins: int = 32) -> tuple[float, np.ndarray]:
    """Signal fraction and relative mode amplitudes of a real arm.

    signal fraction = between-bin variance / total variance, averaged over the
    top n_pc PCs, with bins in the physical coordinate. This is exactly the
    quantity that separates the bin-mean lattice (which the Fourier program
    measures) from the star-level marginal (which this suite measures).
    """
    from analysis.gaussianity.stats import pca_directions, project
    V, lam = pca_directions(X, n_pc)
    P = project(X, V)
    edges = np.linspace(TEFF_RANGE[0], TEFF_RANGE[1], n_bins + 1)
    which = np.clip(np.digitize(coord, edges) - 1, 0, n_bins - 1)
    fr = []
    for row in P:
        mu = np.array([row[which == b].mean() if (which == b).sum() > 5 else np.nan
                       for b in range(n_bins)])
        w = np.array([(which == b).sum() for b in range(n_bins)], float)
        ok = np.isfinite(mu)
        mu, w = mu[ok], w[ok]
        between = np.average((mu - np.average(mu, weights=w)) ** 2, weights=w)
        fr.append(between / row.var())          # row is standardised => var 1
    return float(np.mean(fr)), lam[:n_pc] / lam[0]


def synth(kind: str, n: int, signal_frac: float, amps: np.ndarray,
          rng: np.random.Generator, coord_samples: np.ndarray | None = None,
          d: int = CTRL_D, n_modes: int = CTRL_N_MODES) -> np.ndarray:
    """Build the synthetic embedding. `kind` in {"uniform", "measured"}."""
    if kind == "uniform":
        c = rng.uniform(0.0, 1.0, n)
    elif kind == "measured":
        assert coord_samples is not None
        # use the ACTUAL coordinate values when the sizes match -- resampling
        # with replacement would duplicate ~37 % of them and put identical
        # signal components on different stars for no reason
        t = (np.asarray(coord_samples, float) if n == len(coord_samples)
             else rng.choice(coord_samples, size=n, replace=True))
        c = (t - TEFF_RANGE[0]) / (TEFF_RANGE[1] - TEFF_RANGE[0])
        c = np.clip(c, 0.0, 1.0)
    else:
        raise ValueError(kind)

    a = np.asarray(amps, float)[:n_modes]
    a = np.sqrt(a / a[0])                       # eigenvalue ratio -> amplitude
    F = np.stack([a[k] * np.cos((k + 1) * np.pi * c) for k in range(n_modes)],
                 axis=1)                        # (n, n_modes)
    # random orthonormal embedding of the mode space into R^d
    Q, _ = np.linalg.qr(rng.standard_normal((d, n_modes)))
    Xs = F @ Q.T
    # isotropic noise at the measured SNR, matched on TOTAL variance
    sig_var = Xs.var(axis=0).sum()
    noise_var = sig_var * (1.0 - signal_frac) / max(signal_frac, 1e-6)
    Xn = rng.standard_normal((n, d)) * np.sqrt(noise_var / d)
    return Xs + Xn
