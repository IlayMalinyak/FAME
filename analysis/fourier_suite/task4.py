"""Task 4 — The stationarity coordinate as an information metric.

4a: monotone reparametrization t(Teff) maximizing R2_Toep (positive
piecewise-log-linear dt/dTeff on knots, Nelder-Mead) vs the cumulative
arclength of the binned latent trajectory. NOTE: the two only differ under
EQUAL-WIDTH binning in the candidate coordinate (equal-count bins are
invariant to monotone reparametrization), so this task uses equal-width bins.
4b: SKIPPED - no synthetic spectral grid / precomputed Fisher information
input exists in this repo."""
from __future__ import annotations

import numpy as np

# np.trapz was removed in numpy 2.4 (the cu130 image); trapezoid is the same rule
_trapz = getattr(np, "trapezoid", None) or np.trapz

from analysis.fourier_suite.common import (
    INK, MODE_COLORS, MUTED, bin_latents, equal_width_edges, fast_bin_means,
    gram_r2, plt, save_arrays, savefig)
from analysis.fourier_suite.config import MIN_PER_BIN, NBINS, TEFF_RANGE
from analysis.fourier_suite.task2 import primary_sample

NKNOT = 10
NBOOT_ARC = 200


def _arclength_t(x: np.ndarray, S: np.ndarray):
    """Cumulative latent arclength on the equal-width Teff lattice."""
    edges = equal_width_edges(*TEFF_RANGE, NBINS)
    c, W, _ = bin_latents(x, S, edges)
    seg = np.linalg.norm(np.diff(W, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    t /= t[-1]
    return c, t


def _r2_of_t(t_star: np.ndarray, S: np.ndarray) -> float:
    edges = np.linspace(t_star.min(), t_star.max() + 1e-9, NBINS + 1)
    assign = np.clip(np.digitize(t_star, edges) - 1, 0, NBINS - 1)
    W, cnt, _ = fast_bin_means(assign, S, NBINS)
    keep = cnt >= MIN_PER_BIN
    return gram_r2(W[keep], cnt[keep])


def run(d: dict, res, rng: np.random.Generator) -> dict:
    x, S = primary_sample(d)

    # baseline: raw Teff, equal-width bins
    r2_teff = _r2_of_t(x, S)

    # arclength estimate + bootstrap band on dt/dTeff
    c_arc, t_arc = _arclength_t(x, S)
    t_star_arc = np.interp(x, c_arc, t_arc)
    r2_arc = _r2_of_t(t_star_arc, S)
    dens_arc = np.gradient(t_arc, c_arc)
    boots = np.full((NBOOT_ARC, len(c_arc)), np.nan)
    n = len(x)
    for b in range(NBOOT_ARC):
        idx = rng.integers(0, n, n)
        try:
            cb, tb = _arclength_t(x[idx], S[idx])
            boots[b] = np.gradient(np.interp(c_arc, cb, tb), c_arc)
        except Exception:  # noqa: BLE001
            continue
    band = np.nanpercentile(boots, [16, 84], axis=0)

    # optimized monotone spline: dt/dT = exp(interp(theta)) on NKNOT knots
    knots = np.quantile(x, np.linspace(0, 1, NKNOT))
    grid = np.linspace(x.min(), x.max(), 400)

    def t_of(theta, xs):
        v = np.exp(np.interp(grid, knots, theta))
        tt = np.concatenate([[0.0], np.cumsum(
            0.5 * (v[1:] + v[:-1]) * np.diff(grid))])
        tt /= tt[-1]
        return np.interp(xs, grid, tt)

    from scipy.optimize import minimize
    obj = lambda th: -_r2_of_t(t_of(th, x), S)
    # two inits: neutral (identity) and the arclength density; Powell handles
    # the noisy 10-D landscape far better than Nelder-Mead here
    th_arc = np.log(np.maximum(np.interp(knots, c_arc, dens_arc), 1e-8))
    sols = [minimize(obj, th0, method="Powell",
                     options=dict(maxiter=4000, xtol=1e-3, ftol=1e-5))
            for th0 in (np.zeros(NKNOT), th_arc)]
    which = int(np.argmin([s.fun for s in sols]))
    sol = sols[which]
    init_used = ["neutral", "arclength"][which]
    r2_flat_init = -sols[0].fun
    r2_opt = -sol.fun
    dens_opt = np.exp(np.interp(grid, knots, sol.x))
    tt_grid = np.concatenate([[0.0], np.cumsum(
        0.5 * (dens_opt[1:] + dens_opt[:-1]) * np.diff(grid))])
    dens_opt /= tt_grid[-1]

    # do the eigenmodes become SINUSOIDAL in the arclength coordinate?
    # (task 2 in Teff finds distorted modes - the reparametrization test)
    from analysis.fourier_suite.common import (bin_latents, count_nodes,
                                               eigenmodes, fit_mode,
                                               parity_of, rescale_x)
    fit_cmp = {}
    for tag, coord in (("Teff", x), ("t (arclength)", t_star_arc)):
        e = np.linspace(coord.min(), coord.max() + 1e-9, NBINS + 1)
        c_, W_, n_ = bin_latents(coord, S, e)
        phi_, _, _, _ = eigenmodes(W_, n_, kmax=4)
        xr_ = rescale_x(c_)
        fit_cmp[tag] = [fit_mode(xr_, phi_[:, m_], parity_of(m_ + 1))
                        for m_ in range(4)]
    mode_gain = [fit_cmp["t (arclength)"][m_][2] - fit_cmp["Teff"][m_][2]
                 for m_ in range(4)]

    # self-consistency: correlation of the two normalized densities
    dens_arc_g = np.interp(grid, c_arc, dens_arc)
    dens_arc_n = dens_arc_g / _trapz(dens_arc_g, grid)
    dens_opt_n = dens_opt / _trapz(dens_opt, grid)
    r_consist = float(np.corrcoef(dens_arc_n, dens_opt_n)[0, 1])

    ok = r_consist > 0.9
    verdict = "PASS" if ok else "FAIL"
    print(f"[t4] R2: teff {r2_teff:.3f} -> arclength {r2_arc:.3f} -> "
          f"optimized {r2_opt:.3f}; consistency r={r_consist:.3f}")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    ax = axes[0]
    ax.plot(c_arc, t_arc, "o-", ms=4, color=MODE_COLORS[0], label="arclength")
    ax.plot(grid, np.interp(grid, grid,
            np.concatenate([[0.0], np.cumsum(0.5 * (dens_opt[1:]
            + dens_opt[:-1]) * np.diff(grid))]) /
            np.concatenate([[0.0], np.cumsum(0.5 * (dens_opt[1:]
            + dens_opt[:-1]) * np.diff(grid))])[-1]), "-",
            color=MODE_COLORS[1], label="optimized spline")
    ax.set_xlabel(r"$T_{\rm eff}$ [K]"), ax.set_ylabel(r"$t(T_{\rm eff})$")
    ax.set_title("monotone reparametrization")
    ax.legend(frameon=False)
    ax = axes[1]
    scale = _trapz(dens_arc_g, grid)
    ax.fill_between(c_arc, band[0] / scale, band[1] / scale,
                    color=MODE_COLORS[0], alpha=0.25, label="arclength 68%")
    ax.plot(grid, dens_arc_n, "-", color=MODE_COLORS[0], lw=2,
            label="arclength")
    ax.plot(grid, dens_opt_n, "--", color=MODE_COLORS[1], lw=2,
            label="optimized")
    ax.set_xlabel(r"$T_{\rm eff}$ [K]")
    ax.set_ylabel(r"$dt/dT_{\rm eff}$ (unit integral)")
    ax.set_title(f"resolution density, r={r_consist:.2f}")
    ax.legend(frameon=False)
    ax = axes[2]
    vals = [r2_teff, r2_arc, r2_opt]
    ax.bar(range(3), vals, color=[MUTED, MODE_COLORS[0], MODE_COLORS[1]])
    ax.set_xticks(range(3), ["raw Teff", "arclength $t$", "optimized $t$"])
    ax.set_ylabel(r"$R^2_{\rm Toep}$ (equal-width bins in $t$)")
    ax.set_ylim(min(vals) - 0.05, 1.0)
    ax.set_title("stationarity gain")
    fig.suptitle("Task 4 — The stationarity coordinate", fontsize=15,
                 fontweight="bold")
    savefig(fig, "task4_metric")

    save_arrays("task4", c_arc=c_arc, t_arc=t_arc, dens_arc=dens_arc,
                band=band, grid=grid, dens_opt=dens_opt_n, theta=sol.x,
                r2=np.array([r2_teff, r2_arc, r2_opt]),
                r_consist=r_consist)

    lines = [
        "## Task 4 — Stationarity coordinate as an information metric",
        "",
        "Equal-width binning in the candidate coordinate (equal-count bins "
        "are invariant to monotone reparametrization, which would make this "
        "task ill-posed - noted as a deviation from the general "
        "equal-count default).",
        "",
        f"R2_Toep: raw Teff {r2_teff:.3f} -> arclength t {r2_arc:.3f} -> "
        f"optimized monotone spline {r2_opt:.3f} ({NKNOT} knots; winning "
        f"init: {init_used}; neutral-init optimum {r2_flat_init:.3f}).",
        f"Self-consistency of dt/dTeff (arclength vs optimized, unit-"
        f"integral, Pearson): r = {r_consist:.3f} (criterion > 0.9).",
        "",
        "Sinusoidality of modes 1-4 (open-BC form fit R2), Teff coordinate "
        "vs arclength coordinate t: "
        + "; ".join(
            f"mode {m_+1}: {fit_cmp['Teff'][m_][2]:.2f} -> "
            f"{fit_cmp['t (arclength)'][m_][2]:.2f}" for m_ in range(4))
        + ". A positive shift means the latent trajectory is closer to a "
        "stationary (Fourier) geometry in t than in Teff.",
        "",
        "The resolution density peaks where the embedding allocates the "
        "most representational resolution per Kelvin (see figure; 68% "
        "bootstrap band from star resampling, "
        f"{NBOOT_ARC} resamples).",
        "",
        "4b (Fisher-information comparison): **SKIPPED** - no synthetic "
        "spectral grid (PHOENIX/Kurucz interpolator) or precomputed "
        "F(Teff) input exists in this repository. The headline claim "
        "'resolution follows physical information content' therefore "
        "remains UNTESTED here.",
        "",
        f"**Verdict: {verdict}** (4a self-consistency"
        f"{' met' if ok else ' NOT met'}; 4b skipped).",
    ]
    res.add("\n".join(lines))
    return dict(verdict=verdict, r_consist=r_consist,
                r2=(r2_teff, r2_arc, r2_opt))
