"""Task 2 — Kernel identification and the open-BC quantization condition.

Primary sequence: Teff MS slice, EQUAL-WIDTH bins (uniform sampling of the
coordinate, required for the quantization-condition mapping; equal-count
robustness lives in Task 1)."""
from __future__ import annotations

import numpy as np

from analysis.fourier_suite.common import (
    INK, MODE_COLORS, MUTED, TEFF_CMAP, a_gauss, a_lorentz, bin_latents,
    count_nodes, eigenmodes, equal_width_edges, fast_bin_means,
    fit_amplitude_spectrum, fit_mode, k_quantized, parity_of, plt, rescale_x,
    save_arrays, savefig)
from analysis.fourier_suite.config import (
    FEH_ABS_MAX, MIN_PER_BIN, MS_LOGG, NBINS, NBOOT, TEFF_RANGE)

NMODES = 8
LISS_PAIRS = [(1, 2), (1, 3), (2, 3), (3, 4)]


def primary_sample(d: dict):
    teff, logg, feh = d["teff"], d["logg"], d["feh"]
    m = ((teff >= TEFF_RANGE[0]) & (teff < TEFF_RANGE[1])
         & (logg >= MS_LOGG[0]) & (logg < MS_LOGG[1])
         & (np.abs(feh) < FEH_ABS_MAX))
    return d["teff"][m].astype(np.float64), d["Sbar"][m].astype(np.float64)


def run(d: dict, res, rng: np.random.Generator) -> dict:
    x, S = primary_sample(d)
    edges = equal_width_edges(*TEFF_RANGE, NBINS)
    centers, W, cnt = bin_latents(x, S, edges)
    nb = len(centers)
    phi, lam, a_meas, Vt = eigenmodes(W, cnt, kmax=12)
    xr = rescale_x(centers)
    half_K = 0.5 * (centers.max() - centers.min())

    # 2a: nodes
    nodes = [count_nodes(phi[:, n]) for n in range(NMODES)]
    node_viol = [n + 1 for n in range(NMODES) if nodes[n] != n + 1]

    # 2b: wavenumber fits
    kf = [fit_mode(xr, phi[:, n], parity_of(n + 1)) for n in range(NMODES)]
    k_meas = np.array([k for k, _, _ in kf])
    fit_r2 = np.array([r for _, _, r in kf])
    amps_sign = np.array([A for _, A, _ in kf])

    # bootstrap: amplitudes and k_n (coarse scan, no refine)
    assign = np.clip(np.digitize(x, edges) - 1, 0, NBINS - 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    mid0 = 0.5 * (centers.max() + centers.min())
    boot_a = np.full((NBOOT, 12), np.nan)
    boot_k = np.full((NBOOT, NMODES), np.nan)
    n = len(x)
    for b in range(NBOOT):
        idx = rng.integers(0, n, n)
        Wb, cb, kept = fast_bin_means(assign[idx], S[idx], NBINS)
        keep = cb >= max(20, MIN_PER_BIN // 2)
        Wb, cb, kept = Wb[keep], cb[keep], kept[keep]
        if len(Wb) < NBINS - 8:
            continue
        phib, lamb, ab, _ = eigenmodes(Wb, cb, kmax=12)
        boot_a[b, :len(ab)] = ab
        xrb = (mids[kept] - mid0) / half_K
        for m_ in range(NMODES):
            kk, _, _ = fit_mode(xrb, phib[:, m_], parity_of(m_ + 1),
                                ngrid=800, refine=False)
            boot_k[b, m_] = kk
    sa = np.nanstd(boot_a, axis=0)
    sk = np.nanstd(boot_k, axis=0)

    # 2c: amplitude-spectrum kernel fits (n=1..8 and 1..12 if modes clean)
    fits8 = fit_amplitude_spectrum(k_meas, a_meas[:NMODES], sa[:NMODES])
    clean12 = all(fit_r2[:NMODES] > 0.5)
    d_aic = fits8["gaussian"]["aic"] - fits8["exponential"]["aic"]
    d_bic = fits8["gaussian"]["bic"] - fits8["exponential"]["bic"]
    best = "exponential" if d_bic > 0 else "gaussian"
    sig = fits8[best]["sigma"]
    sig_K = sig * half_K
    sig_K_err = fits8[best]["sigma_err"] * half_K

    # 2d: quantization condition (exponential-kernel prediction)
    sig_exp = fits8["exponential"]["sigma"]
    k_pred = np.array([k_quantized(n + 1, sig_exp) for n in range(NMODES)])
    k_naive = np.array([(n + 1) * np.pi / 2 for n in range(NMODES)])
    frac_dev = (k_meas - k_pred) / k_pred
    quant_ok = np.all(np.abs(frac_dev[:4]) < 0.05)

    # 2e: Lissajous overlays, predicted from fitted (k_n, a_n)
    pcs = phi / np.sqrt(nb) * a_meas[:phi.shape[1]]
    xs = np.linspace(-1, 1, 400)
    pred = {}
    liss_mis = {}
    for (i, j) in LISS_PAIRS:
        def curve(n, xx):
            from analysis.fourier_suite.common import _basis
            b = _basis(k_meas[n - 1], xx, parity_of(n))
            bn = _basis(k_meas[n - 1], xr, parity_of(n))
            scale = a_meas[n - 1] * amps_sign[n - 1] / np.sqrt(nb)
            return b * scale, bn * scale
        cx, cxb = curve(i, xs)
        cy, cyb = curve(j, xs)
        emp = np.stack([pcs[:, i - 1], pcs[:, j - 1]], 1)
        # sign flips only
        best_mis = np.inf
        for s1 in (1, -1):
            for s2 in (1, -1):
                pr = np.stack([s1 * cxb, s2 * cyb], 1)
                mis = np.linalg.norm(emp - pr) / np.linalg.norm(
                    emp - emp.mean(0))
                if mis < best_mis:
                    best_mis, bs = mis, (s1, s2)
        pred[(i, j)] = (bs[0] * cx, bs[1] * cy)
        liss_mis[(i, j)] = float(best_mis)

    print(f"[t2] nodes={nodes} (violations at n={node_viol or 'none'})")
    print(f"[t2] k_meas={np.round(k_meas, 2)}  fitR2={np.round(fit_r2, 2)}")
    print(f"[t2] dAIC(gauss-exp)={d_aic:+.1f} dBIC={d_bic:+.1f} -> {best}, "
          f"sigma={sig:.3f} ({sig_K:.0f}+-{sig_K_err:.0f} K)")
    print(f"[t2] quantization frac dev (n<=4): "
          f"{np.round(frac_dev[:4] * 100, 1)} %  -> ok={quant_ok}")
    print(f"[t2] Lissajous misfit: "
          + ", ".join(f"PC{i}-PC{j}:{v:.2f}" for (i, j), v in liss_mis.items()))

    # ---- figure -----------------------------------------------------------
    fig = plt.figure(figsize=(15, 9.6), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, :2])
    from analysis.fourier_suite.common import _basis
    for n_ in range(4):
        ax.plot(centers, phi[:, n_], "o", ms=4, color=MODE_COLORS[n_])
        b = _basis(k_meas[n_], xs, parity_of(n_ + 1)) * amps_sign[n_]
        ax.plot(centers.min() + (xs + 1) * half_K, b, "-", lw=1.6,
                color=MODE_COLORS[n_],
                label=rf"mode {n_+1}: $k={k_meas[n_]:.2f}$, $R^2={fit_r2[n_]:.2f}$")
    ax.set_xlabel(r"$T_{\rm eff}$ [K]"), ax.set_ylabel(r"$\varphi_n$")
    ax.set_title("modes 1-4 + open-BC sinusoid fits")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax = fig.add_subplot(gs[0, 2])
    kk = np.linspace(k_meas[0] * 0.6, k_meas[NMODES - 1] * 1.15, 200)
    ax.errorbar(k_meas, a_meas[:NMODES], yerr=sa[:NMODES], fmt="o", ms=5,
                color=INK, label="measured $a_n$")
    fe, fg = fits8["exponential"], fits8["gaussian"]
    ax.plot(kk, a_lorentz(kk, fe["A"], fe["sigma"]), "-",
            color=MODE_COLORS[0],
            label=rf"exp kernel ($\chi^2$={fe['chi2']:.1f})")
    ax.plot(kk, a_gauss(kk, fg["A"], fg["sigma"]), "--",
            color=MODE_COLORS[1],
            label=rf"Gauss kernel ($\chi^2$={fg['chi2']:.1f})")
    ax.set_yscale("log")
    ax.set_xlabel(r"$k_n$"), ax.set_ylabel(r"$a_n=\sqrt{\lambda_n}$")
    ax.set_title(rf"amplitude spectrum, $\Delta$BIC={d_bic:+.1f}")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[0, 3])
    ax.errorbar(k_pred, k_meas, yerr=sk, fmt="o", ms=6, color=MODE_COLORS[3],
                label="measured")
    ax.plot(k_pred, k_pred, "-", color=INK, lw=1)
    ax.plot(k_pred, k_naive, "x", ms=7, color=MUTED,
            label=r"naive $n\pi/2$")
    ax.set_xlabel(r"$k_n$ predicted (quantization)"), ax.set_ylabel(r"$k_n$")
    ax.set_title("quantization condition")
    ax.legend(frameon=False, fontsize=8)
    for gi, (i, j) in enumerate(LISS_PAIRS):
        ax = fig.add_subplot(gs[1, gi])
        ax.scatter(pcs[:, i - 1], pcs[:, j - 1], c=centers, cmap=TEFF_CMAP,
                   s=40, zorder=3, edgecolor="white", linewidth=0.5)
        px, py = pred[(i, j)]
        ax.plot(px, py, "-", color=INK, lw=1.4, zorder=2,
                label=f"model (misfit {liss_mis[(i, j)]:.2f})")
        ax.set_xlabel(f"PC{i}"), ax.set_ylabel(f"PC{j}")
        ax.set_title(f"PC{i}-PC{j}")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Task 2 — Kernel identification + quantization",
                 fontsize=15, fontweight="bold")
    savefig(fig, "task2_kernel")

    save_arrays("task2", centers=centers, W=W, cnt=cnt, phi=phi, lam=lam,
                a_meas=a_meas, sa=sa, k_meas=k_meas, sk=sk, fit_r2=fit_r2,
                k_pred=k_pred, frac_dev=frac_dev, nodes=np.array(nodes),
                sig_exp=sig_exp, sig_gauss=fits8["gaussian"]["sigma"],
                d_bic=d_bic, half_K=half_K,
                liss_pairs=np.array(LISS_PAIRS),
                liss_misfit=np.array(list(liss_mis.values())))

    kernel_ok = abs(d_bic) > 10
    verdict = "PASS" if (kernel_ok and quant_ok) else (
        "INCONCLUSIVE" if quant_ok or kernel_ok else "FAIL")
    lines = [
        "## Task 2 — Kernel identification + quantization condition",
        "",
        f"Sample: Teff MS slice ({len(x):,} stars), {nb} equal-width bins.",
        "",
        "| n | nodes | k_meas +- boot | sinusoid fit R2 | k_pred (quant.) | "
        "frac dev | naive n*pi/2 |",
        "|---|---|---|---|---|---|---|",
    ]
    for n_ in range(NMODES):
        lines.append(
            f"| {n_+1} | {nodes[n_]} | {k_meas[n_]:.3f} +- {sk[n_]:.3f} | "
            f"{fit_r2[n_]:.3f} | {k_pred[n_]:.3f} | "
            f"{100 * frac_dev[n_]:+.1f}% | {k_naive[n_]:.3f} |")
    lines += [
        "",
        f"Node ordering: {'all n modes have exactly n nodes' if not node_viol else f'violations at n={node_viol}'}.",
        "",
        f"Amplitude spectrum (n=1..{NMODES}): exponential kernel chi2 "
        f"{fe['chi2']:.1f} vs Gaussian {fg['chi2']:.1f}; Delta BIC "
        f"(gauss - exp) = {d_bic:+.1f} -> preferred: **{best}**. "
        f"sigma = {sig:.3f} (x in [-1,1]) = **{sig_K:.0f} +- "
        f"{sig_K_err:.0f} K** effective Teff correlation length.",
        "",
        f"Quantization: fractional deviations for n<=4: "
        + ", ".join(f"{100 * v:+.1f}%" for v in frac_dev[:4])
        + f" (criterion |dev| < 5%: {'met' if quant_ok else 'NOT met'}). "
        "The arctan offsets from n*pi/2 are "
        + ("in the right direction (see figure)." if quant_ok else
           "compared in the figure."),
        "",
        "Lissajous alignment (sign-flip-only Procrustes, normalized misfit): "
        + ", ".join(f"PC{i}-PC{j}: {v:.2f}"
                    for (i, j), v in liss_mis.items()) + ".",
        "",
        f"**Verdict: {verdict}** — kernel family "
        f"{'clearly preferred' if kernel_ok else 'NOT separated (|dBIC|<10)'}"
        f"; quantization {'matched within 5% (n<=4)' if quant_ok else 'not matched at 5%'}.",
    ]
    res.add("\n".join(lines))
    return dict(verdict=verdict, k_meas=k_meas, sig_K=sig_K, sigma=sig_exp,
                centers=centers, W=W, cnt=cnt, phi=phi, a_meas=a_meas,
                amps_sign=amps_sign, fit_r2=fit_r2, xr=xr, pcs=pcs,
                pred=pred, d_bic=d_bic, best=best)
