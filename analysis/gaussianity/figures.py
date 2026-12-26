"""Figures for the Gaussianity sweep. PNG only (house rule).

House style: serif + mathtext.cm, sequential ramps sampled from magma_r over
0.18-0.90, no `fig_` prefix on filenames. Every panel names its own star set --
arms are never silently compared across samples.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.gaussianity.config import (ARM_LABEL, ARM_ORDER, FIG, MODS,
                                         N_DIP_PCS, REPO, SAMPLE_RUN_DIR)
from util.paths import FAME_OUT

INK, MUTED = "#374151", "#9ca3af"
ARCSINE, BANDC = "#b91c1c", "#cbd5e1"
FINAL_FIGS = (Path(FAME_OUT) / "multimodal_alignment/plots"
              / f"final_figs_{SAMPLE_RUN_DIR.name.split('cov1_')[-1]}")

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "mathtext.default": "bf",
    "figure.dpi": 140, "savefig.dpi": 140,
    "axes.grid": True, "grid.alpha": 0.20,
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})
BLOCK_COLOR = {m: c for m, c in zip(
    MODS, plt.cm.magma_r(np.linspace(0.18, 0.90, len(MODS))))}


def _pan(panels, arm, block=None, tier=None):
    for p in panels:
        if p["arm"] == arm and (block is None or p["block"] == block) \
                and (tier is None or p["tier"] == tier):
            return p
    return None


def _decorate(ax, ymin=-2.0, linthresh=2.0):
    """Arcsine reference + a SYMLOG y-axis.

    These embeddings are heavy-tailed beyond the head (excess kurtosis reaches
    +10^2), so a linear axis compresses the entire [-1.5, 0] band -- exactly
    where the arcsine signature lives -- into a few pixels. symlog is linear
    through the head and logarithmic in the tails, so both are legible on one
    panel without dropping any point.
    """
    ax.axhline(0.0, color=INK, lw=1.1, zorder=1)
    ax.axhline(-1.5, color=ARCSINE, lw=1.4, ls="--", zorder=1)
    ax.set_yscale("symlog", linthresh=linthresh, linscale=1.6)
    ax.set_ylim(ymin, max(ax.get_ylim()[1], 4.0))
    # symlog picks decade ticks and drops the whole negative head, leaving the
    # arcsine line unlabelled -- set the ticks that matter explicitly.
    hi = ax.get_ylim()[1]
    ticks = [-1.5, -1.0, 0.0, 1.0] + [t for t in (10.0, 100.0, 1000.0) if t <= hi]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


# --------------------------------------------------------------------------- #
def fig_kurtosis_by_arm(panels, out: Path) -> None:
    """(a) excess kurtosis vs PC rank, one panel per arm, six block curves."""
    arms = [a for a in ARM_ORDER if _pan(panels, a) is not None]
    fig, axes = plt.subplots(1, len(arms), figsize=(4.1 * len(arms), 4.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, arm in zip(axes, arms):
        lo_all, hi_all, rmax = [], [], 1
        for m in MODS:
            p = _pan(panels, arm, m, f"block:{m}")
            if p is None:
                continue
            c = p["curves"]
            ax.plot(c["rank"], c["kurt"], "-", lw=1.6, color=BLOCK_COLOR[m],
                    label=f"{m} (n={p['n']:,})")
            lo_all.append(np.min(c["null_lo"]))
            hi_all.append(np.max(c["null_hi"]))
            rmax = max(rmax, max(c["rank"]))
        if lo_all:
            ax.axhspan(min(lo_all), max(hi_all), color=BANDC, alpha=0.85,
                       zorder=0, lw=0)
        ax.set_xscale("log")
        ax.set_xlim(1, rmax)
        ax.set_xlabel("PC rank")
        ax.set_title(ARM_LABEL[arm], fontsize=10.5)
        ax.legend(frameon=False, fontsize=7.4, loc="lower right")
        _decorate(ax)
    axes[0].set_ylabel("excess kurtosis")
    fig.suptitle("Marginal shape along principal directions — per-survey tokens, "
                 "per-survey clean-MS sets", y=1.005, fontsize=12.5)
    fig.text(0.5, -0.055,
             "Shaded: 5–95 % moment-matched Gaussian null (PCA refit per draw), "
             "envelope over the six blocks.  Dashed red: −1.5, the excess "
             "kurtosis of the arcsine law — the pure 1-D UNIFORM-coordinate "
             "limit, not an expectation for a mixed or 2-D manifold.  Each "
             "block uses its own clean-MS star set (n in the legend); curves "
             "within a panel are therefore not on a common sample.",
             ha="center", va="top", fontsize=8.2, color=INK, wrap=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_head_overlay(panels, out: Path, tier: str) -> None:
    """(b) cross-arm overlay of the top-16-PC head, ONE common star set."""
    blocks = sorted({p["block"] for p in panels if p["tier"] == tier})
    if not blocks:
        return
    fig, axes = plt.subplots(1, len(blocks), figsize=(4.6 * len(blocks), 4.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    arms = [a for a in ARM_ORDER]
    cols = plt.cm.magma_r(np.linspace(0.18, 0.90, len(arms)))
    n_seen = set()
    for ax, blk in zip(axes, blocks):
        for arm, c in zip(arms, cols):
            p = _pan(panels, arm, blk, tier)
            if p is None:
                continue
            cu = p["curves"]
            k = min(N_DIP_PCS, len(cu["rank"]))
            ax.plot(cu["rank"][:k], cu["kurt"][:k], "-o", ms=3.6, lw=1.7,
                    color=c, label=f"{ARM_LABEL[arm]}  (d={p['d']})")
            n_seen.add(p["n"])
            if arm == "shared_smooth":
                ax.fill_between(cu["rank"][:k], cu["null_lo"][:k],
                                cu["null_hi"][:k], color=BANDC, alpha=0.9,
                                zorder=0, lw=0)
        ax.set_xlabel("PC rank")
        ax.set_title(blk, fontsize=11)
        _decorate(ax)
    axes[0].set_ylabel("excess kurtosis")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, fontsize=8.6, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.13))
    n = "/".join(f"{v:,}" for v in sorted(n_seen))
    fig.suptitle(f"Top-16-PC head, all arms on ONE star set (tier `{tier}`, "
                 f"n = {n})", y=1.005, fontsize=12.5)
    fig.text(0.5, -0.26,
             "Shaded: 5–95 % Gaussian null for the with-$\\mathcal{L}_{\\rm smooth}$ "
             "shared arm (the null depends on n and on the covariance spectrum, "
             "so it differs slightly per arm; see summary.csv for each).  "
             "Dashed red: the arcsine value −1.5 (pure 1-D uniform limit).  "
             "Widths differ across arms (64-d shared / 192-d residual / 256-d "
             "vanilla), so a fixed rank is a different fraction of each space.",
             ha="center", va="top", fontsize=8.2, color=INK, wrap=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_control(panels, out: Path) -> None:
    """(c) the positive-control panel: kurtosis curves + PC1-4 marginals."""
    specs = [("control_fourier", "uniform",
              "Fourier manifold,\nUNIFORM coordinate"),
             ("control_fourier", "measured",
              "Fourier manifold,\nMEASURED Teff density"),
             ("control_gaussian", "iid", "isotropic Gaussian\n(negative control)"),
             ("shared_smooth", "pooled", None)]
    got = [(a, b, t) for a, b, t in specs if _pan(panels, a, b) is not None]
    fig, axes = plt.subplots(2, len(got), figsize=(3.7 * len(got), 7.0))
    axes = np.atleast_2d(axes.reshape(2, -1))
    mcol = plt.cm.magma_r(np.linspace(0.18, 0.90, 4))
    for k, (arm, blk, title) in enumerate(got):
        p = _pan(panels, arm, blk)
        c = p["curves"]
        ax = axes[0, k]
        ax.fill_between(c["rank"], c["null_lo"], c["null_hi"], color=BANDC,
                        alpha=0.9, zorder=0, lw=0)
        ax.plot(c["rank"], c["kurt"], "-", lw=1.8, color="#2b2b2b")
        ax.set_xscale("log")
        ax.set_xlim(1, max(c["rank"]))
        ax.set_xlabel("PC rank")
        ax.set_title((title or f"{ARM_LABEL[arm]}\n({blk})")
                     + f"\nn={p['n']:,}  →  {p['verdict']}", fontsize=9.6)
        _decorate(ax)
        if k == 0:
            ax.set_ylabel("excess kurtosis")
        ax = axes[1, k]
        e = np.array(p["hist_edges"])
        ctr = 0.5 * (e[1:] + e[:-1])
        for i, h in enumerate(p["hist"]):
            ax.plot(ctr, h, "-", lw=1.6, color=mcol[i],
                    label=f"PC{i+1}  $\\gamma_2$={p['kurt_head'][i]:+.2f}")
        ax.plot(ctr, np.exp(-ctr ** 2 / 2) / np.sqrt(2 * np.pi), ":", lw=1.6,
                color=INK, label="$\\mathcal{N}(0,1)$")
        ax.set_xlabel("standardised projection")
        ax.legend(frameon=False, fontsize=7.6)
        if k == 0:
            ax.set_ylabel("density")
    fig.suptitle("Positive control — a synthetic pure-Fourier manifold through "
                 "the identical pipeline", y=1.002, fontsize=12.5)
    fig.text(0.5, -0.035,
             "Top row: excess kurtosis vs PC rank, 5–95 % Gaussian null shaded, "
             "arcsine reference dashed.  Bottom row: the PC1–4 marginals the "
             "kurtosis summarises — the arcsine law's horns are visible "
             "directly.  The UNIFORM control is the pipeline gate; the MEASURED "
             "control is the honest expectation for our Teff density and shows "
             "how far above −1.5 a perfect Fourier manifold would land here.",
             ha="center", va="top", fontsize=8.2, color=INK, wrap=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_grid(panels, out: Path) -> None:
    """Supplementary: the full arm x block grid, unclipped vs clipped."""
    arms = [a for a in ARM_ORDER if _pan(panels, a) is not None]
    fig, axes = plt.subplots(len(arms), len(MODS),
                             figsize=(2.5 * len(MODS), 2.3 * len(arms)),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, arm in enumerate(arms):
        for j, m in enumerate(MODS):
            ax = axes[i, j]
            p = _pan(panels, arm, m, f"block:{m}")
            if p is None:
                ax.text(0.5, 0.5, "n < min", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color=MUTED)
                ax.set_xscale("log")
                continue
            c = p["curves"]
            ax.fill_between(c["rank"], c["null_lo"], c["null_hi"], color=BANDC,
                            alpha=0.9, zorder=0, lw=0)
            ax.plot(c["rank"], c["kurt"], "-", lw=1.4, color="#2b2b2b",
                    label="raw")
            ax.plot(c["rank"], c["kurt_clipped"], "-", lw=1.2, color="#0e9f6e",
                    label=f"clipped $\\pm6\\sigma$")
            ax.set_xscale("log")
            ax.set_xlim(1, max(c["rank"]))
            _decorate(ax)
            ax.set_title(f"{m}  n={p['n']:,}\n{p['verdict']}", fontsize=7.6)
            ax.tick_params(labelsize=7)
            if i == len(arms) - 1:
                ax.set_xlabel("PC rank", fontsize=8)
            if j == 0:
                ax.set_ylabel(ARM_LABEL[arm].split("—")[0].strip(), fontsize=8)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=6.6, loc="lower right")
    fig.suptitle("Excess kurtosis vs PC rank — every arm x block, unclipped "
                 "(black) and clipped at $\\pm6\\sigma$ (green)",
                 y=1.003, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_marginals(panels, out: Path) -> None:
    """Supplementary: PC1-4 marginals of the shared arms, all six blocks."""
    arms = ["shared_smooth", "shared_nosmooth", "vanilla_vicreg",
            "residual_smooth"]
    arms = [a for a in arms if _pan(panels, a) is not None]
    fig, axes = plt.subplots(len(arms), len(MODS),
                             figsize=(2.5 * len(MODS), 2.3 * len(arms)),
                             sharex=True)
    axes = np.atleast_2d(axes)
    mcol = plt.cm.magma_r(np.linspace(0.18, 0.90, 4))
    for i, arm in enumerate(arms):
        for j, m in enumerate(MODS):
            ax = axes[i, j]
            p = _pan(panels, arm, m, f"block:{m}")
            if p is None:
                ax.axis("off")
                continue
            e = np.array(p["hist_edges"])
            ctr = 0.5 * (e[1:] + e[:-1])
            for q, h in enumerate(p["hist"]):
                ax.plot(ctr, h, "-", lw=1.3, color=mcol[q], label=f"PC{q+1}")
            ax.plot(ctr, np.exp(-ctr ** 2 / 2) / np.sqrt(2 * np.pi), ":",
                    lw=1.3, color=INK, label="$\\mathcal{N}(0,1)$")
            ax.set_title(f"{m}  n={p['n']:,}", fontsize=7.6)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(ARM_LABEL[arm].split("—")[0].strip(), fontsize=8)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=6.4)
    fig.suptitle("PC1–4 marginals of the standardised projections "
                 "(per-survey clean-MS sets)", y=1.003, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def make_all(df, panels, S) -> list[Path]:
    FIG.mkdir(parents=True, exist_ok=True)
    made = []
    jobs = [("gaussianity_kurtosis_by_arm.png", lambda o: fig_kurtosis_by_arm(panels, o)),
            ("gaussianity_head_overlay.png", lambda o: fig_head_overlay(panels, o, "cross")),
            ("gaussianity_positive_control.png", lambda o: fig_control(panels, o)),
            ("gaussianity_kurtosis_grid.png", lambda o: fig_grid(panels, o)),
            ("gaussianity_marginals.png", lambda o: fig_marginals(panels, o))]
    for name, fn in jobs:
        p = FIG / name
        try:
            fn(p)
        except Exception as e:                       # a figure must never kill the run
            print(f"  [fig] {name} FAILED: {type(e).__name__}: {e}")
            continue
        if p.exists():
            made.append(p)
            print(f"  [fig] {p}")
    if FINAL_FIGS.is_dir():
        for p in made:
            shutil.copy2(p, FINAL_FIGS / p.name)
        print(f"  [fig] staged {len(made)} to {FINAL_FIGS}")
    else:
        print(f"  [fig] {FINAL_FIGS} absent -- not staged")
    return made
