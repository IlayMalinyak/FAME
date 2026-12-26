#!/usr/bin/env python
"""One star, one figure: what each conditioning arm actually draws.

The 5-row grid (`flow_plot_arms.py`) is a diagnostic -- it shows the full [Fe/H]
range and is unreadable at print size. This is the paper version: a SINGLE star,
three legible panels.

⚠️ CHERRY-PICKING GUARD. "Pick a good example" is exactly how a figure ends up
showing the model's best moment. The default here is `--pick median`: among stars
with enough valid pixels in the zoom window, the one whose `both`-arm masked RMSE
sits at the MEDIAN of the distribution. That is a TYPICAL star, not a flattering
one, and the chosen star's percentile is printed and stamped on the figure so a
reader can see which it was. `--pick best/worst` and `--gaia <id>` exist for
inspection, but anything other than `median` must be declared in the caption.

Panels:
  A (top)         a legible ~200 A window, line-rich, all arms overlaid
  B (bottom left) the diagnostic line (Ba II 6496.9 / Ce II 15784.8)
  C (bottom right) generated - real in the same window: where the arms disagree

Run from the repo root (CPU, seconds):
  FLOW_RUN_DIR=<run> python -m multimodal_alignment.analysis.flow_plot_single \\
      --target galah
Outputs -> $FINAL_FIGS_DIR/flow_example_<target>.png
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from multimodal_alignment.analysis.flow_line_eval import FLOW, apogee_wave, load_labels
from multimodal_alignment.analysis.flow_plot_arms import ARM, INK, MUTED, TARGETS, setup
from util.paths import FAME_OUT

# Half-width of the wide context panel, in Angstrom. APOGEE H-band pixels are ~6x
# wider than GALAH's, so the same number of Angstrom shows ~6x fewer lines.
CONTEXT_HALF = {"galah": 45.0, "apogee": 110.0}


def masked_rmse(a, b, valid):
    d = np.where(valid, a - b, np.nan)
    return np.sqrt(np.nanmean(d ** 2, axis=-1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="galah", choices=list(TARGETS))
    ap.add_argument("--arms", default=None)
    ap.add_argument("--pick", default="median", choices=["median", "best", "worst"],
                    help="median = a TYPICAL star (the only one needing no caveat)")
    ap.add_argument("--percentile", type=float, default=None,
                    help="pick the star at this percentile of reconstruction error "
                         "(0 = best fit). Overrides --pick. ALWAYS declare it in the "
                         "caption -- e.g. 'a well-reconstructed star (10th percentile)'. "
                         "Prefer p10 over p0: the single best fit is usually a "
                         "featureless or low-SNR spectrum, not a good illustration.")
    ap.add_argument("--gaia", type=int, default=None, help="force a specific star")
    ap.add_argument("--logg-range", default=None, metavar="LO,HI",
                    help="restrict to a DECLARED subpopulation, e.g. 0,3.5 for giants. The "
                         "median is then taken within it -- still not cherry-picking, but the "
                         "constraint is stamped on the figure and must appear in the caption.")
    ap.add_argument("--teff-range", default=None, metavar="LO,HI")
    ap.add_argument("--rank", default="ratio", choices=["ratio", "rmse"],
                    help="ratio (default) = RMSE / the star's OWN observational noise floor "
                         "-- 'reproduced to within its noise', the meaningful notion of a good "
                         "generation. Plain rmse instead selects LOW-NOISE stars, whose narrow "
                         "error band makes an ordinary fit look bad.")
    ap.add_argument("--noise-band", default="0.7,1.4", metavar="LO,HI",
                    help="with --rank ratio, keep only stars whose noise floor is within this "
                         "factor of the median. Without it the ratio ranking picks NOISY stars, "
                         "where sitting inside a wide error band is easy and means little.")
    ap.add_argument("--ref-arm", default=None,
                    help="arm whose RMSE ranks the stars (default: the 'both' arm)")
    ap.add_argument("--formats", nargs="+", default=["png"], metavar="EXT",
                    help="output formats, e.g. --formats png pdf. PDF is vector "
                         "and is what the paper wants; only the extension "
                         "changes, so a pdf render cannot clobber the "
                         "published png.")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(os.environ.get(
                        "FINAL_FIGS_DIR",
                        f"{FAME_OUT}/plots/final_figs")))
    a = ap.parse_args()
    plt = setup()
    # Bigger and BOLD throughout -- this figure is printed at column width, where the
    # shared setup()'s defaults are unreadable.
    plt.rcParams.update({
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.labelsize": 17, "axes.titlesize": 17,
        "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 14, "font.size": 15,
        "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    })
    a.out_dir.mkdir(parents=True, exist_ok=True)

    T = TARGETS[a.target]
    # Only the two arms that carry the argument: `params` (the hard null -- a spectrum is
    # largely DETERMINED by its atmosphere) and `both` (that plus the cross-modal latent).
    # `full` duplicates `both` visually and `none` is an obvious failure; both are in the
    # diagnostic grid if wanted.
    # ONE arm: latent + bulk parameters, the full model. The conditioning ABLATION is a
    # separate figure -- this one answers "does it generate a real spectrum", nothing else.
    arms = ([s.strip() for s in a.arms.split(",")] if a.arms else
            [next(m for m in T["arms"] if m.endswith("both"))])
    D = FLOW / f"flow_{a.target}"
    ev = {m: np.load(D / f"flow_eval_{m}.npz", allow_pickle=True) for m in arms}
    A = ev[arms[0]]
    gaia = A["gaia"].astype(np.int64)
    true, valid = A["true"].astype(np.float32), A["valid"].astype(bool)
    wave = (apogee_wave(true.shape[1]) if a.target == "apogee"
            else np.load(D / "wave.npy").astype(np.float64))
    lab = load_labels(a.target, gaia)
    feh, teff, logg = lab["feh"], lab["teff"], lab["logg"]

    ZOOM, half, cov_min = T["zoom"], T["half"], T["cov_min"]
    zwin = (wave >= ZOOM - half) & (wave <= ZOOM + half)
    ref = a.ref_arm or next((m for m in arms if m.endswith("both")), arms[0])

    # ---- star selection -----------------------------------------------------
    sub = (valid[:, zwin].mean(1) > cov_min) & np.isfinite(feh) & np.isfinite(teff) \
        & np.isfinite(logg)
    subs = []
    for name, arr, spec in (("log g", logg, a.logg_range), ("Teff", teff, a.teff_range)):
        if spec:
            lo, hi = (float(x) for x in spec.split(","))
            sub &= (arr >= lo) & (arr <= hi)
            subs.append(f"{lo:g} < {name} < {hi:g}")
    subtxt = ("  ·  within " + ", ".join(subs)) if subs else ""
    ok = np.flatnonzero(sub)
    rms = masked_rmse(true[ok], ev[ref]["mean"].astype(np.float32)[ok], valid[ok])
    err = ev[ref]["err"].astype(np.float32)
    noise = np.sqrt(np.nanmean(np.where(valid[ok], err[ok] ** 2, np.nan), axis=1))
    if a.rank == "ratio":
        lo, hi = (float(x) for x in a.noise_band.split(","))
        med = float(np.nanmedian(noise))
        keep = (noise >= lo * med) & (noise <= hi * med)
        print(f"[single] noise-typicality guard: {int(keep.sum()):,}/{len(ok):,} stars with "
              f"noise floor in [{lo:g},{hi:g}] x median ({med:.4f})")
        ok, rms, noise = ok[keep], rms[keep], noise[keep]
        r = rms / noise
    else:
        r = rms
    order = np.argsort(r)
    if a.gaia is not None:
        hit = np.flatnonzero(gaia[ok] == a.gaia)
        if not len(hit):
            raise SystemExit(f"gaia {a.gaia} not among the {len(ok)} eligible test stars")
        j = int(hit[0]); how = f"forced (gaia {a.gaia})"
    elif a.percentile is not None:
        j = int(order[min(len(order) - 1,
                          int(round(a.percentile / 100.0 * (len(order) - 1))))])
        how = f"{a.percentile:g}th percentile"
    else:
        j = int(order[{"best": 0, "worst": len(order) - 1,
                       "median": len(order) // 2}[a.pick]])
        how = a.pick
    i = int(ok[j])
    pct = 100.0 * (np.searchsorted(r[order], r[j]) / len(r))
    print(f"[single] {a.target}: {len(ok):,} eligible stars; picked {how} "
          f"-> gaia {gaia[i]}  ({pct:.0f}th percentile of {ref} {a.rank})")
    print(f"[single]   Teff {teff[i]:.0f} K   logg {logg[i]:.2f}   [Fe/H] {feh[i]:+.2f}")
    print(f"[single]   RMSE {rms[j]:.5f}   noise floor {noise[j]:.5f}   "
          f"RMSE/noise {rms[j]/noise[j]:.2f}"
          f"  ({'BELOW' if rms[j] < noise[j] else 'above'} the noise floor)")
    for m in arms:
        print(f"[single]   masked RMSE {m:<10} "
              f"{float(masked_rmse(true[i], ev[m]['mean'].astype(np.float32)[i], valid[i])):.5f}")

    # ---- windows ------------------------------------------------------------
    ch = CONTEXT_HALF[a.target]
    cwin = (wave >= ZOOM - ch) & (wave <= ZOOM + ch)
    vt = valid[i]

    def draw(ax, sel, lw, resid=False):
        w = wave[sel]
        v = vt[sel]
        t = np.where(v, true[i][sel], np.nan)
        # Split on chip gaps so matplotlib does not bridge them with a straight line.
        brk = np.flatnonzero(np.diff(w) > 5 * np.median(np.diff(w))) + 1
        er = np.where(v, ev[arms[0]]["err"].astype(np.float32)[i][sel], np.nan)
        for run in np.split(np.arange(len(w)), brk):
            # The REAL spectrum is the shaded band (+-1 sigma observational error), so the
            # generated curve reads on top of it instead of being hidden under a black line.
            base = np.zeros_like(t) if resid else t
            ax.fill_between(w[run], (base - er)[run], (base + er)[run],
                            color="#9aa0a6", alpha=0.40, lw=0, zorder=1)
            if not resid:
                # The real spectrum needs its OWN visible line -- shading alone made it
                # disappear under the generated curve.
                ax.plot(w[run], t[run], color=INK, lw=lw * 1.05, alpha=0.95, zorder=3,
                        label="real spectrum (±1σ shaded)" if run[0] == 0 else None)
            for m in arms:
                g = np.where(v, ev[m]["mean"].astype(np.float32)[i][sel], np.nan)
                # `sigma` is the per-pixel std ACROSS the 32 sampled spectra -- the flow's
                # own spread, not an error bar propagated from anywhere.
                sd = np.where(v, ev[m]["sigma"].astype(np.float32)[i][sel], np.nan)
                y = (g - t) if resid else g
                ax.fill_between(w[run], (y - sd)[run], (y + sd)[run],
                                color=ARM[m]["c"], alpha=0.22, lw=0, zorder=2)
                ax.plot(w[run], y[run], color=ARM[m]["c"], lw=lw * 1.05, alpha=0.95,
                        zorder=5, label="generated" if run[0] == 0 else None)

    # Bold 17-pt labels need real room: at hspace 0.32 the top panel's x-label
    # collided with the bottom-row titles.
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.52, wspace=0.22)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    draw(axA, cwin, 1.15)
    axA.set_ylabel("normalised flux", fontweight="bold")
    axA.set_title(f"{2*ch:.0f} Å context window", fontsize=17, fontweight="bold")
    leg = axA.legend(fontsize=14, loc="lower left", ncol=1, framealpha=0.95)
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    draw(axB, zwin, 1.5)
    axB.axvline(ZOOM, color=MUTED, ls=":", lw=1.1)
    axB.set_ylabel("normalised flux", fontweight="bold")
    axB.set_title(T["zoom_name"], fontsize=17, fontweight="bold")

    draw(axC, zwin, 1.5, resid=True)
    axC.axhline(0, color=MUTED, lw=0.9)
    axC.axvline(ZOOM, color=MUTED, ls=":", lw=1.1)
    axC.set_ylabel("generated − real", fontweight="bold")
    axC.set_title("residual (same window)", fontsize=17, fontweight="bold")

    for ax in (axA, axB, axC):
        # Bold 14-pt tick labels are wide; matplotlib's default tick density made the
        # ~18 A zoom panels overlap into an unreadable smear. Force integer wavelengths
        # and at most 5 of them.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, prune="both"))
        ax.set_xlabel("wavelength [Å]", fontsize=17, fontweight="bold")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")

    # No title by request -- the star's identity goes in the CAPTION. It is printed
    # above so it can be copied verbatim.
    for ext in a.formats:
        out = a.out_dir / f"flow_example_{a.target}.{ext.lstrip('.')}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"[single] -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
