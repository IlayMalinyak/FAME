#!/usr/bin/env python3
"""Paper figure: L_smooth frozen-probe learning curves, one figure per view.

Two curves per panel -- with / without L_smooth -- and the gap between them
shaded, so the "gap widens as labels get scarce" reading is immediate without a
second delta row.

⚠️ THE SEED-DRIFT BAND AND THE CATALOG REFERENCE HAVE BEEN REMOVED FROM THE
FIGURE. The error bars that remain are PROBE noise -- the spread over the 10
random training subsamples at each n -- and quantify readout variance, NOT
encoder variance. Nothing on the figure now bounds initialisation noise, so the
caption has to carry these, all measured and all still true:

  * feh   -- a second L_smooth-ON encoder (seed 2) lands at 0.276 against this
             one's 0.462 and the ablation's 0.237, so ~83% of that panel's
             apparent gap is initialisation drift, NOT L_smooth. It reads as a
             large effect and is noise.
  * age at low n -- the seed-2 encoder BEATS this one by 0.086 R2 at n=200 on
             the full latent. Do not quote the low-n end.
  * teff, logg -- these are the coordinates the smoothness graph is built in
             (`smoothness_ref_labels = ['teff','logg']`). L_smooth explicitly
             pulls (teff,logg)-neighbours together, which makes z_star a smooth
             function of them and hence linearly decodable. A control win here
             is PARTLY BY CONSTRUCTION and belongs in the figure as a positive
             control, not as evidence.

The Teff/logg panels were also once tagged "graph coord." in the corner; that tag
is gone too. A reader taking the bottom row at face value will read a tautology
(Teff, log g -- the smoothness graph coordinates) and a noise fluctuation
([Fe/H]) as three independent confirmations. Nothing on the figure prevents that
any more.

The catalog-parameter reference (teff/logg/feh/plx/RUWE/kmag_abs) is still
computed and sits in learning_curve_summary.csv as `catalog6`; it is simply not
drawn. It is far below every latent curve (age 0.227, activity 0.114, vsini 0.195
at high n), which is the answer to "could you just use the catalog values?".

Label-efficiency multipliers ("~5x labels", "never matches") likewise live in the
summary CSV and in docs/lsmooth_ablation_diagnostics.md.

Usage
-----
    python analysis/plot_lsmooth_probe_panels.py               # both views
    python analysis/plot_lsmooth_probe_panels.py --view shared64
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STEM = "align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60"
RUN = REPO / "multimodal_alignment" / "logs" / f"{STEM}_s1"
FINAL = REPO / "multimodal_alignment" / "plots" / "final_figs_galahabund_keplernewprot_pat60_s1"

CMAP = plt.get_cmap("magma_r")
C_ON, C_OFF = CMAP(0.90), CMAP(0.48)
L_ON = r"FAME with $\mathcal{L}_{\rm smooth}$"
L_OFF = r"FAME w/o $\mathcal{L}_{\rm smooth}$"

# Reference levels, drawn deliberately subordinate -- thin, neutral, no markers --
# so they read as a floor the two encoder curves sit above, not as competitors.
# zi_pca now covers EVERY target: it used to come from per-task raw-token caches
# that existed only for age/activity/vsini, which left Teff/log g/[Fe/H] blank by
# construction. It is now one cache over the probe's own stars
# (`probe_raw_tokens.npz`, analysis/dump_probe_zi_tokens.py), so every panel's
# baseline has the same provenance.
# sup_embed is still age/activity/vsini only -- no supervised model was trained
# for the catalog parameters, and one would be near-tautological (they are
# DERIVED from the same spectra it would train on).
C_ZI, C_CAT = "#4c6b76", "#9aa3a8"
L_ZI = "pre-alignment $z_i$"
L_CAT = "catalog params"

# End-to-end SUPERVISED baseline: raw data -> label, no pretraining, no
# alignment. ONE model per label (age/activity/vsini), frozen, then probed by
# the SAME ridge sweep on the SAME folds. Drawn as a dotted reference, not a
# competitor, because of the two asymmetries the caption must carry:
#   * ITS LABEL BUDGET IS NOT THE X-AXIS. The representation is fit once on
#     100,000 labels; only the linear readout varies with n_train. It is an
#     upper reference for "a representation built directly for this task", NOT
#     a like-for-like label-efficiency curve.
#   * GAIA COVERAGE IS NOT MATCHED -- 4.1% here against 92.9% for the pipeline
#     the aligned encoders saw. That makes it a ONE-SIDED test: a supervised
#     WIN is safe, a supervised LOSS is confounded.
C_SUP = "#8c5a86"
L_SUP = "supervised (100k labels)"

# END-TO-END SUPERVISED, DESIGN B (`--show-sup-e2e`, column `sup_e2e` via
# analysis/merge_sup_le_into_summary.py). This is the arm `sup_embed` above
# could not be: the model is RETRAINED at every n on EXACTLY the stars the
# probe fits its ridge on, so its total label consumption is n and it finally
# obeys the x-axis it is drawn against. Same draws as the encoders => the
# comparison is PAIRED.
#
# It is a COMPETITOR, not a floor, so it is bounded on both sides of the
# y-limits and gets error bars. Two asymmetries still travel with it:
#   * GAIA IS NOT INPUT-MATCHED (4.2% of these train stars against 92.9% for
#     the pipeline the encoders saw). ONE-SIDED: a supervised WIN is safe, a
#     supervised LOSS is confounded.
#   * IT PAYS FOR EARLY STOPPING AND THE RIDGE DOES NOT -- ~25% of each n goes
#     to val+cal, while `ridge_loocv` selects alpha by LOO inside all n rows.
#     Honest (a deep model must pay for it); say so, do not "fix" it.
# 🚨 DRAW THIS FROM n=1000. Below that BOTH arms are defective in OPPOSITE
# directions -- the supervised val fold is 17/34/85 stars so its early stopping
# selects on noise, and the 1536-d ridge is under-determined under n=512 -- and
# the net bias flatters the encoders. --min-n 1000 is not cosmetic here.
C_SUPE2E = "#6d3f66"
L_SUPE2E = "supervised end-to-end"

# VANILLA VICReg -- the ARCHITECTURAL control (`--show-vicreg`).
# Same VICReg objective, same six frozen encoders, same data, same optimizer;
# what is REMOVED is the architecture: no shared/residual split (d_shared 256,
# d_res 0), no residual label supervision, no masked recon, no L_smooth. With
# the `w/o L_smooth` arm already on the figure the three curves form a ladder
# that isolates one factor per rung:
#     pre-alignment z_i  ->  no alignment at all
#     vanilla VICReg     ->  + alignment, single unfactorized latent
#     w/o L_smooth       ->  + shared/residual factorization
#     with L_smooth      ->  + graph smoothness
#
# 🛑 naive JEPA is DELIBERATELY NOT DRAWN HERE. It changes the OBJECTIVE, not
# the architecture, so putting it on this figure mixes the two claims -- and it
# is at parity-or-better with the adopted encoder on these very panels
# (see the naive_ssl_baselines memory). The objective comparison is a separate
# figure with its own controls, not a fourth line on this one.
C_VIC = CMAP(0.18)
L_VIC = "vanilla VICReg"

# House style, matching analysis/umap_test_diagnostics.py and the rest of the
# final_figs set so this drops into the paper beside them.
INK = "#16262e"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "mathtext.default": "bf",
    "font.size": 17, "font.weight": "bold",
    "axes.titlesize": 19, "axes.titleweight": "bold",
    "axes.labelsize": 18, "axes.labelweight": "bold",
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 16,
    "axes.linewidth": 1.6,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})

# row 1 = held-out science targets (never supervised, no aux route)
# row 2 = physical parameters; the first two are the graph coordinates
PANELS = [
    ("age", r"age   (log$_{10}$ Gyr)", ""),
    ("activity", r"activity   ($\log R'_{\rm HK}$)", ""),
    ("vsini", r"$\mathit{v}\,\sin\,\mathit{i}$   (log$_{10}$)", ""),
    ("teff", r"$T_{\rm eff}$", "graph coord."),
    ("logg", r"$\log g$", "graph coord."),
    ("feh", r"[Fe/H]", "within seed noise"),
]

# Which views show the reference curves. The shared-only panel shows the two
# encoder curves ALONE: a 64-d encoder view against a reference built from a
# 5,907-d feature block invites the reading that the baseline simply had more to
# work with, even though the probe now slices it to the matching 64 components.
# The full-latent figure is where the ladder belongs.
BASELINE_VIEWS = {"shared+resid256", "full_latent1536"}

VIEW_TITLE = {
    "shared64": "linear probe - shared latent",
    "shared+resid256": "linear probe - shared + residual",
    "resid192": "linear probe - residual",
    "full_latent1536": "linear probe - full latent",
}



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(RUN / "lsmooth_probe" / "learning_curve_summary.csv"))
    ap.add_argument("--view", default=None, help="default: render every view")
    ap.add_argument("--outdir", default=str(RUN / "lsmooth_probe"))
    ap.add_argument("--final-dir", default=str(FINAL),
                    help="second copy destination. Defaults to the published s1 "
                         "final_figs dir, which is what the paper figure wants; "
                         "point it elsewhere when rendering a NON-s1 arm, or the "
                         "arm's render silently overwrites the published one "
                         "(the filename carries no arm identity).")
    ap.add_argument("--show-sup", action="store_true",
                    help="draw the end-to-end supervised reference. OFF by "
                         "default: it exists only for age/activity/vsini, and "
                         "with the native modality present those labels are "
                         "SELF-MEASURED (activity IS a LAMOST Ca II H&K "
                         "measurement; vsini comes from APOGEE/GALAH), so on "
                         "this figure the curve reads as a cross-modal result "
                         "that was never run. Gaia coverage is unmatched too "
                         "(4.1% vs 92.9%). Numbers stay in "
                         "learning_curve_summary.csv as `sup_embed`.")
    ap.add_argument("--show-vicreg", action="store_true",
                    help="draw the vanilla-VICReg architectural control. "
                         "Requires a summary that HAS a `naive_vicreg` column "
                         "-- i.e. the merged probe_naive_vs_adopted shards "
                         "(analysis/merge_probe_shards.py), not the original "
                         "lsmooth_probe_fulllatent csv, which never saw that "
                         "encoder. OFF by default so the published figure "
                         "regenerates unchanged.")
    ap.add_argument("--show-sup-e2e", action="store_true",
                    help="draw the Design-B end-to-end supervised arm. Requires "
                         "a summary that HAS a `sup_e2e` column -- i.e. one run "
                         "through analysis/merge_sup_le_into_summary.py. Unlike "
                         "`--show-sup` this arm's label budget IS the x-axis. "
                         "Pair it with --min-n 1000; see the C_SUPE2E block.")
    ap.add_argument("--hide-zi", action="store_true",
                    help="suppress the pre-alignment z_i reference floor. Use "
                         "with --show-sup-e2e (and WITHOUT --show-vicreg) for "
                         "the stripped two-model figure: the two FAME arms "
                         "against the end-to-end supervised competitor, no "
                         "ladder rungs. Gets its own `_nozi` stem so it cannot "
                         "overwrite the four-rung ladder.")
    ap.add_argument("--min-n", type=int, default=0,
                    help="drop n_train below this. The published L_smooth "
                         "figure's source csv started at 1000; the merged "
                         "probe_naive_vs_adopted csv carries the full 50-100k "
                         "grid, where the ridge is badly under-determined "
                         "(zi_pca hits -438 on [Fe/H] at n=500) and one panel "
                         "of blow-up compresses every real curve into a line. "
                         "Pass 1000 to reproduce the published framing.")
    ap.add_argument("--no-suptitle", action="store_true",
                    help="omit the embedded figure title. The paper supplies it "
                         "in the LaTeX caption, so on the page it is duplicated "
                         "chrome; the standalone render keeps it by default so "
                         "the published PNGs regenerate unchanged.")
    ap.add_argument("--split-rows", action="store_true",
                    help="render the two PANELS rows as two separate figures "
                         "instead of one 2x3 grid: `_science` (age, activity, "
                         "v sin i) and `_params` (Teff, log g, [Fe/H]). Each "
                         "carries its own legend and x-axis labels, and lands "
                         "on its own filename, so the combined figure is left "
                         "in place.")
    ap.add_argument("--formats", nargs="+", default=["png"], metavar="EXT",
                    help="output formats, e.g. --formats png pdf. PDF is vector "
                         "and is what the paper wants. Only the extension "
                         "changes, so a pdf render cannot clobber the published "
                         "png -- but a titled and an untitled render of the "
                         "SAME format still land on the same path.")
    args = ap.parse_args()

    d = pd.read_csv(args.summary)
    if args.min_n:
        d = d[d.n_train >= args.min_n]
    views = [args.view] if args.view else ["shared64", "shared+resid256"]
    _groups = ([("_science", PANELS[:3]), ("_params", PANELS[3:])]
               if args.split_rows else [("", PANELS)])

    for view in views:
        dv = d[d.view == view]
        # --split-rows renders each PANELS row as its own figure: row 1 is
        # the held-out science targets, row 2 the physical parameters, so
        # each half stands alone with its own legend and x-axis. The suffix
        # names the CONTENT, not the row index, and the un-split render
        # keeps the bare name so the published figure is untouched.
        for _suffix, _panels in _groups:
            _nrow = (len(_panels) + 2) // 3
            fig, axes = plt.subplots(_nrow, 3, sharex=False, squeeze=False,
                                     figsize=(15.5, 9.0 if _nrow == 2 else 5.2))

            for ax, (t, title, _caveat) in zip(axes.ravel(), _panels):
                s = dv[dv.target == t].sort_values("n_train")
                if not len(s):
                    ax.set_visible(False)
                    continue
                n = s.n_train.to_numpy()
                on, off = s.control.to_numpy(), s.ablation.to_numpy()

                if view in BASELINE_VIEWS:
                    # tolerate the pre-dimension-match column name: for this view the
                    # old fixed-256 values ARE the matched ones (256 of 256)
                    zi = s.zi_pca if "zi_pca" in s else s.get("zi_pca256")
                    if args.hide_zi:
                        zi = None
                    if zi is not None and zi.notna().any():
                        ax.plot(n, zi, "--", color=C_ZI, lw=1.8, zorder=3, label=L_ZI)
                    sup = s.get("sup_embed")
                    if args.show_sup and sup is not None and sup.notna().any():
                        ax.plot(n, sup, ":", color=C_SUP, lw=2.0, zorder=4,
                                label=L_SUP)

                # Drawn BEFORE the two factorized arms and one zorder below them:
                # it is the control the argument is made against, not a co-headline.
                vic = s.get("naive_vicreg")
                if args.show_vicreg and vic is not None and vic.notna().any():
                    ax.errorbar(n, vic, yerr=s.get("naive_vicreg_sd"), fmt="s-",
                                color=C_VIC, lw=2.1, ms=5, capsize=2,
                                elinewidth=1.0, zorder=4, label=L_VIC)

                # Same zorder band as the encoder arms -- it is a competitor, not a
                # reference floor -- but dashed, so a reader can still tell at a
                # glance which curves share the frozen-encoder+ridge protocol and
                # which one is a different model class entirely.
                se = s.get("sup_e2e")
                if args.show_sup_e2e and se is not None and se.notna().any():
                    ax.errorbar(n, se, yerr=s.get("sup_e2e_sd"), fmt="D--",
                                color=C_SUPE2E, lw=2.1, ms=5, capsize=2,
                                elinewidth=1.0, zorder=5, label=L_SUPE2E)

                ax.errorbar(n, on, yerr=s.control_sd, fmt="o-", color=C_ON, lw=2.1,
                            ms=5, capsize=2, elinewidth=1.0, zorder=5, label=L_ON)
                # Both arms get error bars: they are fit on identical subsamples, so
                # showing the spread for only one made that arm look noisier for no
                # reason other than an aggregation gap.
                off_sd = s.ablation_sd if "ablation_sd" in s else None
                ax.errorbar(n, off, yerr=off_sd, fmt="^-", color=C_OFF, lw=2.1,
                            ms=5, capsize=2, elinewidth=1.0, zorder=5, label=L_OFF)

                ax.set_xscale("log")
                # Tick at the ACTUAL n grid. Matplotlib's log minor labels collide
                # when a panel spans under a decade -- vsini (1k-5k) rendered as
                # "2x10^3 3x10^4x10^3" on top of itself.
                # ...and label only every other tick once the grid gets long (the
                # 11-point shared64 row ran "50100200500" together).
                step = 2 if len(n) > 7 else 1
                ax.set_xticks(n[::step])
                ax.set_xticklabels([f"{v//1000}k" if v >= 1000 else str(v)
                                    for v in n[::step]])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.grid(alpha=0.25, lw=0.6)
                ax.set_title(title)

                # Frame on the curves that carry the argument. `catalog6` goes
                # sharply negative at tiny n (-1.22 on vsini at n=100, -0.55 on teff
                # at n=50) where a 5-column design is badly under-determined; letting
                # it set the limits compresses the encoder curves into a sliver. It
                # is a reference floor, so it is allowed to run off the bottom.
                _zi = (s.zi_pca if "zi_pca" in s else s.get("zi_pca256"))
                _use = (not args.hide_zi and view in BASELINE_VIEWS
                        and _zi is not None and _zi.notna().any())
                # `sup_embed` is included in the UPPER bound only. It sits ABOVE the
                # encoder curves on activity (0.738 vs 0.598) and clipping the one
                # reference that beats us would be the flattering way to draw this.
                # Its low-n end is still allowed off the bottom, like the others.
                _sup = s.get("sup_embed")
                _usup = (args.show_sup and view in BASELINE_VIEWS
                         and _sup is not None and _sup.notna().any())
                # vanilla VICReg is bounded on BOTH sides, unlike the reference
                # floors: it is an encoder curve carrying the architectural claim,
                # and on vsini/[Fe/H] it drops BELOW the pre-alignment baseline --
                # which is the result, so it must not be clipped off the bottom.
                _vic = s.get("naive_vicreg")
                _uvic = (args.show_vicreg and _vic is not None and _vic.notna().any())
                # sup_e2e is bounded on BOTH sides for the same reason as vanilla
                # VICReg: it carries a claim rather than marking a floor, and where
                # it sits BELOW the encoders is exactly the result. Its sub-1k end
                # goes sharply negative (-0.12 on activity at n=200), which is what
                # --min-n 1000 exists to keep off this axis.
                _se = s.get("sup_e2e")
                _use2e = (args.show_sup_e2e and _se is not None and _se.notna().any())
                lo = np.nanmin([on.min(), off.min(),
                                np.nanmin(_vic) if _uvic else np.inf,
                                np.nanmin(_se) if _use2e else np.inf,
                                np.nanmin(_zi) if _use else np.inf])
                hi = np.nanmax([on.max(), off.max(),
                                np.nanmax(_vic) if _uvic else -np.inf,
                                np.nanmax(_se) if _use2e else -np.inf,
                                np.nanmax(_zi) if _use else -np.inf,
                                np.nanmax(_sup) if _usup else -np.inf])
                pad = 0.10 * (hi - lo) if hi > lo else 0.05
                ax.set_ylim(lo - 1.6 * pad, hi + pad)

            for ax in axes[:, 0]:
                ax.set_ylabel(r"probe $R^2$")
            for ax in axes[-1, :]:
                ax.set_xlabel("labelled training stars")

            h, l = [], []
            for ax in axes.ravel():
                for hi, li in zip(*ax.get_legend_handles_labels()):
                    if li not in l:
                        h.append(hi); l.append(li)
            # Legend in LADDER order (weakest rung first), so the reader picks up
            # "each entry adds one thing" from the legend alone. Draw order can't
            # supply this: vanilla VICReg has to be drawn under the two arms.
            # ONLY on the ladder figure -- reordering unconditionally would also
            # reshuffle the published two-arm figure's legend for no reason.
            if args.show_vicreg or args.show_sup_e2e:
                # sup_e2e sits AFTER the encoder ladder because it is not a rung of
                # it: the rungs each add one component to the same frozen-encoder
                # protocol, and this one swaps the protocol out.
                _rank = {L_ZI: 0, L_VIC: 1, L_OFF: 2, L_ON: 3,
                         L_SUPE2E: 4, L_SUP: 5, L_CAT: 6}
                _o = sorted(range(len(l)), key=lambda i: _rank.get(l[i], 99))
                h, l = [h[i] for i in _o], [l[i] for i in _o]
            # Cap the columns so a 5th entry WRAPS instead of stretching the figure.
            # `ncol=len(l)` forces one row, and with bbox_inches="tight" a legend
            # wider than the panels widens the whole canvas -- adding sup_e2e took
            # the render from 2576px to 3227px and squashed every panel. 4 is a
            # no-op for the existing 2- and 4-entry figures.
            fig.legend(h, l, loc="lower center", ncol=min(len(l), 4) or 4, fontsize=19,
                       frameon=False, bbox_to_anchor=(0.5, -0.030),
                       handlelength=2.4, columnspacing=1.8, handletextpad=0.6)
            if not args.no_suptitle:
                fig.suptitle(VIEW_TITLE.get(view, view), fontsize=21,
                             fontweight="bold", y=0.985)
            # The 0.955 top is the strip reserved for the suptitle. With no title to
            # put there it becomes a band of dead space that bbox_inches="tight"
            # only partly reclaims, so give the panels the room instead.
            _top = 0.955 if not args.no_suptitle else 0.995
            # The legend hangs below the canvas and grows UPWARD from its
            # anchor, so the strip reserved for it has to be a fixed HEIGHT,
            # not a fixed fraction: 0.055 of the 9.0-inch grid is half an inch,
            # but 0.055 of a single 5.2-inch row is 0.29 and the two-line
            # legend climbs straight into the x-labels.
            _bot = 0.055 if _nrow == 2 else 0.155
            fig.tight_layout(rect=(0, _bot, 1, _top), w_pad=2.2, h_pad=1.8)

            # A DIFFERENT figure gets a DIFFERENT filename. The lsmooth_* name is
            # the published two-arm figure; writing the four-rung ladder over it
            # would silently clobber a paper figure whose only backup is the copy
            # in the run dir (final_figs is not in git).
            stem = "arch_ladder_probe_panels" if args.show_vicreg else "lsmooth_probe_panels"
            # Adding the supervised arm makes it a different figure again, so it
            # gets its own name rather than overwriting the published ladder.
            if args.show_sup_e2e:
                stem += "_sup"
            # Dropping the reference floor changes what the figure argues, so it
            # gets its own name too -- otherwise the stripped render lands on top of
            # the ladder it was derived from.
            if args.hide_zi:
                stem += "_nozi"
            final = Path(args.final_dir)
            final.mkdir(parents=True, exist_ok=True)
            for _ext in args.formats:
                name = (f"{stem}_{view.replace('+','_')}{_suffix}"
                        f".{_ext.lstrip('.')}")
                out = Path(args.outdir) / name
                out.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(out, dpi=170, bbox_inches="tight")
                fig.savefig(final / name, dpi=170, bbox_inches="tight")
                print(f"[fig] {out}")
                print(f"[fig] {final / name}")
            plt.close(fig)


if __name__ == "__main__":
    main()
