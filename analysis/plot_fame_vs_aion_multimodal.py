#!/usr/bin/env python3
"""FAME vs AION-1 when BOTH models are given every modality they can take.

Companion to `fame_vs_aion_r2.png` (plot_fame_vs_external.py), which feeds AION
Gaia XP alone so the two models see the same inputs. This figure asks the other
question: each foundation model at FULL capability on its own native inputs.
  FAME   6 modalities — Kepler LC, TESS LC, LAMOST + GALAH spectra, Gaia XP, ...
  AION   Gaia XP + Gaia scalars + Legacy Survey scalars + a 96x96 grz/griz
         cutout + (2.2% of stars) a DESI/SDSS spectrum
The modality SETS are different, so this is not input-matched by construction —
it is "what does each model deliver with everything it has".

🛑 THE AION BARS ARE DEPRESSED BY A POOLING ARTIFACT — DO NOT QUOTE THIS AS A
   CAPABILITY GAP, AND THE FIGURE NO LONGER SAYS SO ON ITS FACE. The same AION
   checkpoints on the same stars given Gaia XP ONLY beat these bars on 7/7 tasks
   (median -0.114; activity -0.158, Teff -0.017) — those numbers are still
   printed to stdout by this script, and were drawn as a dashed rule over each
   AION group until 2026-08-06, when they were removed on request along with the
   subtitle carrying the caveat. THE CAVEAT NOW TRAVELS ONLY IN THE CAPTION.
   Anyone reusing this figure without one will publish an overstated gap.
   Why the deficit, part 1 — POOLING: under `--pool mean` the embedding is an
   average over valid tokens and the image is 576 of the 704 tokens a
   Gaia+LS+image star has, so Gaia collapses from 100% to 16.5% of the average.
   `analysis/plot_aion_pooling_dilution.py` measures that effect directly
   (median -0.089 full / -0.124 restricted, 14/14 targets).
   Why the deficit, part 2 — NOT ONLY POOLING (job 161916, restricted arm landed
   2026-08-06): `--pool block` (mean WITHIN each survey block, then concatenate,
   so the image cannot swamp Gaia) recovers only about a THIRD of it. Median
   deficit -0.120 -> -0.082, still negative in 40/42 model x target cells. The fix
   acts exactly where predicted — it leaves the gaia-only arm alone (median
   +0.002) and lifts only the all-modality arm (+0.032) — it is just too small.
   🔑 AND IT SPLITS BY TARGET. Fully recovered: plx -0.235 -> -0.004 (xlarge),
   logg -0.121 -> -0.020, teff -0.048 -> -0.016. Barely moved: activity
   -0.286 -> -0.249, logprot -0.294 -> -0.300, vsini -0.238 -> -0.209, and
   likewise RUWE / [Fe/H] / age. So for what Gaia XP encodes as a near-linear
   readout the dilution WAS the whole story; for the astrophysical targets a real
   component survives. The restricted arm is the clean control for it — every
   star has ls+img, so coverage is uniform, there are no zero blocks, and both
   views are the same dimension. What is left is that the Gaia tokens themselves
   come out different once image/LS tokens share the context.
   The honest read of this figure: the AION bars are still too low to quote as a
   capability gap (a third of the deficit is pooling), but "more modalities makes
   AION worse" is NOT purely an artifact.

WHY THE FAME-GAIA BAR IS GONE
-----------------------------
`fame_vs_aion_r2.png` shows FAME twice — all 6 modalities and cut to Gaia only —
to separate "better encoders" from "more data". That restriction is meaningful
only while AION is also on Gaia alone. Here both models are unrestricted, so a
FAME-gaia bar would answer a question this figure is not asking, and its 5th bar
would cost the value labels the room they need.

SAMPLE
------
The `mm_full` arm: every star with Gaia XP, AION embedding whatever else that
star happens to have. n per task is IDENTICAL to `fame_vs_aion_r2.png` (same
stars, same folds) — the gaia-only columns of this CSV reproduce that figure's
AION bars exactly, so the two are directly comparable bar for bar.
Coverage is partial and varies star to star: LS scalars 75,237 / images 72,235 /
DESI 3,162 / SDSS 191 of 144,974. A star with no cutout has an mm embedding
identical to its gaia-only one, so the group is a MIXTURE and the deficit here is
diluted relative to the restricted arm.

EXCLUSIONS: plx / RUWE / astrometric binarity — AION is fed parallax and ra/dec,
so those measure input preservation, not representation quality.

Conventions: no `fig_` prefix, ONE metric per figure
([[feedback_figure_naming_and_color]]); saved to plots/final_figs
([[feedback_show_and_save_figures]]).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 18, "axes.linewidth": 1.6,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "hatch.linewidth": 1.0,
})

# 🔑 Overridable so the SAME figure can be rebuilt for a different FAME
# checkpoint without editing the script. Defaults reproduce the published
# figure exactly. AION_MM_CSV / AION_BLK_CSV / FAME_AION_OUT.
import os as _os
CSV = Path(_os.environ.get("AION_MM_CSV",
           "multimodal_alignment/logs/aion_vs_fame_mm_full/aion_vs_fame.csv"))
# 🔑 The block-pool twin runs on the RESTRICTED arm, not the full one, and that is
# deliberate rather than a stopgap. Block pooling emits a ZERO VECTOR for every
# absent modality, so on the full arm (48% of stars have no cutout) the presence
# pattern itself becomes a readable covariate and the probe has no presence-only
# null. Restricted = every star has ls+img ⇒ uniform coverage, no zero blocks,
# both views the same width. It is the only arm where the residual deficit means
# what it appears to mean.
# ⚠️ THEREFORE DO NOT READ THE TWO EFFECT FIGURES BAR-FOR-BAR: they differ in
# SAMPLE (134,316 vs 67,128 stars) as well as pooling. The n row under each group
# is the tell. For a pooling-only A/B use the stdout table, which pairs
# aion_vs_fame_mm_restricted against aion_vs_fame_blk_restricted.
CSV_BLK = Path(_os.environ.get("AION_BLK_CSV",
               "multimodal_alignment/logs/aion_vs_fame_blk_restricted/aion_vs_fame.csv"))
OUTS = ([Path(d) for d in _os.environ["FAME_AION_OUT"].split(",")]
        if _os.environ.get("FAME_AION_OUT") else
        [Path("multimodal_alignment/plots/final_figs"),
         Path("multimodal_alignment/plots/"
              "final_figs_galahabund_keplernewprot_pat60_s1")])
NAME = "fame_vs_aion_multimodal_r2.png"
NAME2 = "fame_vs_aion_modality_effect_r2.png"
NAME3 = "fame_vs_aion_modality_effect_block_r2.png"

# Identical palette to plot_fame_vs_external.py / plot_aion_model_scale.py, so a
# bar means the same model in every AION figure in the paper.
C_FAME = "#16262e"
RAMP = {"base": "#a9ded5", "large": "#3faa98", "xlarge": "#125c52"}
SIZES = [("base", "AION-1 base 300M"), ("large", "AION-1 large 860M"),
         ("xlarge", "AION-1 xlarge 3.1B")]
# 🔑 ONE colour for the Gaia-only cap on BOTH families. The cap is a treatment,
# not a model, so a per-family colour would say "two different references" when
# it is one and the same restriction. This is the orange that already means
# "— Gaia only" on the FAME bar in plot_fame_vs_external.py.
C_GAIA = "#e0864f"
C_AION_B = "#2a9d8f"   # AION collapsed to its best size (figure 2, right panel)

# Order = the physical reading order used across the paper's label panels, read
# right to left: age first, then rotation/activity, atmospheric params last.
TASKS = [("age", "age"), ("activity", "activity"), ("vsini", "vsini"),
         ("logprot", "log Prot"), ("feh", "[Fe/H]"),
         ("teff", "Teff"), ("logg", "log g")]

def load(csv, mm="aion_mm_{}", gaia="aion_gaia_{}"):
    """One row per task at the largest train size. `mm`/`gaia` are the column
    templates, which differ between the mean-pool and block-pool CSVs."""
    d = pd.read_csv(csv)
    rows = []
    for key, label in TASKS:
        s = d[d.target == key]
        if s.empty:
            raise SystemExit(f"[fatal] {csv}: target {key!r} missing")
        s = s[s.n_train == s.n_train.max()].iloc[0]
        rows.append(dict(
            label=label, n=int(s.n_pool + s.n_test),
            fame_full=float(s.fame_full), fame_gaia=float(s.fame_gaia),
            **{k: float(s[mm.format(k)]) for k, _ in SIZES},
            # per-size Gaia-only twin — the PAIRED reference for each bar
            **{f"g_{k}": float(s[gaia.format(k)]) for k, _ in SIZES},
            # best over the three sizes, as `fame_vs_aion_r2.png` is read
            ref=max(float(s[gaia.format(k)]) for k, _ in SIZES)))
    out = pd.DataFrame(rows)
    # best AION size per task, all-modality and Gaia-only — used by figure 2
    out["aion_best"] = out[[k for k, _ in SIZES]].max(axis=1)
    return out


R = load(CSV)

SER = [("fame_full", C_FAME, "//", "FAME")] + \
      [(k, RAMP[k], None, lab) for k, lab in SIZES]

x = np.arange(len(R))
w = 0.80 / len(SER)

fig, ax = plt.subplots(figsize=(21.0, 7.4))
for i, (key, col, hatch, _) in enumerate(SER):
    off = (i - (len(SER) - 1) / 2) * w
    ax.bar(x + off, R[key], w, color=col, zorder=3, edgecolor="black",
           linewidth=1.3, hatch=hatch)
    for xx, v in zip(x + off, R[key]):
        ax.text(xx, v + 0.016, f"{v:.2f}", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", zorder=5,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

ax.set_xticks(x)
ax.set_xticklabels(R.label, fontsize=19, fontweight="bold")
tr = ax.get_xaxis_transform()
for xx, n in zip(x, R.n):
    ax.text(xx, -0.085, f"n = {n:,}", transform=tr, ha="center", va="top",
            fontsize=11.5, color="#555555")
ax.set_xlim(-0.60, len(R) - 0.40)
ax.set_ylim(0, 1.12)                      # baseline at 0 — never truncated
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_ylabel("R$^2$", fontsize=21, fontweight="bold")
ax.grid(axis="y", color="#dddddd", lw=1.0, ls=(0, (4, 3)), zorder=0)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)

fig.suptitle("FAME vs AION-1", fontsize=25, fontweight="bold", y=1.02)

fig.legend(handles=[Patch(facecolor=c, edgecolor="black", hatch=h, label=l)
                    for _, c, h, l in SER],
           loc="lower center", ncol=4, fontsize=14.5, frameon=False,
           bbox_to_anchor=(0.5, -0.10))


def save(fig, name):
    for out in OUTS:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / name, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"[out] {out / name}")


save(fig, NAME)

# =========================================================== FIGURE 2 ======
# Figure 1 plus one thing: every bar carries its own Gaia-only twin as a cap, so
# the modality EFFECT is read off each bar directly. It had a second panel with
# the signed delta (FAME +0.208 median 7/7 up, AION -0.114 median 7/7 down) —
# dropped 2026-08-06 as too complicated. Those numbers still print to stdout.
def effect_figure(R, name):
    fig, ax = plt.subplots(figsize=(21.0, 7.4))
    CAPS = [("fame_full", "fame_gaia")] + [(k, f"g_{k}") for k, _ in SIZES]
    for i, ((key, gkey), (_, col, hatch, _)) in enumerate(zip(CAPS, SER)):
        off = (i - (len(SER) - 1) / 2) * w
        ax.bar(x + off, R[key], w, color=col, zorder=3, edgecolor="black",
               linewidth=1.3, hatch=hatch)
        # 🔑 PAIRED cap: each bar is capped by the SAME model on Gaia XP alone,
        # not by a group-level "best". That is what makes the direction readable
        # bar by bar — FAME's cap is below its bar, AION's caps above theirs.
        for xx, g in zip(x + off, R[gkey]):
            ax.plot([xx - w / 2, xx + w / 2], [g, g], color=C_GAIA, lw=3.4,
                    zorder=4, solid_capstyle="butt")
        # 🔑 The label sits on the BAR it names, never above the cap — parked
        # above the cap (until 2026-08-06) it read as the cap's value, which is
        # the one number in this figure it must not be confused with. Where the
        # cap is the higher of the two the label lands under or across the orange
        # rule; the fat white halo + zorder 6 keeps it legible through it.
        for xx, v in zip(x + off, R[key]):
            ax.text(xx, v + 0.016, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold", zorder=6,
                    path_effects=[pe.withStroke(linewidth=3.0,
                                                foreground="white")])
    ax.set_xticks(x)
    ax.set_xticklabels(R.label, fontsize=19, fontweight="bold")
    tr = ax.get_xaxis_transform()
    for xx, n in zip(x, R.n):
        ax.text(xx, -0.085, f"n = {n:,}", transform=tr, ha="center", va="top",
                fontsize=11.5, color="#555555")
    ax.set_xlim(-0.60, len(R) - 0.40)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("R$^2$", fontsize=21, fontweight="bold")
    ax.grid(axis="y", color="#dddddd", lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)

    fig.suptitle("FAME vs AION-1", fontsize=25, fontweight="bold", y=1.02)
    fig.legend(handles=[Patch(facecolor=c, edgecolor="black", hatch=h, label=l)
                        for _, c, h, l in SER]
               + [Line2D([], [], color=C_GAIA, lw=3.4,
                         label="same model, Gaia XP only")],
               loc="lower center", ncol=5, fontsize=14.5, frameon=False,
               bbox_to_anchor=(0.5, -0.10))
    save(fig, name)


def summarise(R, tag):
    print(f"\n=== {tag} ===")
    print(f"  {'task':9s} {'FAMEfull':>9s} {'FAMEgaia':>9s} {'dFAME':>7s} | "
          f"{'AIONmm':>7s} {'AIONgaia':>9s} {'dAION':>7s}")
    for _, r in R.iterrows():
        print(f"  {r.label:9s} {r.fame_full:9.3f} {r.fame_gaia:9.3f} "
              f"{r.fame_full - r.fame_gaia:+7.3f} | {r.aion_best:7.3f} "
              f"{r.ref:9.3f} {r.aion_best - r.ref:+7.3f}")
    print(f"  {'median':9s} {'':9s} {'':9s} "
          f"{np.median(R.fame_full - R.fame_gaia):+7.3f} | {'':7s} {'':9s} "
          f"{np.median(R.aion_best - R.ref):+7.3f}")


effect_figure(R, NAME2)
summarise(R, "MEAN pool, full arm  (figures 1 & 2)")

# 🔑 THE BLOCK-POOL TWIN. Same figure, same encoding, the pooling swapped — mean
# WITHIN each survey block then concatenate, so 576 image tokens cannot swamp 116
# Gaia ones. If the AION deficit were pure dilution the orange caps would collapse
# onto the bars here. They do not: block pooling recovers only about a third of it
# (median -0.120 -> -0.082 over 14 targets x 3 sizes, still negative in 40/42),
# and NONE of it on activity / log Prot / vsini. See the docstring.
if not CSV_BLK.exists():
    print(f"[skip] {CSV_BLK} absent -> block-pool figure {NAME3} not built")
    raise SystemExit(0)
RB = load(CSV_BLK, "aion_mmblk_{}", "aion_gaiablk_{}")
effect_figure(RB, NAME3)
summarise(RB, "BLOCK pool, restricted arm  (figure 3)")
