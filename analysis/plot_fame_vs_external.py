#!/usr/bin/env python3
"""FAME vs the external foundation models, frozen linear probe. TWO figures.

    fame_vs_aion_r2.png   7 tasks x 5 bars: FAME, FAME-gaia, and ALL THREE AION
                          sizes (base 300M / large 860M / xlarge 3.1B).
    fame_vs_desa_r2.png   2 tasks x 4 bars: FAME, FAME-keplam, and DESA read out
                          BOTH ways (aligned projections / raw pre-alignment).

🚩 SEPARATE FIGURES, NOT PANELS. AION and DESA are evaluated on DIFFERENT
samples — AION on the 134,316 stars with Gaia XP, DESA on the ~1k with a Kepler
light curve AND a LAMOST spectrum. Sharing an axis invites an AION-vs-DESA read
that no measurement here supports. They were panels of one figure until
2026-08-04; splitting them also made room to show every AION size as its own bar
instead of collapsing them into `best_aion`.

WHAT THE FAME-RESTRICTED BAR IS FOR
-----------------------------------
Each figure shows FAME twice: all six modalities, and cut to the SAME inputs the
competitor has. That separates "FAME has better encoders" from "FAME sees more
data", and the answer differs per competitor:
  * AION: FAME-gaia is WORSE than AION on 6 of 7 tasks -> AION's Gaia block
          beats ours; FAME wins on multimodality, not on encoding.
  * DESA: FAME-keplam == FAME-full -> on Kepler x LAMOST stars the other four
          modalities are mostly absent, so the restriction costs nothing and the
          comparison is genuinely input-matched.

ENCODING
--------
🔑 Hatch marks the FAME family and the two FAME arms sit ADJACENT, so each
model-vs-model gap is one visual step.
🔑 AION's three sizes take a SEQUENTIAL teal ramp (light -> dark as the model
grows) because size is ORDERED — not three categorical hues. Same ramp as
plot_aion_model_scale.py, so a size means the same colour in both figures.

EXCLUSIONS, deliberate
----------------------
  * plx / RUWE / astrometric binarity — AION is FED parallax and ra/dec, so they
    measure input preservation, not representation quality.
  * logprot in the DESA figure — DESA was SUPERVISED on Prot, a training target
    for them and a mere label for us.

Conventions: no `fig_` prefix, ONE metric per figure
([[feedback_figure_naming_and_color]]); saved to plots/final_figs
([[feedback_show_and_save_figures]]).
"""
from __future__ import annotations

import os as _os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 18, "axes.linewidth": 1.6,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "hatch.linewidth": 1.0,
})

OUT = Path(_os.environ.get("FAME_AION_OUT",
           "multimodal_alignment/plots/final_figs").split(",")[0])
# 🔑 The DEFAULT out-dir is the PUBLISHED final_figs the paper builds from.
# Overriding the input CSV without also setting FAME_AION_OUT would write a
# different encoder's figure over the published one in place.
if _os.environ.get("AION_SIZES_CSV") and not _os.environ.get("FAME_AION_OUT"):
    raise SystemExit("[fatal] AION_SIZES_CSV set without FAME_AION_OUT: refusing "
                     "to write a non-default CSV into the published dir")

AION_CSV = Path(_os.environ.get("AION_SIZES_CSV",
                "multimodal_alignment/logs/aion_vs_fame_sizes/aion_vs_fame.csv"))
# _full is a strict superset of the narrow desa_vs_fame.csv (same 3 targets,
# all 4 needed columns), so one DESA run serves every DESA figure.
DESA_CSV = Path(_os.environ.get("DESA_CSV",
                "multimodal_alignment/logs/aion_vs_fame/desa_vs_fame.csv"))

# House palette: the two FAME arms are MULTI_COLOR / RW05_COLOR from
# plot_age_unimodal_bars.py, so a FAME bar is the same colour across the paper.
C_FAME, C_FAME_R = "#16262e", "#e0864f"
# Sequential teal ramp for AION size — identical to plot_aion_model_scale.py.
RAMP = {"aion_base": "#a9ded5", "aion_large": "#3faa98", "aion_xlarge": "#125c52"}
C_DESA, C_DESA_RAW = "#2a9d8f", "#a9ded5"

AION_TASKS = [("activity", "activity"), ("vsini", "vsini"),
              ("logprot", "log Prot"), ("feh", "[Fe/H]"), ("age", "age"),
              ("logg", "log g"), ("teff", "Teff")]
# 🚩 THE TWO DESA ROWS USE DIFFERENT SPLITS. age is `clean` (stars DESA never
# trained on) — the honest comparison. activity is `all`, i.e. IN-SAMPLE for
# DESA, because the clean activity subset held only ~165 stars, under the
# 300-star floor in probe_desa_vs_fame.py. Flagged with * in the figure.
DESA_TASKS = [("age", "age", "clean"), ("activity", "activity", "all")]


def draw(ax, rows, series, ylab=True, star=(), label_fs=11.0, ymax=1.0):
    """Grouped vertical bars. `series` is [(key, colour, hatch, label), ...] in
    left-to-right order; `rows` are dicts with those keys plus label/n."""
    x = np.arange(len(rows))
    n = len(series)
    w = 0.80 / n
    for i, (key, col, hatch, _) in enumerate(series):
        off = (i - (n - 1) / 2) * w
        vals = [r[key] for r in rows]
        ax.bar(x + off, vals, w, color=col, zorder=3, edgecolor="black",
               linewidth=1.3, hatch=hatch)
        for xx, v in zip(x + off, vals):
            ax.text(xx, v + 0.016 * ymax, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=label_fs, fontweight="bold", zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.5,
                                                foreground="white")])
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=15)
    tr = ax.get_xaxis_transform()
    for xx, r in zip(x, rows):
        ax.text(xx, -0.085, f"n = {r['n']:,}" + ("*" if r["label"] in star else ""),
                transform=tr, ha="center", va="top", fontsize=11.5,
                color="#555555")
    ax.set_xlim(-0.60, len(rows) - 0.40)
    # 🚩 Axis is scaled to the data but ALWAYS starts at 0 — no truncated
    # baseline, so bar-length ratios stay honest. The DESA figure tops out at
    # 0.38, and running its axis to 1.0 would leave 60% of the panel empty.
    ax.set_ylim(0, 1.12 * ymax)
    ax.set_yticks(np.arange(0, ymax + 1e-9, 0.2 * ymax))
    if ylab:
        ax.set_ylabel("R$^2$", fontsize=21, fontweight="bold")
    ax.grid(axis="y", color="#dddddd", lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def legend(fig, series, ncol, y=-0.055):
    fig.legend(handles=[Patch(facecolor=c, edgecolor="black", hatch=h, label=l)
                        for _, c, h, l in series],
               loc="lower center", ncol=ncol, fontsize=14.5, frameon=False,
               bbox_to_anchor=(0.5, y))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"[out] {OUT / name}")


# ---------------------------------------------------------------- AION ----
d = pd.read_csv(AION_CSV)
rows = []
for key, label in AION_TASKS:
    s = d[d.target == key]
    if s.empty:
        raise SystemExit(f"[fatal] {AION_CSV}: target {key!r} missing")
    s = s[s.n_train == s.n_train.max()].iloc[0]
    rows.append(dict(label=label, n=int(s.n_pool + s.n_test),
                     fame_full=float(s.fame_full), fame_gaia=float(s.fame_gaia),
                     **{k: float(s[k]) for k in RAMP}))

SER_A = [("fame_full", C_FAME, "//", "FAME (all 6 modalities)"),
         ("fame_gaia", C_FAME_R, "//", "FAME — Gaia only"),
         ("aion_base", RAMP["aion_base"], None, "AION-1 base 300M"),
         ("aion_large", RAMP["aion_large"], None, "AION-1 large 860M"),
         ("aion_xlarge", RAMP["aion_xlarge"], None, "AION-1 xlarge 3.1B")]

fig, ax = plt.subplots(figsize=(23.5, 7.4))
draw(ax, rows, SER_A, label_fs=9.5)
ax.set_title("AION-1  ·  Gaia XP", fontsize=17, fontweight="bold", pad=10)
fig.suptitle("FAME vs AION-1", fontsize=25, fontweight="bold", y=1.01)
legend(fig, SER_A, 5, y=-0.06)
save(fig, "fame_vs_aion_r2.png")

# ---------------------------------------------------------------- DESA ----
d = pd.read_csv(DESA_CSV)
rows = []
for key, label, split in DESA_TASKS:
    s = d[(d.target == key) & (d.split == split)]
    if s.empty:
        raise SystemExit(f"[fatal] {DESA_CSV}: {key}/{split} missing")
    s = s[s.n_train == s.n_train.max()]
    rows.append(dict(label=label, n=int(s.n_stars.max()),
                     fame_full=float(s.fame_full.mean()),
                     fame_keplam=float(s.fame_keplam.mean()),
                     desa_proj=float(s.desa_proj.mean()),
                     desa_embs=float(s.desa_embs.mean())))

# 🔑 BOTH DESA READOUTS. `desa_proj` is the aligned DualFormer output, `desa_embs`
# the raw concatenated encoder embeddings BEFORE alignment. embs >= proj on age
# (0.197 vs 0.169) — DESA's own alignment step buys nothing, which is the same
# verdict our zi_xgb floor gives for FAME. Showing only `proj` would hide it.
SER_D = [("fame_full", C_FAME, "//", "FAME (all 6 modalities)"),
         ("fame_keplam", C_FAME_R, "//", "FAME — Kepler LC + LAMOST only"),
         ("desa_proj", C_DESA, None, "DESA (aligned)"),
         ("desa_embs", C_DESA_RAW, None, "DESA (pre-alignment)")]

fig, ax = plt.subplots(figsize=(11.0, 6.6))
draw(ax, rows, SER_D, label_fs=12.5, star=("activity",), ymax=0.5)
ax.set_title("DESA  ·  Kepler LC + LAMOST", fontsize=17, fontweight="bold", pad=10)
fig.suptitle("FAME vs DESA", fontsize=25, fontweight="bold", y=1.02)
legend(fig, SER_D, 2, y=-0.145)
# below the legend, not beside it — at y=-0.175 it landed on top of the
# "FAME (all 6 modalities)" entry.
fig.text(0.5, -0.30, "* in-sample for DESA", ha="center", va="top",
         fontsize=11.5, color="#555555", transform=ax.transAxes)
save(fig, "fame_vs_desa_r2.png")
