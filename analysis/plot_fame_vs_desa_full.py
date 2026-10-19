#!/usr/bin/env python3
"""FAME vs DESA across every target the sample supports. R2 figure.

The 11-target successor to the 2-task `fame_vs_desa_r2.png` in
plot_fame_vs_external.py. Same bar grammar as `fame_vs_aion_modality_effect_r2.png`
so the two competitor figures can sit side by side in the paper: task groups on x,
our model first, the competitor's variants after, value labels on the bars, n under
each group.

TWO BARS
--------
    FAME    what we actually ship, all 6 modalities
    DESA    `embs` -- the CONCATENATED POST-DUALFORMER embeddings, 524-d

🛑 `embs` IS THE ALIGNED REPRESENTATION. Do not call it "pre-alignment"; an
earlier version of this file did and it was wrong (user, 2026-08-06).
`nn/DualFormer/dual_attention.py:682` returns `emb1`/`emb2` AFTER every
cross-attention layer and the final LayerNorm -- they are the DualFormer's output
-- and `nn/train.py:933` writes `embs = concat(spec_emb, lc_emb)`. The duality
loss operates on exactly these.
🔑 The OTHER readout, `embedding_projections` (262-d), is
`(spec_emb + lc_emb) @ eigenvectors` -- the same two aligned embeddings SUMMED and
then eigen-projected. It is a lossier readout of the same aligned space (the sum
discards which modality contributed what, and the dimension halves), which is why
`embs` scores higher on 12 of 18 rows. That is a fact about DESA's published
READOUT, not about whether its alignment works. We plot `embs` because reporting a
competitor at its better readout is the same steelman we applied to AION's
`--pool block`.

🔑 A 4th bar, FAME cut to DESA's exact inputs (`fame_keplam`), was here until
2026-08-06. It carried the input-matched argument -- "FAME is not winning because
it sees more data" -- and it was dropped on request because that argument now has
its own figure: `fame_modality_ladder_r2.png` walks Kepler-only -> LAMOST-only ->
both -> all six on these same stars and shows the last rung is flat (median
-0.004, because GALAH is 0% and APOGEE 18.8% here). ⚠️ So the input-matched claim
is NOT self-evident from this figure any more -- cite the ladder beside it, or a
reader is entitled to ask whether FAME simply had more inputs.

WHICH SPLIT: `all`, i.e. every DESA-usable star
-----------------------------------------------
🚩 This is the arm that FAVOURS DESA -- it includes stars DESA trained on, because
its published val split is not star-disjoint. The honest `clean` arm exists but
only for 4 of these 6 targets (activity/clean is 165 stars), and a figure with a
different split per group is unreadable. So we take the uniform, conservative one.
On `clean` our margins are LARGER, not smaller: age 0.457 vs 0.202 (2.3x) against
0.479 vs 0.404 here. Quote `clean` in text, plot `all`.

EXCLUSIONS, deliberate
----------------------
  * vsini -- 236 stars on this sample, under the 300 floor.
  * RUWE  -- the one ASYMMETRIC target: DESA was supervised on it, we were not
    (we carry it only as 1 of 13 aux dims and do not preserve it, R2 0.03 vs
    0.78). It is a real DESA win and it is in the table, but it measures
    supervision, not representation, so it does not belong in a quality figure.
  * the 4 binarity channels -- AUC, and ONE METRIC PER FIGURE
    ([[feedback_figure_naming_and_color]]). They need their own AUC twin.

Source: `logs/aion_vs_fame/desa_vs_fame_full.csv`, written by
`analysis/probe_desa_vs_fame.py`. Full write-up: `docs/desa_comparison.md`.
Conventions: no `fig_` prefix; saved to plots/final_figs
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
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 18, "axes.linewidth": 1.6,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "hatch.linewidth": 1.0,
})

import os as _os
CSV = Path(_os.environ.get("DESA_CSV",
           "multimodal_alignment/logs/aion_vs_fame/desa_vs_fame_full.csv"))
OUTS = ([Path(d) for d in _os.environ["FAME_DESA_OUT"].split(",")]
        if _os.environ.get("FAME_DESA_OUT") else
        [Path("multimodal_alignment/plots/final_figs"),
         Path("multimodal_alignment/plots/"
              "final_figs_galahabund_keplernewprot_pat60_s1")])
NAME = "fame_vs_desa_full_r2.png"

# Same palette as plot_fame_vs_external.py, so a bar means the same thing in the
# 2-task figure and this one: dark = FAME-full, teal = the competitor.
C_FAME, C_DESA = "#16262e", "#2a9d8f"

# 🔑 SAME ORDER as fame_vs_aion_modality_effect_r2.png (minus vsini, which this
# sample cannot support) so a reader comparing the two competitor figures finds
# each task in the same place.
TASKS = [("activity", "activity"), ("logprot", "log Prot"), ("feh", "[Fe/H]"),
         ("age", "age"), ("logg", "log g"), ("teff", "Teff")]
SPLIT = "all"

SER = [("fame_full", C_FAME, "//", "FAME"),
       ("desa_embs", C_DESA, None, "DESA")]

d = pd.read_csv(CSV)
rows = []
for key, label in TASKS:
    s = d[(d.target == key) & (d.split == SPLIT)]
    if s.empty:
        raise SystemExit(f"[fatal] {CSV}: {key}/{SPLIT} missing")
    s = s[s.n_train == s.n_train.max()]          # deepest rung, mean over repeats
    rows.append(dict(label=label, n=int(s.n_stars.iloc[0]),
                     # not bars, still printed: the input-matched check (now
                     # owned by the ladder figure) and DESA's lossier readout.
                     fame_keplam=float(s["fame_keplam"].mean()),
                     desa_proj=float(s["desa_proj"].mean()),
                     **{k: float(s[k].mean()) for k, _, _, _ in SER},
                     **{f"sd_{k}": float(s[k].std(ddof=1)) for k, _, _, _ in SER}))
R = pd.DataFrame(rows)

x = np.arange(len(R))
w = 0.80 / len(SER)

fig, ax = plt.subplots(figsize=(18.0, 7.4))
for i, (key, col, hatch, _) in enumerate(SER):
    off = (i - (len(SER) - 1) / 2) * w
    ax.bar(x + off, R[key], w, color=col, zorder=3, edgecolor="black",
           linewidth=1.3, hatch=hatch)
    # 🔑 seed spread as a whisker. The AION figure omits these because its n is
    # 10-100x larger and the sds are ~0.003; here the sample is 4,736 stars and
    # activity/age carry sd 0.02-0.09, which is the same size as some of the
    # gaps. A bare bar would overstate how well-resolved this comparison is.
    ax.errorbar(x + off, R[key], yerr=R[f"sd_{key}"], fmt="none",
                ecolor="#333333", elinewidth=1.4, capsize=3.0, zorder=5)
    for xx, v, sd in zip(x + off, R[key], R[f"sd_{key}"]):
        ax.text(xx, v + sd + 0.018, f"{v:.2f}", ha="center", va="bottom",
                fontsize=11.0, fontweight="bold", zorder=6,
                path_effects=[pe.withStroke(linewidth=3.0, foreground="white")])

ax.set_xticks(x)
ax.set_xticklabels(R.label, fontsize=15)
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

fig.suptitle("FAME vs DESA", fontsize=25, fontweight="bold", y=1.02)
fig.legend(handles=[Patch(facecolor=c, edgecolor="black", hatch=h, label=l)
                    for _, c, h, l in SER],
           loc="lower center", ncol=4, fontsize=14.5, frameon=False,
           bbox_to_anchor=(0.5, -0.10))

for out in OUTS:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / NAME, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"[out] {out / NAME}")

print(f"\n  split={SPLIT}   (DESA-favourable: includes stars DESA trained on)")
print(f"  {'task':9s} {'n':>7s} {'FAMEfull':>9s} {'FAMEkeplam':>11s} "
      f"{'DESAembs':>9s} {'DESAproj':>9s} {'FAME-DESA':>10s}")
for _, r in R.iterrows():
    print(f"  {r.label:9s} {r.n:7,d} {r.fame_full:9.3f} {r.fame_keplam:11.3f} "
          f"{r.desa_embs:9.3f} {r.desa_proj:9.3f} "
          f"{r.fame_full - r.desa_embs:+10.3f}")
