"""Label-efficiency ladder, leak-free runs: the four JEPA arms + supervised.

Linear probe on the full latent (1792-d; one row, plus the unaligned z_i arm), R2 on sky-test, against end-to-end supervised training on the same
label budgets. Encoder line = mean over the 3 model seeds of the per-seed median (3 probe seeds x 10 draws);
band = min-max over model seeds. Supervised line = median of 3 label draws; band = min-max.

The y axis is cut at 0, so supervised points with R2 < 0 (few labels) fall off the panel.

    python analysis/plot_leakfree_ladder.py OUT_DIR
"""
import csv
import glob
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.compare_supervision_regimes import PUB_RC                   # noqa: E402
from util.paths import FAME_OUT  # noqa: E402

P = Path(FAME_OUT) / "multimodal_alignment/logs/probe_leakfree"
S = Path(FAME_OUT) / "multimodal_alignment/logs/supervised_label_efficiency/sky_astroall"
VIEW = "full_latent1792"
# one colour per arm (same-colour variants were hard to tell apart)
C_F, C_FN, C_V, C_VS, C_A = "#264653", "#2A9D8F", "#E76F51", "#F4A261", "#6c757d"
# label, columns of the three model seeds, colour, linestyle, marker
ARMS = [("FAME", ["control", "seedtwin", "control_s3"], C_F, "-", "o"),
        ("FAME no $L_{smooth}$", ["ablation", "nosmooth_s2", "nosmooth_s3"], C_FN, "--", "s"),
        ("Unfactorized JEPA", ["jepa_vanilla", "jepa_vanilla_s2", "jepa_vanilla_s3"], C_V, "-", "o"),
        ("Unfactorized JEPA + $L_{smooth}$", ["jepa_vanilla_smooth", "jepa_vanilla_smooth_s2", "jepa_vanilla_smooth_s3"], C_VS, "--", "s")]
TARGETS = [("teff", "catalog", r"$T_{eff}$"), ("logg", "catalog", r"$\log g$"), ("feh", "catalog", "[Fe/H]"),
           ("age", "age", "Age"), ("activity", "activity", r"Activity ($\log R'_{HK}$)"), ("vsini", "vsini", r"$v \sin i$")]
RC = {**PUB_RC, "font.size": 24, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
      "mathtext.default": "bf", "font.serif": ["DejaVu Serif"], "axes.labelsize": 28, "axes.titlesize": 30,
      "xtick.labelsize": 22, "ytick.labelsize": 22, "legend.fontsize": 26}

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)


def encoder(target, stream):
    """{column: {n: [R2 over probe seeds and draws]}} from both probe sets (FAME arms / unfactorized arms)."""
    o = defaultdict(lambda: defaultdict(list))
    for pat in (f"abl_astroall/{stream}_seed[0-9]", f"abl_astroall_pm2/{stream}_seed*_naive"):
        for f in glob.glob(str(P / pat / "learning_curve_raw.csv")):
            for r in csv.DictReader(open(f)):
                if r["target"] == target and r["view"] == VIEW:
                    for _, cols, *_ in ARMS:
                        for c in cols:
                            # FAME columns exist in both sets with the same values; read them from the first only
                            if c == "control" and r.get("zi_pca") and "pm2" not in f:   # same for every model seed
                                o["zi_pca"][int(r["n_train"])].append(float(r["zi_pca"]))
                            if r.get(c) and not (c in ARMS[0][1] + ARMS[1][1] and "pm2" in f):
                                o[c][int(r["n_train"])].append(float(r[c]))
    return o


def supervised(target):
    o = defaultdict(list)
    for d in glob.glob(str(S / f"{target}_paired_step20000_e50_p60" / "n*_rep*")):
        o[int(os.path.basename(d)[1:7])].append(float(next(csv.DictReader(open(d + "/summary_lf100.csv")))["r2"]))
    return o


with plt.rc_context(RC):
    fig, axes = plt.subplots(1, 6, figsize=(40, 6.2), gridspec_kw=dict(wspace=0.22))
    for ax, (t, stream, title) in zip(axes.flat, TARGETS):
        enc, sup = encoder(t, stream), supervised(t)
        ns = sorted(sup); v = [sup[n] for n in ns]
        assert all(len(x) == 3 for x in v), (t, "supervised reps")
        ax.fill_between(ns, [min(x) for x in v], [max(x) for x in v], color=C_A, alpha=0.2, lw=0)
        ax.plot(ns, [median(x) for x in v], color=C_A, ls="-", marker="^", ms=9, lw=3, label="Supervised (end to end)")
        ns = sorted(enc["zi_pca"])
        ax.plot(ns, [median(enc["zi_pca"][n]) for n in ns], color="k", ls=":", marker="D", ms=7, lw=3, label="Unaligned $z_i$")
        for label, cols, col, ls, mk in ARMS:
            ns = sorted(enc[cols[0]])
            seeds = [[median(enc[c][n]) for n in ns] for c in cols]
            assert all(len(enc[c][n]) == 30 for c in cols for n in ns), (t, label, "expected 3 probe seeds x 10 draws")
            lo, hi, mu = (list(map(f, zip(*seeds))) for f in (min, max, lambda x: sum(x) / 3))
            ax.fill_between(ns, lo, hi, color=col, alpha=0.2, lw=0)
            ax.plot(ns, mu, color=col, ls=ls, marker=mk, ms=8, lw=3, mfc=col if ls == "-" else "white", mew=2, label=label)
            print(t, label, " ".join(f"{n}:{m:.3f}" for n, m in zip(ns, mu)), flush=True)
        ax.set_xscale("log"); ax.set_ylim(0, None); ax.set_title(title, pad=10); ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes:
        ax.set_xlabel("Number of labels")
    axes[0].set_ylabel(r"$R^2$ (sky-test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.2), columnspacing=1.4, handlelength=2.6)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_ladder_row.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / "fig_ladder_row.png")
