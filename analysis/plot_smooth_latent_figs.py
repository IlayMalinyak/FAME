"""Figures for the with/without L_smooth latent comparison. Reads only the outputs of
analysis/smooth_latent_compare.py and analysis/smooth_latent_eps_graph.py; computes nothing new.

  fig1_graph        training-graph Dirichlet energy ratio, four arms
  fig2_fame_same    FAME vs FAME without L_smooth: ridge, Toeplitz, latent-kNN, CKA against seed twins
  fig3_geometry     unfactorized JEPA with/without L_smooth: participation ratio, kurtosis, CKA to FAME
  table_unfactorized_probes.md   the ridge numbers of the same two arms (token and full latent)
  fig4_umap         pooled shared token, four arms, coloured by Teff and logg
  fig5_retrieval    same-star retrieval between surveys (the one metric L_smooth degrades inside FAME)

The [Fe/H] lattice and [Fe/H] kNN differences are left out of fig2 (they are in print.txt).
Points and bars are the mean of three seeds; whiskers span min to max of the seeds.

    python analysis/plot_smooth_latent_figs.py DIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.compare_supervision_regimes import PUB_RC, _lighten   # noqa: E402
from util.paths import FAME_OUT  # noqa: E402

D = Path(sys.argv[1]); OUT = D / "figs"; OUT.mkdir(exist_ok=True)
RC = {**PUB_RC, "font.size": 18, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
      "mathtext.default": "bf", "axes.labelsize": 21, "axes.titlesize": 20, "xtick.labelsize": 17,
      "ytick.labelsize": 17, "legend.fontsize": 17, "axes.spines.top": False, "axes.spines.right": False}
C_F, C_V, C_A = "#264653", "#6c757d", "#E76F51"
# "Vanilla" renamed so the label says what differs from FAME (no shared/residual factorization).
ARM = dict(vanilla=("Unfactorized\nJEPA", C_V, False), vanilla_smooth=("Unfactorized\nJEPA + $L_{smooth}$", C_V, True),
           nosmooth=("FAME\nno $L_{smooth}$", C_F, False), fame=("FAME", C_F, True))
LAB = dict(teff=r"$T_{eff}$", logg=r"$\log g$", feh="[Fe/H]", logprot=r"$P_{rot}$", age="age", activity=r"$R'_{HK}$", vsini=r"$v\sin i$")
MOD = dict(lamost="LAMOST", apogee="APOGEE", galah="GALAH", gaia="Gaia", kepler_lc="Kepler", tess_lc="TESS")

T = pd.read_csv(D / "metrics_long.csv").dropna(subset=["value"])
G = T.groupby(["metric", "arm"])["value"].agg(["mean", "min", "max"])
E = pd.read_csv(D / "eps_graph.csv")
has = lambda m, a: (m, a) in G.index


def bar(ax, x, arm, mean, lo, hi, w=0.7, label=None):
    name, col, solid = ARM[arm]
    ax.bar(x, mean, w, color=col if solid else _lighten(col), edgecolor=col, linewidth=1.6,
           hatch=None if solid else "///", label=label)
    ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color="k", capsize=5, lw=1.8)


def grid(ax):
    ax.grid(axis="y", ls="--", alpha=0.4); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); print("wrote", OUT / f"{name}.png")


with plt.rc_context(RC):
    # fig1: the graph
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    for i, arm in enumerate(ARM):
        r = E.loc[E.arm == arm, "ratio"]
        bar(ax, i, arm, r.mean(), r.min(), r.max())
        ax.plot(np.full(len(r), i) + np.linspace(-0.15, 0.15, len(r)), r, "o", color="k", ms=6, zorder=5)
        ax.text(i, r.max() + 0.03, f"{r.mean():.2f}", ha="center", fontsize=20)
    ax.axhline(1.0, color=C_A, ls="--", lw=2.5); ax.text(3.45, 1.015, "no graph structure", color=C_A, ha="right", fontsize=18)
    ax.set_xticks(range(4)); ax.set_xticklabels([v[0] for v in ARM.values()]); ax.set_ylim(0, 1.12)
    ax.set_ylabel("Graph energy / permuted graph"); grid(ax)
    ax.set_title(r"Training $(T_{eff},\ \log g)$ graph, held-out stars", pad=14)
    save(fig, "fig1_graph")

    # fig2: inside FAME the other metrics do not move
    def scatter(ax, keys, marker, col, label):
        k = [m for m in keys if has(m, "fame") and has(m, "nosmooth")]
        x, y = G.loc[[(m, "nosmooth") for m in k]], G.loc[[(m, "fame") for m in k]]
        ax.errorbar(x["mean"], y["mean"], xerr=[x["mean"] - x["min"], x["max"] - x["mean"]],
                    yerr=[y["mean"] - y["min"], y["max"] - y["mean"]], fmt=marker, color=col, ms=11, mec="k", mew=0.8,
                    lw=1.3, capsize=0, label=label, alpha=0.9)

    def diag(ax, lo, hi, title):
        ax.plot([lo, hi], [lo, hi], color=C_A, ls="--", lw=2.2, zorder=0); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal"); ax.set_xlabel("FAME no $L_{smooth}$"); ax.set_ylabel("FAME"); ax.set_title(title, pad=12)
        ax.grid(ls="--", alpha=0.4); ax.legend(loc="lower right", frameon=False, handletextpad=0.2)

    fig, ax = plt.subplots(2, 2, figsize=(14, 13.5), gridspec_kw=dict(wspace=0.3, hspace=0.38)); ax = ax.ravel()
    for s, mk, col in (("full", "o", C_F), ("shared", "s", C_V), ("residual", "^", C_A)):
        scatter(ax[0], [f"ridge/{s}/{t}" for t in LAB], mk, col, s)
        scatter(ax[2], [f"knn/{s}/knn_r2_{t}" for t in LAB if t != "feh"], mk, col, s)
    diag(ax[0], 0.4, 1.0, "Linear probe $R^2$"); diag(ax[2], 0.1, 1.0, "Latent-kNN $R^2$")
    scatter(ax[1], [f"toep/teff:{m}/r2" for m in MOD], "o", C_F, r"$T_{eff}$ lattice")
    scatter(ax[1], [f"toep/logg:{m}/r2" for m in MOD], "s", C_V, r"$\log g$ lattice")
    scatter(ax[1], ["toep/fig1/r2"], "*", C_A, "pooled (Fig. 1)")
    diag(ax[1], 0.45, 1.0, "Toeplitz $R^2$")
    for j, s in enumerate(("shared", "full")):
        K = pd.read_csv(D / f"cka_{s}.csv", index_col=0)
        f, n = [c for c in K if c.startswith("fame_")], [c for c in K if c.startswith("nosmooth_")]
        twin = np.r_[[K.loc[a, b] for a in f for b in f if a < b], [K.loc[a, b] for a in n for b in n if a < b]]
        cross = K.loc[f, n].values.ravel()
        for x, v, col, hatch, lb in ((j - 0.2, twin, C_V, None, "seed twins"), (j + 0.2, cross, C_F, None, "with vs without")):
            ax[3].bar(x, v.mean(), 0.38, color=col, edgecolor="k", label=lb if j == 0 else None)
            ax[3].errorbar(x, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], color="k", capsize=5, lw=1.8)
    ax[3].set_xticks([0, 1]); ax[3].set_xticklabels(["shared", "full"]); ax[3].set_ylim(0, 1.18); ax[3].set_ylabel("Linear CKA")
    ax[3].set_title("Similarity of the spaces", pad=12); ax[3].legend(frameon=False, loc="upper left"); grid(ax[3])
    save(fig, "fig2_fame_same")

    # table: the probe panels of fig3 as a table
    cell = lambda m, arm: "%.3f ± %.3f" % (G.loc[(m, arm), "mean"], (G.loc[(m, arm), "max"] - G.loc[(m, arm), "min"]) / 2)
    cols = [(s_, arm) for s_ in ("shared", "full") for arm in ("vanilla", "vanilla_smooth", "fame")]
    rows = ["| target | " + " | ".join(("pooled token" if s_ == "shared" else "full latent") + ", " + ARM[arm][0].replace("\n", " ") for s_, arm in cols) + " |",
            "|---" * (len(cols) + 1) + "|"]
    rows += ["| %s | " % t + " | ".join(cell(f"ridge/{s_}/{t}", arm) for s_, arm in cols) + " |" for t in LAB]
    (OUT / "table_unfactorized_probes.md").write_text("Linear probe R2, mean ± half-range of three seeds.\n\n" + "\n".join(rows) + "\n")

    # fig3: geometry of the pooled token without factorization
    fig, ax = plt.subplots(figsize=(10, 6.8)); ax = {2: ax}
    K = pd.read_csv(D / "cka_shared.csv", index_col=0); f = [c for c in K if c.startswith("fame_")]
    kurt = lambda arm: G.loc[(f"gauss/{arm}/median_kurtosis", arm)]
    cka_f = lambda arm: K.loc[[c for c in K if c.rsplit("_s", 1)[0] == arm], f].values.ravel()
    trio = [("Participation\nratio / 40", lambda a: G.loc[("pr/shared", a)] / 40),
            ("Excess\nkurtosis", kurt),
            ("CKA to\nFAME", lambda a: pd.Series(dict(mean=cka_f(a).mean(), min=cka_f(a).min(), max=cka_f(a).max())))]
    for i, (name, fn) in enumerate(trio):
        for dx, arm in ((-0.2, "vanilla"), (0.2, "vanilla_smooth")):
            g = fn(arm); bar(ax[2], i + dx, arm, g["mean"], g["min"], g["max"], w=0.38, label=ARM[arm][0].replace("\n", " ") if i == 0 else None)
            ax[2].text(i + dx, g["max"] + 0.03, f"{g['mean'] * (40 if i == 0 else 1):.{0 if i == 0 else 2}f}", ha="center", fontsize=17)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([t[0] for t in trio]); ax[2].set_title("Geometry of the pooled token", pad=12)
    ax[2].set_ylim(0, 1.65); ax[2].legend(frameon=False, loc="upper right"); grid(ax[2])
    save(fig, "fig3_geometry")

    # fig5: same-star retrieval
    pairs = sorted({m.split("/")[1] for m in T.metric if m.startswith("retr/")})
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for i, p in enumerate(pairs):
        for dx, arm in zip((-0.3, -0.1, 0.1, 0.3), ARM):
            g = G.loc[(f"retr/{p}", arm)]
            bar(ax, i + dx, arm, g["mean"], g["min"], g["max"], w=0.2, label=ARM[arm][0].replace("\n", " ") if i == 0 else None)
    ax.set_yscale("log"); ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([" -\n".join(MOD[x] for x in p.split("-")) for p in pairs])
    ax.set_ylabel("Median rank of the same star / N"); ax.set_title("Same-star retrieval between surveys (lower is better)", pad=12)
    ax.legend(frameon=False, ncol=4, loc="upper left", columnspacing=1.0, handlelength=1.3); ax.set_ylim(3e-3, 1.5); grid(ax)
    save(fig, "fig5_retrieval")

    # fig4: UMAP (display only). Star subset = the first draw of smooth_latent_compare.py (default_rng(0)).
    d = np.load(Path(FAME_OUT) / "multimodal_alignment/logs/fame/features_permod/features_test.npz", allow_pickle=True)
    cat = dict(zip([str(s) for s in d["catalog_labels"]], d["catalog"].T))
    sub = np.sort(np.random.default_rng(0).choice(len(d["star_ids"]), 40000, replace=False))
    fig, ax = plt.subplots(2, 4, figsize=(26, 12.5), gridspec_kw=dict(wspace=0.04, hspace=0.08))
    for j, arm in enumerate(ARM):
        U = np.load(D / f"umap_{arm}_shared.npy"); assert len(U) == len(sub)
        for i, (t, cm) in enumerate((("teff", "magma_r"), ("logg", "viridis"))):
            y = cat[t][sub]; ok = np.isfinite(y)
            sc = ax[i, j].scatter(U[ok, 0], U[ok, 1], c=y[ok], s=1.2, cmap=cm, rasterized=True, linewidths=0,
                                  vmin=np.percentile(y[ok], 1), vmax=np.percentile(y[ok], 99))
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values(): sp.set_visible(False)
            if i == 0: ax[i, j].set_title(ARM[arm][0].replace("\n", " "), fontsize=24, pad=10)
            if j == 3:
                cb = fig.colorbar(sc, ax=ax[i, :], fraction=0.012, pad=0.01); cb.set_label(LAB[t] + (" [K]" if t == "teff" else ""), fontsize=24)
                cb.ax.tick_params(labelsize=18)
    save(fig, "fig4_umap")
