"""HR-diagram view of the L_smooth graph: the HR diagram coloured by pooled features.

Three figures, one panel per arm, seed 1, sky-test stars. z = masked mean of the shared tokens over the 7 slots
(the pooling of the training loss, option_c.py). c (min-max Teff, logg) and eps come from the density artifact.

  fig6_hr_rgb       each star coloured by the first three PCs of its pooled token (PC -> R, G, B).
                    PCs are fitted per arm, so colours do not match across panels; only their smoothness does.
  fig7_hr_energy    local graph energy: kernel-weighted mean |z_i - z_j|^2 over the eps-graph neighbours of
                    star i, divided by the mean |z_a - z_b|^2 over random pairs. 1 = HR neighbours are no closer
                    in the latent than random stars. High = the latent separates stars that are HR twins.
  fig8_hr_nbrdist   the opposite direction: median HR distance (in eps) from star i to its 8 nearest latent
                    neighbours. High = the latent calls stars similar that are far apart on the HR diagram.

N_SUB random stars, neighbours searched inside that subsample only; the kernel is the training
one (Gaussian, cut at 3 eps) without the 1/(q_a q_b) density weights, which cancel poorly per star.

    python analysis/plot_smooth_hr.py --out DIR --run arm:RUN ...
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.compare_supervision_regimes import PUB_RC                   # noqa: E402
from analysis.smooth_latent_compare import SLOTS, load                    # noqa: E402
from analysis.smooth_latent_eps_graph import DENSITY                      # noqa: E402

N_SUB, K = 30000, 8
NAME = dict(vanilla="Unfactorized JEPA", vanilla_smooth="Unfactorized JEPA + $L_{smooth}$",
            nosmooth="FAME no $L_{smooth}$", fame="FAME")
RC = {**PUB_RC, "font.size": 18, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
      "mathtext.default": "bf", "font.serif": ["DejaVu Serif"], "axes.labelsize": 22, "axes.titlesize": 21, "xtick.labelsize": 17, "ytick.labelsize": 17}

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
d = np.load(DENSITY); eps = float(d["eps"]); order = np.argsort(d["star_ids"]); tid = d["star_ids"][order]

res, sub = {}, None
for spec in a.run:
    arm, run = spec.split(":", 1)
    fe = load(run)
    if sub is None:
        ids = fe["ids"]; pos = np.clip(np.searchsorted(tid, ids), 0, len(tid) - 1); hit = tid[pos] == ids
        c_all = d["c"][order][pos].astype(np.float64)
        ok = np.where(hit & np.isfinite(c_all).all(1))[0]
        sub = np.sort(np.random.default_rng(0).choice(ok, N_SUB, replace=False)); c = c_all[sub]
        teff, logg = (fe["cat"][sub, fe["labels"].index(t)] for t in ("teff", "logg"))
        hr_d, hr_i = NearestNeighbors(radius=3 * eps).fit(c).radius_neighbors(c)
    assert np.array_equal(fe["ids"], ids)
    cnt = sum(fe["M"][m] for m in SLOTS)[:, None]
    z = (sum(np.where(fe["M"][m][:, None], fe["S"][m], 0.0) for m in SLOTS) / np.maximum(cnt, 1))[sub].astype(np.float64)
    zc = z - z.mean(0)
    glob = 2 * (zc ** 2).sum(1).mean()                       # mean |z_a - z_b|^2 over random pairs
    e = np.full(N_SUB, np.nan)
    for i in range(N_SUB):
        j = hr_i[i][hr_i[i] != i]
        if len(j):
            w = np.exp(-hr_d[i][hr_i[i] != i] ** 2 / (2 * eps * eps))
            e[i] = (w * ((z[j] - z[i]) ** 2).sum(1)).sum() / w.sum() / glob
    nn = NearestNeighbors(n_neighbors=K + 1).fit(z).kneighbors(z, return_distance=False)[:, 1:]
    nd = np.median(np.linalg.norm(c[nn] - c[:, None], axis=2), 1) / eps
    pc = zc @ np.linalg.svd(zc, full_matrices=False)[2][:3].T
    lo, hi = np.percentile(pc, [1, 99], axis=0)
    res[arm] = dict(e=e, nd=nd, rgb=np.clip((pc - lo) / (hi - lo), 0, 1))
    print(f"{arm}: local energy ratio median {np.nanmedian(e):.3f} mean {np.nanmean(e):.3f}; "
          f"latent-neighbour HR distance median {np.median(nd):.2f} eps, frac > 3 eps {(nd > 3).mean():.3f}", flush=True)
np.savez(OUT / "hr_maps.npz", teff=teff, logg=logg, **{f"{k}_{arm}": v for arm, r in res.items() for k, v in r.items()})


def panels(name, draw, cbar_label=None):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, len(res), figsize=(6.2 * len(res), 6.6), sharey=True, gridspec_kw=dict(wspace=0.05))
        for x, arm in zip(ax, res):
            m = draw(x, res[arm])
            x.set_xlim(7300, 3600); x.set_ylim(5.0, 0.8); x.set_title(NAME[arm], pad=10); x.set_xlabel(r"$T_{eff}$ [K]")
            x.set_xticks([7000, 6000, 5000, 4000])
        ax[0].set_ylabel(r"$\log g$")
        if cbar_label:
            cb = fig.colorbar(m, ax=list(ax), fraction=0.015, pad=0.01); cb.set_label(cbar_label, fontsize=21)
        fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig); print("wrote", OUT / f"{name}.png")


perm = np.random.default_rng(1).permutation(N_SUB)           # draw order, so no population hides another
hexkw = dict(gridsize=70, extent=(3600, 7300, 0.8, 5.0), mincnt=3, linewidths=0, rasterized=True)
panels("fig6_hr_rgb", lambda x, r: x.scatter(teff[perm], logg[perm], c=r["rgb"][perm], s=3, linewidths=0, rasterized=True))
panels("fig7_hr_energy", lambda x, r: x.hexbin(teff, logg, C=r["e"], reduce_C_function=np.nanmedian, cmap="magma",
                                               vmin=0, vmax=1, **hexkw), "Local graph energy / random pairs")
panels("fig8_hr_nbrdist", lambda x, r: x.hexbin(teff, logg, C=r["nd"], reduce_C_function=np.median, cmap="viridis",
                                                norm=matplotlib.colors.LogNorm(0.3, 30), **hexkw),
       r"HR distance to latent neighbours [$\epsilon$]")
