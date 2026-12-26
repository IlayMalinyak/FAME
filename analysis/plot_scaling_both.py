#!/usr/bin/env python3
"""The two encoder-scaling experiments in one two-panel layout each (left and middle
panels of spectra_scaling_apogee, no compute panel; Kepler the same).
  spectra_scaling_2p:  APOGEE spectra encoder scan (src/model_selection.py, scaling_results.csv, 12 cells):
                       (a) test loss vs parameters N, one curve per training-set size, power law on the largest;
                       (b) test loss vs training stars D, one curve per model size, power law on the largest.
  kepler_scaling_2p:   Kepler light-curve encoder N x D grid (phases 1+2, kepler_scaling_grid_rows.csv): same two
                       panels, test pinball loss at 20 epochs; no released-checkpoint marker.
Loss definitions differ between
the two experiments (spectra: 0.5 recon MSE + 0.5 SNR-weighted CQR, per-cell test split; Kepler: unweighted pinball on
Prot / log g / K-mag, common seeded test split), so y axes compare within a figure only. Kepler w=1.0 ran at batch 16
vs 64 (4x optimizer steps per epoch).
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path

from util.paths import FAME_OUT

PUB_RC = {'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.unicode_minus': False, 'font.size': 16,
          'axes.titlesize': 18, 'axes.labelsize': 18, 'xtick.labelsize': 14, 'ytick.labelsize': 15,
          'legend.fontsize': 12, 'axes.linewidth': 1.2, 'xtick.major.size': 5, 'ytick.major.size': 5,
          'xtick.major.width': 1.2, 'ytick.major.width': 1.2}
OUT = Path(FAME_OUT) / "figs"; OUT.mkdir(parents=True, exist_ok=True)
KD = Path("logs/kepler_scale/ista_results/results"); BASE = "#264653"; ORANGE = "#E76F51"


def _lighten(h, f):
    h = h.lstrip('#'); r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return '#%02x%02x%02x' % tuple(int(c + (255 - c) * f) for c in (r, g, b))


def fit(x, y):
    b, a = np.polyfit(np.log(x), np.log(y), 1); return b, np.exp(a)


def style(ax, xlabel, logy=True):
    ax.set_xscale("log"); ax.set_xlabel(xlabel)
    if logy: ax.set_yscale("log")
    ax.grid(axis="y", ls="--", alpha=0.4); [ax.spines[s].set_visible(False) for s in ("top", "right")]


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(OUT / f"{name}.{ext}", dpi=250)
    print("[fig]", OUT / f"{name}.png")


# ---------------- spectra ----------------
sp = pd.read_csv("scaling_experiments/scaling_results.csv")
sp = sp[(sp.model_name == "SpectralViT") & (sp.model_scale >= 0.125)].groupby(["num_params", "num_samples"], as_index=False).test_loss.mean()
sizes = sorted(sp.num_params.unique()); datas = sorted(sp.num_samples.unique())
col_size = {p: _lighten(BASE, f) for p, f in zip(sizes, [0.65, 0.35, 0.0])}
col_data = {d: _lighten(ORANGE, f) for d, f in zip(datas, [0.6, 0.4, 0.2, 0.0])}
with plt.rc_context(PUB_RC):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    a = ax[0]
    for d, g in sp.groupby("num_samples"):
        g = g.sort_values("num_params"); a.plot(g.num_params, g.test_loss, "o-", color=col_data[d], lw=1.8, ms=7, label=f"{d/1e3:.0f}k stars")
    big = sp[sp.num_samples == datas[-1]]; b, A = fit(big.num_params, big.test_loss); x = np.logspace(5, 6.9, 50)
    a.plot(x, A * x ** b, "--", color="#333", lw=1.2); a.text(0.03, 0.05, rf"$L \propto N^{{{b:.2f}}}$ ({datas[-1]/1e3:.0f}k stars)", transform=a.transAxes, fontsize=13)
    a.set_ylabel("Test loss"); a.legend(frameon=False, loc="upper right"); style(a, "Parameters $N$")
    a = ax[1]
    for p, g in sp.groupby("num_params"):
        g = g.sort_values("num_samples"); a.plot(g.num_samples, g.test_loss, "s-", color=col_size[p], lw=1.8, ms=7, label=f"{p/1e6:.2f} M params")
    big = sp[sp.num_params == sizes[-1]]; b, A = fit(big.num_samples, big.test_loss); x = np.logspace(4.2, 5.6, 50)
    a.plot(x, A * x ** b, "--", color="#333", lw=1.2); a.text(0.03, 0.05, rf"$L \propto D^{{{b:.2f}}}$ ({sizes[-1]/1e6:.1f} M)", transform=a.transAxes, fontsize=13)
    a.legend(frameon=False, loc="upper right"); style(a, "Training stars $D$")
    save(fig, "spectra_scaling_2p")

# ---------------- Kepler (N x D grid, analysis/kepler_scale_grid_readout.py) ----------------
kg = pd.read_csv(KD / "kepler_scaling_grid_rows.csv"); kg = kg[kg.width != "paper"]
kg["D"] = kg.train_frac * 155160   # nominal training rows (train_frac x the 155,160-star split); exact rows differ by a dropped partial batch
ksizes = sorted(kg.n_params.unique()); kdatas = sorted(kg.D.unique())
kcol_size = {p: _lighten(BASE, f) for p, f in zip(ksizes, [0.65, 0.45, 0.22, 0.0])}
kcol_data = {d: _lighten(ORANGE, f) for d, f in zip(kdatas, [0.6, 0.4, 0.2, 0.0])}
with plt.rc_context(PUB_RC):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    a = ax[0]
    for d, g in kg.groupby("D"):
        g = g.sort_values("n_params"); a.plot(g.n_params, g.pinball_mean, "o-", color=kcol_data[d], lw=1.8, ms=7, label=f"{d/1e3:.0f}k stars")
    big = kg[kg.D == kdatas[-1]]; b, A = fit(big.n_params, big.pinball_mean); x = np.logspace(6.1, 8.4, 50)
    a.plot(x, A * x ** b, "--", color="#333", lw=1.2); a.text(0.03, 0.05, rf"$L \propto N^{{{b:.2f}}}$ ({kdatas[-1]/1e3:.0f}k stars)", transform=a.transAxes, fontsize=13)
    a.set_ylabel("Test loss"); a.legend(frameon=False, loc="upper right"); style(a, "Parameters $N$")
    a = ax[1]
    for p, g in kg.groupby("n_params"):
        g = g.sort_values("D"); a.plot(g.D, g.pinball_mean, "s-", color=kcol_size[p], lw=1.8, ms=7, label=f"{p/1e6:.1f} M params")
    big = kg[kg.n_params == ksizes[-1]]; b, A = fit(big.D, big.pinball_mean); x = np.logspace(4.1, 5.4, 50)
    a.plot(x, A * x ** b, "--", color="#333", lw=1.2); a.text(0.03, 0.05, rf"$L \propto D^{{{b:.2f}}}$ ({ksizes[-1]/1e6:.0f} M)", transform=a.transAxes, fontsize=13)
    a.legend(frameon=False, loc="upper right"); style(a, "Training stars $D$")
    for a in ax:
        a.set_yticks([0.015, 0.02, 0.025, 0.03]); a.set_yticklabels([f"{v:.3f}" for v in a.get_yticks()]); a.minorticks_off()
    save(fig, "kepler_scaling_2p")

# ---------------- Kepler, four panels: loss row + mean label R2 row, layout of tess_lc_scaling_final ----------------
kg["r2_mean"] = kg[["r2_Prot", "r2_logg", "r2_kmag_abs"]].mean(axis=1)   # unweighted mean over the 3 labels, same stars as pinball_mean
with plt.rc_context(PUB_RC):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.6), sharex="col")
    for r, (col, ylab) in enumerate([("pinball_mean", "Test loss"), ("r2_mean", "Mean label $R^2$")]):
        for d, g in kg.groupby("D"):
            g = g.sort_values("n_params"); ax[r, 0].plot(g.n_params, g[col], "o-", color=kcol_data[d], lw=1.8, ms=7, label=f"{d/1e3:.0f}k stars")
        for p, g in kg.groupby("n_params"):
            g = g.sort_values("D"); ax[r, 1].plot(g.D, g[col], "s-", color=kcol_size[p], lw=1.8, ms=7, label=f"{p/1e6:.1f} M params")
        ax[r, 0].set_ylabel(ylab)
        for a, xl in zip(ax[r], ("Encoder parameters $N$", "Training stars $D$")): style(a, xl if r else "", logy=(r == 0))
    big = kg[kg.D == kdatas[-1]]; b, A = fit(big.n_params, big.pinball_mean); x = np.logspace(6.1, 8.4, 50)
    ax[0, 0].plot(x, A * x ** b, "--", color="#333", lw=1.2); ax[0, 0].text(0.03, 0.05, rf"$L \propto N^{{{b:.2f}}}$ ({kdatas[-1]/1e3:.0f}k stars)", transform=ax[0, 0].transAxes, fontsize=13)
    big = kg[kg.n_params == ksizes[-1]]; b, A = fit(big.D, big.pinball_mean); x = np.logspace(4.1, 5.4, 50)
    ax[0, 1].plot(x, A * x ** b, "--", color="#333", lw=1.2); ax[0, 1].text(0.03, 0.05, rf"$L \propto D^{{{b:.2f}}}$ ({ksizes[-1]/1e6:.0f} M)", transform=ax[0, 1].transAxes, fontsize=13)
    for a in ax[0]:
        a.set_yticks([0.015, 0.02, 0.025, 0.03]); a.set_yticklabels([f"{v:.3f}" for v in a.get_yticks()]); a.minorticks_off()
        a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "kepler_scaling_4p")

# ---------------- spectra, four panels: loss row + validation accuracy row ----------------
# val_acc is NOT R2: MaskedRegressorTrainer.eval_batch counts |median prediction - y| < 0.1 * y in normalised label units
# (Teff, log g, [Fe/H]), on each cell's own validation split. No R2 or predictions were saved for this scan.
# last-epoch val_acc, to match test_loss, which is scored after the last epoch.
raw = pd.read_csv("scaling_experiments/scaling_results.csv"); raw = raw[(raw.model_name == "SpectralViT") & (raw.model_scale >= 0.125)]
raw["val_acc"] = [json.load(open(f"logs/scaling_logs_apogee/SpectralViT_scale_{m:.3f}_data_{d:.3f}.json"))["val_acc"][-1] for m, d in zip(raw.model_scale, raw.data_scale)]
sp4 = raw.groupby(["num_params", "num_samples"], as_index=False)[["test_loss", "val_acc"]].mean()
assert len(sp4) == 12, len(sp4)
with plt.rc_context(PUB_RC):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.6), sharex="col")
    for r, (col, ylab) in enumerate([("test_loss", "Test loss"), ("val_acc", "Validation accuracy (within 10%)")]):
        for d, g in sp4.groupby("num_samples"):
            g = g.sort_values("num_params"); ax[r, 0].plot(g.num_params, g[col], "o-", color=col_data[d], lw=1.8, ms=7, label=f"{d/1e3:.0f}k stars")
        for p, g in sp4.groupby("num_params"):
            g = g.sort_values("num_samples"); ax[r, 1].plot(g.num_samples, g[col], "s-", color=col_size[p], lw=1.8, ms=7, label=f"{p/1e6:.2f} M params")
        ax[r, 0].set_ylabel(ylab)
        for a, xl in zip(ax[r], ("Encoder parameters $N$", "Training stars $D$")): style(a, xl if r else "", logy=(r == 0))
    big = sp4[sp4.num_samples == datas[-1]]; b, A = fit(big.num_params, big.test_loss); x = np.logspace(5, 6.9, 50)
    ax[0, 0].plot(x, A * x ** b, "--", color="#333", lw=1.2); ax[0, 0].text(0.03, 0.05, rf"$L \propto N^{{{b:.2f}}}$ ({datas[-1]/1e3:.0f}k stars)", transform=ax[0, 0].transAxes, fontsize=13)
    big = sp4[sp4.num_params == sizes[-1]]; b, A = fit(big.num_samples, big.test_loss); x = np.logspace(4.2, 5.6, 50)
    ax[0, 1].plot(x, A * x ** b, "--", color="#333", lw=1.2); ax[0, 1].text(0.03, 0.05, rf"$L \propto D^{{{b:.2f}}}$ ({sizes[-1]/1e6:.1f} M)", transform=ax[0, 1].transAxes, fontsize=13)
    for a in ax[0]: a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "spectra_scaling_4p")
    print(sp4.pivot(index="num_params", columns="num_samples", values="val_acc").round(3))
    print(raw.groupby(["num_params", "num_samples"]).size().unstack())
