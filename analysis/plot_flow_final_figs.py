"""Final figures for the cross-modal spectral flow (astro_perceiver_total run).

1. fig_flow_dust.png — the flow's one irreplaceable capability: it RENDERS the
   interstellar absorption spectrum from Gaia astrometry. High-minus-low
   extinction composite of confound-residualised spectra at the two strongest
   diffuse interstellar bands, replicated on both surveys:
     GALAH  DIB λ5780.5  (split on A_Ks)
     APOGEE DIB λ15272.4 (split on SFD E(B−V))
   The REAL spectra show the DIB; the latent-conditioned arm reproduces it;
   the params-only arm (zero astrometry) cannot. The latent arm here is `both`
   = FAME latent + the parameter block (the NESTED arm), so the DIB is what the
   latent adds ON TOP of bulk parameters. The parameter block is
   teff/logg/feh/alpha for GALAH and teff/logg/feh for APOGEE.

2. fig_flow_ba.png — the one real element signal, Ba II, and its mechanism:
   left  = nested evidence: partial corr(EW, [Ba/Fe] | teff,logg,feh,α) for the
           params-only arm, the latent arm, and the TRUE spectrum (ceiling),
           bootstrap CIs over test stars (the result is latent − params).
   right = per-modality ridge ablation of the [Ba/Fe] signal in the flow's
           conditioning: each residual block ALONE, and the full conditioning
           minus that block. Gaia (astrometry/kinematics) and TESS light curves
           carry the signal without any spectrum -> age + Galactic population,
           not line reading.

Outputs -> $FINAL_FIGS_DIR (default $FAME_DATA/multimodal_astro/plots/final_figs/, PNG 300 dpi)
Numbers  -> multimodal_alignment/logs/align_astro_perceiver_total/flow_galah/
            ba_evidence_numbers.csv
Run with PYTHONPATH=<repo root>.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from multimodal_alignment.analysis.flow_line_eval import (
    FLOW, apogee_wave, ew_group, load_labels, partial_corr)
from multimodal_alignment.analysis.flow_plot_arms import differential, side_table
from util.paths import FAME_DATA

OUT_DIR = Path(os.environ.get("FINAL_FIGS_DIR",
                    f"{FAME_DATA}/multimodal_astro/plots/final_figs"))
SEED = 0
NBOOT = 4000

INK, MUTED = "#1f2937", "#9ca3af"
C_MODEL, C_PARAMS, C_TRUE = "#2563eb", "#b45309", INK

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "figure.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.18,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 15, "axes.labelweight": "bold",
    "axes.titlesize": 14, "axes.titleweight": "bold",
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})

# survey -> (both/model arm, params arm, DIB line, split column, x label, window
#            half-width, in-window coverage gate)
# 🔑 `plist` is the ACTUAL parameter block of each survey's sweep and differs
# between them: scripts/rerun_downstream.sh launches GALAH with
# PCOLS=teff,logg,feh,alpha (`a` sweep) and APOGEE with teff,logg,feh (`k`
# sweep) — the checkpoints confirm it (cemb in-dim 1034 vs 1030, 1033 vs 1030).
# Spelling one shared list in the legend mislabels the other panel.
DUST = {
    "galah": dict(model="aboth", params="aparams", line=5780.5, col="a_ks",
                  xlabel=r"$A_{Ks}$", half=9.0, cov=0.95,
                  title=r"GALAH — DIB $\lambda$5780",
                  plist=r"params: $T_{\rm eff}$/logg/[Fe/H]/$\alpha$"),
    "apogee": dict(model="kboth", params="kparams", line=15272.4, col="SFD_EBV",
                   xlabel=r"$E(B{-}V)$", half=12.0, cov=0.75,
                   title=r"APOGEE — DIB $\lambda$15273",
                   plist=r"params: $T_{\rm eff}$/logg/[Fe/H]"),
}
BA = dict(lines=[5853.7, 6496.9], lw=0.9, cont=4.5)
BLOCKS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia"]  # cond residual order
D_SH, D_RES = 64, 192


def load_eval(target: str, arm: str):
    return np.load(FLOW / f"flow_{target}" / f"flow_eval_{arm}.npz",
                   allow_pickle=True)


def wave_of(target: str, npix: int) -> np.ndarray:
    if target == "apogee":
        return apogee_wave(npix)
    return np.load(FLOW / f"flow_{target}" / "wave.npy").astype(np.float64)


# --------------------------------------------------------------- fig 1: dust
def dust_fig(true_band: bool = False, suptitle: bool = True,
             formats: tuple = ("png",)) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for ax, (target, cfg) in zip(axes, DUST.items()):
        ev = {a: load_eval(target, cfg[a]) for a in ("model", "params")}
        A = ev["model"]
        gaia = A["gaia"].astype(np.int64)
        valid = A["valid"].astype(bool)
        wave = wave_of(target, A["true"].shape[1])
        lab = load_labels(target, gaia)
        ctl = np.stack([lab[c] for c in ("feh", "alpha", "teff", "logg")], 1)
        x = side_table(target, gaia)[cfg["col"]].to_numpy(float)

        sel = (wave >= cfg["line"] - cfg["half"]) & (wave <= cfg["line"] + cfg["half"])
        good = (np.isfinite(x) & np.isfinite(ctl).all(1)
                & (valid[:, sel].mean(1) > cfg["cov"]))
        ev_g = {k: {"true": v["true"][good], "mean": v["mean"][good]}
                for k, v in ev.items()}
        d, se, nhi, nlo = differential(ev_g, ["model", "params"], wave, sel,
                                       x[good], ctl[good], return_err=True)
        depth = {k: float(d[k][np.argmin(np.abs(wave[sel] - cfg["line"]))])
                 for k in d}
        snr = {k: abs(depth[k]) / float(se[k][np.argmin(np.abs(wave[sel] - cfg["line"]))])
               for k in d}
        print(f"[dust] {target}: high {nhi} / low {nlo} stars | line-centre "
              f"depth (S/N): " + "  ".join(f"{k} {depth[k]:+.5f} ({snr[k]:.1f}σ)"
                                           for k in ("true", "model", "params")))

        w = wave[sel]
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(cfg["line"], color=MUTED, ls=":", lw=1.1, zorder=1)
        # ±1 s.e. of the high−low difference of means, over stars — NOT a
        # per-pixel measurement error. Drawn UNDER the curves so the lines stay
        # readable.
        # 🔑 The `params` band is LOAD-BEARING and must never be dropped: it is
        # what makes "params-only renders no DIB" a real non-detection rather
        # than a merely noisy one. The `true` band is off by default (it is the
        # visually busiest and the DIB in real spectra is not what is in doubt);
        # `--true-band` restores it, and is worth doing whenever the size of the
        # true−model gap is being argued, since judging that gap needs both bands.
        bands = ("model", "params") + (("true",) if true_band else ())
        for key, col in (("true", C_TRUE), ("model", C_MODEL),
                         ("params", C_PARAMS)):
            if key in bands:
                ax.fill_between(w, d[key] - se[key], d[key] + se[key],
                                color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(w, d["true"], color=C_TRUE, lw=2.4, zorder=5,
                label="real spectra")
        # The model arm is `both` = latent + presence/SNR + the parameter block
        # appended (flow_apogee.apply_cond_mode), i.e. the NESTED arm — NOT the
        # latent alone (that is `afull`/`kfull`). Labelling it "FAME latent"
        # claims a stronger, different experiment than the one that was run.
        ax.plot(w, d["model"], color=C_MODEL, lw=2.0, alpha=0.95, zorder=4,
                label="generated: FAME latent + stellar params")
        ax.plot(w, d["params"], color=C_PARAMS, lw=2.0, alpha=0.95, zorder=3,
                label="generated: stellar params only")
        ax.set_xlabel("wavelength [Å]")
        ax.set_title(cfg["title"])
        # per-panel, because the two surveys' parameter blocks are not the same
        ax.text(0.985, 0.03, cfg["plist"], transform=ax.transAxes, ha="right",
                va="bottom", fontsize=8.5, color=MUTED)
        if ax is axes[0]:
            ax.set_ylabel("residual flux\nhigh − low extinction")
            ax.plot([], [], color=MUTED, lw=6, alpha=0.35,
                    label=(r"shaded: $\pm 1$ s.e. over stars" if true_band else
                           r"shaded: $\pm 1$ s.e. over stars (generated)"))
    # The paper's caption carries the title, so on the page it is duplicated
    # chrome; the standalone render keeps it by default.
    if suptitle:
        fig.suptitle("Interstellar Absorption Rendered from Astrometry",
                     fontsize=17, fontweight="bold", y=1.02)
    fig.tight_layout()
    # below the panels: inside the axes the legend sits on the DIB dip
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False,
               prop={"size": 11, "weight": "bold"}, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.0))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        out = OUT_DIR / f"fig_flow_dust.{ext.lstrip('.')}"
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(f"[dust] wrote {out}")
    plt.close(fig)


# --------------------------------------------------------- fig 2: Ba evidence
def _ba_ew(flux, valid, wave, dlam):
    return ew_group(flux, valid, wave, dlam, BA["lines"], BA["lw"], BA["cont"])


def _boot_partials(ews: dict, xfe, Z, rng) -> dict:
    """Point estimate + bootstrap draws of partial corr for each EW series and
    of the nested gain (model − params), resampling stars jointly."""
    n = len(xfe)
    pt = {k: partial_corr(e, xfe, Z)[0] for k, e in ews.items()}
    draws = {k: np.empty(NBOOT) for k in ews}
    for b in range(NBOOT):
        i = rng.integers(0, n, n)
        for k, e in ews.items():
            draws[k][b] = partial_corr(e[i], xfe[i], Z[i])[0]
    return pt, draws


def ba_nested(rng):
    ev_m, ev_p = load_eval("galah", "aboth"), load_eval("galah", "aparams")
    gaia = ev_m["gaia"].astype(np.int64)
    valid = ev_m["valid"].astype(bool)
    wave = wave_of("galah", ev_m["true"].shape[1])
    dlam = np.gradient(wave)
    lab = load_labels("galah", gaia)
    Z = np.stack([lab[c] for c in ("feh", "alpha", "teff", "logg")], 1)
    ba = lab["BA_FE"]

    ews = {"true": _ba_ew(ev_m["true"].astype(np.float32), valid, wave, dlam),
           "model": _ba_ew(ev_m["mean"].astype(np.float32), valid, wave, dlam),
           "params": _ba_ew(ev_p["mean"].astype(np.float32), valid, wave, dlam)}
    m = np.isfinite(ba) & np.isfinite(Z).all(1)
    for k in ews:
        m &= np.isfinite(ews[k])
    ews = {k: e[m] for k, e in ews.items()}
    pt, draws = _boot_partials(ews, ba[m], Z[m], rng)
    gain = draws["model"] - draws["params"]
    g_pt = pt["model"] - pt["params"]
    ci = np.percentile(gain, [2.5, 97.5])
    pval = float(np.mean(gain <= 0))
    print(f"[ba] n={int(m.sum())}  params={pt['params']:.3f} model={pt['model']:.3f} "
          f"true={pt['true']:.3f}  gain={g_pt:+.3f} CI95=[{ci[0]:+.3f},{ci[1]:+.3f}] "
          f"P(gain<=0)={pval:.2e}")
    return pt, draws, g_pt, ci, pval, int(m.sum())


def ba_ablation():
    """Ridge [Ba/Fe] probes on the flow conditioning: full, each residual block
    alone, and full minus each block. Fit on train, alpha picked on val,
    partial corr(pred, ba | teff,logg,feh,alpha) on the test split."""
    D = FLOW / "flow_galah"
    cond = np.load(D / "cond_concat.npy")
    meta = pd.read_parquet(D / "meta.parquet")
    gaia = meta["gaia_source_id"].to_numpy().astype(np.int64)
    lab = load_labels("galah", gaia)
    ba = lab["BA_FE"]
    Z = np.stack([lab[c] for c in ("feh", "alpha", "teff", "logg")], 1)
    ok = np.isfinite(ba) & np.isfinite(Z).all(1)
    split = meta["split"].to_numpy()
    tr, va, te = (ok & (split == s) for s in ("train", "val", "test"))
    print(f"[ablate] labelled: train {tr.sum()} val {va.sum()} test {te.sum()}")

    slices = {"full": np.arange(cond.shape[1])}
    for i, b in enumerate(BLOCKS):
        blk = np.arange(D_SH + i * D_RES, D_SH + (i + 1) * D_RES)
        slices[f"only {b}"] = blk
        slices[f"drop {b}"] = np.setdiff1d(np.arange(cond.shape[1]), blk)

    def ridge_fit_pred(cols):
        X = cond[:, cols].astype(np.float64)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        X = (X - mu) / sd
        y = ba - ba[tr].mean()
        G = X[tr].T @ X[tr]
        Xty = X[tr].T @ y[tr]
        best = (np.zeros(len(cols)), -np.inf)
        for al in (10.0, 100.0, 1000.0):
            wgt = np.linalg.solve(G + al * np.eye(len(cols)), Xty)
            r = np.corrcoef(X[va] @ wgt, y[va])[0, 1]
            if np.isfinite(r) and r > best[1]:
                best = (wgt, r)
        return X[te] @ best[0]

    rows = []
    for name, cols in slices.items():
        pred = ridge_fit_pred(cols)
        pr, n = partial_corr(pred, ba[te], Z[te])
        rows.append(dict(feature_set=name, partial=pr, n=n))
        print(f"[ablate] {name:16s} partial={pr:+.3f} (n={n})")
    return pd.DataFrame(rows)


def ba_fig(rng) -> None:
    pt, draws, g_pt, ci, pval, n = ba_nested(rng)
    ab = ba_ablation()
    ab.to_csv(FLOW / "flow_galah" / "ba_evidence_numbers.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8),
                             gridspec_kw=dict(width_ratios=[1.0, 1.25]))

    # left: nested partial-correlation bars with bootstrap 95% CIs
    ax = axes[0]
    order = ["params", "model", "true"]
    labels = [r"$T_{\rm eff}$/logg/[Fe/H]/$\alpha$" + "\nonly",
              "FAME\nlatent", "real spectrum\n(ceiling)"]
    colors = [C_PARAMS, C_MODEL, C_TRUE]
    vals = [pt[k] for k in order]
    err = np.array([[pt[k] - np.percentile(draws[k], 2.5),
                     np.percentile(draws[k], 97.5) - pt[k]] for k in order]).T
    ax.bar(range(3), vals, color=colors, width=0.62, zorder=3)
    ax.errorbar(range(3), vals, yerr=err, fmt="none", ecolor=INK,
                elinewidth=1.4, capsize=4, zorder=4)
    ax.set_xticks(range(3), labels, fontsize=10)
    ax.set_ylabel(r"partial corr(EW, [Ba/Fe] $\mid$ params)")
    ax.set_title("Generated Ba II reads real barium")
    ax.text(0.03, 0.96, f"latent − params: {g_pt:+.3f}\n"
            f"95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]",
            transform=ax.transAxes, va="top", fontsize=10.5, color=INK)

    # right: which modality carries it — ridge probes on the conditioning
    ax = axes[1]
    full = float(ab.loc[ab.feature_set == "full", "partial"].iloc[0])
    show = [b for b in BLOCKS if b != "kepler_lc"]      # kepler absent for flow stars
    only = [float(ab.loc[ab.feature_set == f"only {b}", "partial"].iloc[0])
            for b in show]
    drop = [float(ab.loc[ab.feature_set == f"drop {b}", "partial"].iloc[0])
            for b in show]
    y = np.arange(len(show))
    h = 0.36
    ax.barh(y + h / 2, only, height=h, color=C_MODEL, zorder=3,
            label="this modality alone")
    ax.barh(y - h / 2, drop, height=h, color=MUTED, zorder=3,
            label="all except this modality")
    ax.axvline(full, color=INK, ls="--", lw=1.3, zorder=4)
    ax.set_xlim(0, full * 1.16)
    ax.set_ylim(3.55, -0.75)
    ax.text(full, -0.48, "all modalities ", fontsize=9.5,
            color=INK, va="center", ha="right")
    names = {"lamost": "LAMOST spectrum", "apogee": "APOGEE spectrum",
             "gaia": "Gaia astrometry", "tess_lc": "TESS light curve"}
    ax.set_yticks(y, [names[b] for b in show], fontsize=10.5)
    ax.set_xlabel(r"partial corr(ridge pred, [Ba/Fe] $\mid$ params)")
    ax.set_title("The Ba signal is age + kinematics, not line reading")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")

    fig.suptitle("Barium from Rotation and Kinematics — "
                 "the One Element Beyond Bulk Parameters",
                 fontsize=16, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_flow_ba.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[ba] wrote {OUT_DIR / 'fig_flow_ba.png'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["dust", "ba"], default=None)
    ap.add_argument("--true-band", action="store_true",
                    help="also shade the real-spectra curve's +-1 s.e. band. Off "
                         "by default (visual clutter); turn it ON when arguing "
                         "the size of the true-model gap. The generated arms' "
                         "bands are always drawn.")
    ap.add_argument("--no-suptitle", action="store_true",
                    help="omit the embedded figure title (dust figure); the "
                         "paper supplies it in the LaTeX caption.")
    ap.add_argument("--formats", nargs="+", default=["png"], metavar="EXT",
                    help="output formats for the dust figure, e.g. --formats "
                         "png pdf. PDF is vector and is what the paper wants; "
                         "only the extension changes, so a pdf render cannot "
                         "clobber the published png.")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    if args.only in (None, "dust"):
        dust_fig(true_band=args.true_band, suptitle=not args.no_suptitle,
                 formats=tuple(args.formats))
    if args.only in (None, "ba"):
        ba_fig(rng)


if __name__ == "__main__":
    main()
