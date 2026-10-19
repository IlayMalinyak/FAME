"""Generated spectra, arm by arm — and the two differential figures that carry the result.

fig 1  EXAMPLES. Real spectrum vs each arm's generated conditional mean, 5 stars spanning [Fe/H].
       Left = whole band, right = zoom on Ba II 6496.9. Shows what the model actually draws.

fig 2  THE Ba EVIDENCE FIGURE. A single spectrum overlay CANNOT show the result: the Ba II line
       depth is overwhelmingly set by teff/logg/feh, and the element-specific part is a thin
       residual on top (that is exactly why pixel R2 — even LINES-ONLY R2 — sees only +0.008 while
       the partial correlation sees +0.076). So we plot the residual directly:
         1. regress every spectrum on the confounds (teff, logg, feh, alpha) and keep the residual;
         2. composite the residual for the HIGH-[Ba/Fe] third minus the LOW-[Ba/Fe] third.
       On the TRUE spectra this differential IS the barium line. The question the figure answers:
       does the generated differential show that line too? `both` should; `params` — which knows
       teff/logg/feh/alpha exactly but nothing about barium — must not.

fig 3  THE DUST CAUTIONARY FIGURE. Same differential, but split by EXTINCTION (A_Ks) at the
       lambda-5780 Diffuse Interstellar Band. The flow reproduces the DIB almost exactly from
       Gaia astrometry (partial-corr vs A_Ks: true +0.536, both +0.546, params +0.101) — which is
       a real cross-modal capability and a completely fake "abundance detection": it is what
       manufactured the sweep's top hit, a +0.229 "potassium" signal that is entirely interstellar.

    python -m multimodal_alignment.analysis.flow_plot_arms --target galah
Outputs -> plots/flow_lines/flow_arms_{examples,ba_evidence,dust_artifact}_<target>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_alignment.analysis.flow_line_eval import ALLSTAR, FLOW, GALAH_FITS, apogee_wave, load_labels

# dataviz reference palette (validated as a set: worst adjacent CVD dE 24.2 on light).
# Fixed slot order, never cycled. Ink is the TRUE spectrum; the three arms take slots 1 / 8 / 5.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dedddb"
# `full` (latent only, params zeroed) and `none` (everything zeroed) do NOT depend on the
# param columns, so the alpha-tagged `a` sweep and the plain `k` sweep coincide there. The
# old-encoder galah figures therefore used kfull/knone; the galahabund rerun produced the
# a-tagged names, so both spellings must resolve.
ARM = {"kfull":   dict(c="#1baf7a", label="generated — FAME latent ONLY (the real model)"),
       "afull":   dict(c="#1baf7a", label="generated — FAME latent ONLY (the real model)"),
       "anone":   dict(c="#4a3aa7", label="generated — unconditional"),
       "aboth":   dict(c="#2a78d6", label="generated — latent + Teff/logg/[Fe/H]/α"),
       "kboth":   dict(c="#2a78d6", label="generated — latent + Teff/logg/[Fe/H]"),
       "aparams": dict(c="#eb6834", label="generated — Teff/logg/[Fe/H]/α only"),
       "kparams": dict(c="#eb6834", label="generated — Teff/logg/[Fe/H] only"),
       "knone":   dict(c="#4a3aa7", label="generated — unconditional")}
CONF = ("feh", "alpha", "teff", "logg")

# Per survey: the arms that exist, the ZOOM line for the example panels, the ELEMENT whose residual
# the evidence figure composites, and the DIB used for the dust-artifact figure.
#   galah  — the alpha control (`a*`) arms exist; Ba II is the one n-capture line with real power.
#   apogee — only the `k*` arms; Ce II is UNMEASURABLE even on the TRUE spectrum (ceiling -0.12), so
#            CN/[N/Fe] is the only test line with a ceiling worth compositing. The H-band's DIB
#            lambda-15273 is the analogue of GALAH's lambda-5780.
TARGETS = {
    "galah": dict(arms=["afull", "aboth", "aparams", "anone"], zoom=6496.90, zoom_name="Ba II 6496.9 Å",
                  half=9.0, cov_min=0.95,
                  elem=dict(line=6496.90, name="Ba II 6496.9 Å", col="ba_fe", xlabel="[Ba/Fe]"),
                  dust=dict(line=5780.5, name="DIB λ5780.5 (interstellar)", col="a_ks",
                            xlabel="extinction A$_{Ks}$")),
    "apogee": dict(arms=["kfull", "kboth", "kparams", "knone"], zoom=15784.8, zoom_name="Ce II 15784.8 Å",
                   # H-band px are ~6x wider in Angstrom; and APOGEE's chip gaps cap the in-window
                   # valid fraction at ~0.83, so a galah-style 0.95 coverage cut selects NO stars.
                   half=22.0, cov_min=0.75,
                   elem=dict(line=15322.0, name="CN 15322 Å", col="N_FE", xlabel="[N/Fe]",
                             half=12.0),
                   dust=dict(line=15272.4, name="DIB λ15273 (interstellar)", col="SFD_EBV",
                             xlabel="E(B−V)", half=12.0)),
}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def residual(Y, C):
    """Y minus its linear fit on the confounds — what teff/logg/feh/alpha CANNOT explain."""
    C = np.concatenate([C, np.ones((len(C), 1))], 1)
    b, *_ = np.linalg.lstsq(C, Y, rcond=None)
    return Y - C @ b


def differential(ev, arms, wave, sel, x, ctl, lo_hi=(33, 67), return_err=False):
    """Composite residual spectrum of the HIGH-x third minus the LOW-x third, per arm + truth.
    Everything is residualised against the confounds FIRST, so what remains cannot be a
    bulk-parameter effect.

    ``return_err=True`` additionally returns the per-pixel STANDARD ERROR of that
    difference-of-means, ``sqrt(var_hi/n_hi + var_lo/n_lo)`` over stars. This is the
    uncertainty on the quantity actually plotted — NOT the flow's per-star predictive
    spread ``sigma`` (which lives in the eval npz and answers a different question).
    Without it a reader cannot tell whether the params-arm's flat line is a real
    non-detection or just a noisy one. Default False keeps every existing caller
    bit-identical."""
    lo, hi = np.percentile(x, lo_hi)
    grp_hi, grp_lo = x >= hi, x <= lo
    out, err = {}, {}
    for key in ["true"] + arms:
        S = (ev[arms[0]]["true"] if key == "true" else ev[key]["mean"]).astype(np.float32)[:, sel]
        R = residual(S, ctl)
        Rh, Rl = R[grp_hi], R[grp_lo]
        out[key] = Rh.mean(0) - Rl.mean(0)
        err[key] = np.sqrt(Rh.var(0, ddof=1) / max(len(Rh), 1)
                           + Rl.var(0, ddof=1) / max(len(Rl), 1))
    if return_err:
        return out, err, int(grp_hi.sum()), int(grp_lo.sum())
    return out, int(grp_hi.sum()), int(grp_lo.sum())


def side_table(target, gaia):
    """The [X/Fe] + extinction columns the differential figures split on, in test-star order."""
    if target == "galah":
        from astropy.table import Table
        df = Table.read(GALAH_FITS).to_pandas()
        idc = [c for c in df.columns if c.lower() == "gaiadr3_source_id"][0]
        return df.drop_duplicates(idc).set_index(idc).reindex(gaia)
    df = pd.read_csv(ALLSTAR, usecols=["GAIAEDR3_SOURCE_ID", "N_FE", "CE_FE", "SFD_EBV", "AK_TARG"])
    df = df[df.GAIAEDR3_SOURCE_ID.notna()].copy()
    df["g"] = df.GAIAEDR3_SOURCE_ID.astype(np.int64)
    df = df.drop_duplicates("g").set_index("g").reindex(gaia)
    return df.replace(-9999.0, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="galah", choices=list(TARGETS))
    ap.add_argument("--arms", default=None, help="override the survey's default arms")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=FLOW.parent.parent / "plots" / "flow_lines")
    a = ap.parse_args()
    plt = setup()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    T = TARGETS[a.target]
    arms = [s.strip() for s in a.arms.split(",")] if a.arms else T["arms"]
    D = FLOW / f"flow_{a.target}"
    ev = {m: np.load(D / f"flow_eval_{m}.npz", allow_pickle=True) for m in arms}
    A = ev[arms[0]]
    gaia = A["gaia"].astype(np.int64)
    true, valid = A["true"].astype(np.float32), A["valid"].astype(bool)
    wave = (apogee_wave(true.shape[1]) if a.target == "apogee"
            else np.load(D / "wave.npy").astype(np.float64))
    lab = load_labels(a.target, gaia)
    ctl = np.stack([lab[c] for c in CONF], 1)
    df = side_table(a.target, gaia)

    # ---------------------------------------------------------------- fig 1: example generations
    ZOOM, ZNAME = T["zoom"], T["zoom_name"]
    half, cov_min = T["half"], T["cov_min"]
    zlo, zhi = ZOOM - half, ZOOM + half
    zwin = (wave >= zlo) & (wave <= zhi)
    feh, teff, logg = lab["feh"], lab["teff"], lab["logg"]
    ok = np.flatnonzero((valid[:, zwin].mean(1) > cov_min) & np.isfinite(feh) & np.isfinite(teff))
    idx = ok[np.argsort(feh[ok])][np.linspace(0, len(ok) - 1, a.n).round().astype(int)]

    fig, axes = plt.subplots(a.n, 2, figsize=(15, 2.15 * a.n), squeeze=False,
                             gridspec_kw=dict(width_ratios=[2.4, 1], hspace=0.45, wspace=0.12))
    for r, i in enumerate(idx):
        for c, sel in enumerate([np.ones(len(wave), bool), zwin]):
            ax = axes[r][c]
            w, vt = wave[sel], valid[i][sel]
            t = np.where(vt, true[i][sel], np.nan)
            brk = np.flatnonzero(np.diff(w) > 5 * np.median(np.diff(w))) + 1
            for run in np.split(np.arange(len(w)), brk):
                ax.plot(w[run], t[run], color=INK, lw=1.0 if c else 0.55, zorder=5,
                        label="real spectrum" if (r == 0 and c == 0 and run[0] == 0) else None)
                for m in arms:
                    g = np.where(vt, ev[m]["mean"].astype(np.float32)[i][sel], np.nan)
                    ax.plot(w[run], g[run], color=ARM[m]["c"], lw=1.1 if c else 0.6, alpha=0.9,
                            label=ARM[m]["label"] if (r == 0 and c == 0 and run[0] == 0) else None)
            if c == 1:
                ax.axvline(ZOOM, color=MUTED, ls=":", lw=1)
                ax.set_title(ZNAME if r == 0 else "", fontsize=10)
            else:
                ax.set_ylabel(f"[Fe/H] {feh[i]:+.2f}\n{teff[i]:.0f} K  logg {logg[i]:.2f}", fontsize=8)
                if r == 0:
                    ax.set_title("full band", fontsize=10)
            if r == a.n - 1:
                ax.set_xlabel("wavelength [Å]", fontsize=9)
    axes[0][0].legend(fontsize=8, loc="lower left", ncol=2, framealpha=0.95)
    fig.suptitle(f"{a.target.upper()} — what each arm actually draws, metal-poor → metal-rich",
                 fontsize=13, y=0.995)
    f1 = a.out_dir / f"flow_arms_examples_{a.target}.png"
    fig.savefig(f1, dpi=140, bbox_inches="tight")
    print(f"wrote {f1}")

    # ------------------------------------------------- fig 2 + 3: the differential (residual) figures
    for tag, cfg in (("elem_evidence", T["elem"]), ("dust_artifact", T["dust"])):
        line, name, xcol, xlabel = cfg["line"], cfg["name"], cfg["col"], cfg["xlabel"]
        dhalf = cfg.get("half", half)
        sel = (wave >= line - dhalf) & (wave <= line + dhalf)
        x = df[xcol].to_numpy(float)
        good = np.isfinite(x) & np.isfinite(ctl).all(1) & (valid[:, sel].mean(1) > cov_min)
        d, nhi, nlo = differential({k: {kk: vv[good] for kk, vv in v.items() if kk in ("true", "mean")}
                                    for k, v in ev.items()},
                                   arms, wave, sel, x[good], ctl[good])
        fig, ax = plt.subplots(figsize=(9, 5.2))
        w = wave[sel]
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.plot(w, d["true"], color=INK, lw=2.4, zorder=5, label="REAL spectra")
        for m in arms:
            ax.plot(w, d[m], color=ARM[m]["c"], lw=2.0, alpha=0.95, label=ARM[m]["label"])
        ax.axvline(line, color=MUTED, ls=":", lw=1.2, zorder=1)
        # Direct-label the DEPTH each arm reaches at the line core, placed in a clear band to the
        # right of the line so the labels never sit on the curves or on each other. The depth IS
        # the quantity under discussion, so the label carries the number.
        j = int(np.argmin(abs(w - line)))
        xlab = w[-1] + 0.03 * (w[-1] - w[0])
        keys = ([("true", INK, "real")] +
                [(m, ARM[m]["c"], ARM[m]["label"].split("—")[1].strip()) for m in arms])
        # de-collide the direct labels: keep their order but force a minimum vertical gap, so two
        # arms that land on nearly the same depth don't print on top of each other
        yv = np.concatenate([d[k] for k, _, _ in keys])
        gap = 0.055 * (np.nanmax(yv) - np.nanmin(yv))
        order = sorted(range(len(keys)), key=lambda i: d[keys[i][0]][j])
        ypos = {}
        prev = -np.inf
        for i in order:
            y = max(d[keys[i][0]][j], prev + gap)
            ypos[keys[i][0]] = y
            prev = y
        for key, col, lb in keys:
            ax.annotate(f"{lb}   {d[key][j]:+.3f}", xy=(w[j], d[key][j]), xytext=(xlab, ypos[key]),
                        textcoords="data", fontsize=8.5, color=col, va="center", fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.55,
                                        shrinkA=0, shrinkB=2))
        ax.set_xlim(w[0], w[-1] + 0.33 * (w[-1] - w[0]))
        ax.set_xlabel("wavelength [Å]", fontsize=10)
        ax.set_ylabel(f"mean residual flux:  high {xlabel} − low {xlabel}", fontsize=10)
        ax.set_title(name, fontsize=12)
        ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
        f = a.out_dir / f"flow_arms_{tag}_{a.target}.png"
        fig.savefig(f, dpi=140, bbox_inches="tight")
        print(f"wrote {f}   (high {nhi} / low {nlo})")


if __name__ == "__main__":
    main()
