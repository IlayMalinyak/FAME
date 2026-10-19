"""Line-level test of the cross-modal flow: does a GENERATED spectrum read the element,
or just reconstruct the chemical-evolution correlation?

The flow p(x | other 5 modalities) was trained with the target survey MASKED, so a generated
spectrum can only carry element information that the other modalities determine. Global RMSE /
calibration (in the training log) cannot separate "the model drew a real Ce line" from "the
model drew the average line for a star of this [Fe/H] and [alpha/M]". This does.

Method (NEVER goes through our encoder -- that would test self-consistency, not fidelity):
  * Measure a pseudo-equivalent-width (EW) for each diagnostic line DIRECTLY on the flux, on
    BOTH the true spectrum and the flow's conditional-mean sample, with a local continuum from
    flanking sidebands. Units: Angstrom.
  * For each n-capture TEST element (apogee: Ce; galah: Ba, Eu, Y) and each CONTROL element
    (Mg = alpha, definitely resolved and read; Fe = metallicity), correlate the GENERATED EW
    against the star's TRUE survey abundances.

The prediction (from the direct-encoder AGOP result, 2026-07-10): the generated n-capture line
tracks true [alpha/M] and [Fe/H], NOT true [X/Fe]. Operationally:
  partial_corr(EW_gen, [X/Fe] | Fe/H, alpha/M, teff, logg) ~ 0  for the n-capture elements,
  but strongly POSITIVE for Mg (proving the EW method can see a genuinely-read line).
Falsifiable: if the n-capture partial correlation is non-zero, there IS n-capture information in
the other five modalities -- the bigger discovery.

    python -m multimodal_alignment.analysis.flow_line_eval --target apogee
    python -m multimodal_alignment.analysis.flow_line_eval --target galah
Outputs -> plots/flow_lines/{flow_lines_<target>.png, flow_lines_<target>.csv}
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FLOW = Path(os.environ.get("FLOW_RUN_DIR", ROOT / "logs" / "align_astro_perceiver_total"))
ALLSTAR = Path("/home/ilay.kamai/work/apogee/allStar-dr17-synspec_rev1.csv")
GALAH_FITS = Path("/home/ilay.kamai/work/galah/data/galah_dr4_allstar_240705.fits")


def _moved(p: Path) -> Path:
    """Rewrite the dead /home/users prefix the 2026-08 migration left behind.

    $HOME now lives under /shared; same files, only the prefix changed. Falls
    back to the original path when the rewrite does not exist either, so the
    error a caller sees still names the path it asked for.
    [[home-path-moved-to-shared]]
    """
    if p.exists():
        return p
    q = Path(str(p).replace("/home/users/ilay.kamai",
                            "/shared/cycle2_iit_perets_prj/users/ilay.kamai", 1))
    return q if q.exists() else p


ALLSTAR, GALAH_FITS = _moved(ALLSTAR), _moved(GALAH_FITS)

# Diagnostic lines (vacuum Å for apogee H-band, air Å for galah optical -- matched to how each
# survey's flux is delivered). Grouped by element; a group's EW is the mean over its lines.
# role: "test" = n-capture (the science question); "ctrl" = a strong, definitely-read line used
# to VALIDATE the EW method. Mg is the control: it is a strong resolved line whose EW recovers
# metallicity at partial-r 0.65 on the TRUE spectrum (verified), so if the GENERATED Mg EW also
# recovers it, the flow reads real lines and the null result on the n-capture elements is real,
# not a dead measurement. (Narrow "Fe I" H-band lines were dropped -- they did not track [Fe/H]
# even in the true spectrum; Mg is the reliable metal-line probe here.)
LINES = {
    "apogee": dict(
        lw=1.1, cont=5.0,               # line half-width, continuum half-window [Å]
        groups={
            "Ce II":  dict(w=[15784.8, 15977.1, 16376.5], role="test", abund="CE_FE"),
            "CN (N)": dict(w=[15260.0, 15322.0, 15410.0], role="test", abund="N_FE"),
            "Mg I":   dict(w=[15740.7, 15748.9, 15765.8], role="ctrl", abund="MG_FE"),
        },
    ),
    "galah": dict(
        lw=0.9, cont=4.5,
        groups={
            "Ba II": dict(w=[5853.7, 6496.9], role="test", abund="BA_FE"),
            "Eu II": dict(w=[6645.1],         role="test", abund="EU_FE"),
            "Y II":  dict(w=[4854.9, 4883.7], role="test", abund="Y_FE"),
            "Mg I":  dict(w=[5711.1],         role="ctrl", abund="MG_FE"),
        },
    ),
}


def load_labels(target, gaia):
    """Survey-NATIVE [Fe/H], [alpha/M], teff, logg and [X/Fe], reindexed to the flow test-set
    gaia order. Native (not master feh) because the partial-correlation confounds must be the
    exact metallicity/alpha the abundances were measured against. -9999 sentinels -> NaN."""
    if target == "apogee":
        use = ["GAIAEDR3_SOURCE_ID", "FE_H", "ALPHA_M", "TEFF", "LOGG",
               "CE_FE", "N_FE", "MG_FE"]
        df = pd.read_csv(ALLSTAR, usecols=use)
        df = df[df.GAIAEDR3_SOURCE_ID.notna()].copy()
        df["g"] = df.GAIAEDR3_SOURCE_ID.astype(np.int64)
        ren = dict(FE_H="feh", ALPHA_M="alpha", TEFF="teff", LOGG="logg",
                   CE_FE="CE_FE", N_FE="N_FE", MG_FE="MG_FE")
    else:
        from astropy.table import Table
        t = Table.read(GALAH_FITS)
        cols = ["gaiadr3_source_id", "fe_h", "teff", "logg", "mg_fe", "y_fe", "ba_fe", "eu_fe"]
        df = t[cols].to_pandas()
        df = df[df.gaiadr3_source_id > 0].copy()
        df["g"] = df.gaiadr3_source_id.astype(np.int64)
        df["alpha"] = df["mg_fe"]                     # Mg is the alpha tracer in GALAH DR4
        ren = dict(fe_h="feh", teff="teff", logg="logg", mg_fe="MG_FE",
                   y_fe="Y_FE", ba_fe="BA_FE", eu_fe="EU_FE")
    df = df.rename(columns=ren).drop_duplicates("g").set_index("g").reindex(gaia)
    out = {}
    for c in set(ren.values()) | {"alpha"}:
        if c in df.columns:
            v = df[c].to_numpy(float).copy()
            v[v < -50] = np.nan                       # kill -9999 sentinels
            out[c] = v
    return out


def apogee_wave(npix=8575):
    # DR17 aspcapStar grid (dataset.py:1075): log10(lambda) = 4.179 + 6e-6 * (pixel-1)
    return 10.0 ** (4.179 + 6e-6 * np.arange(npix))


def ew_line(flux, valid, wave, dlam, w0, lw, cont):
    """Pseudo-EW [Å] of a single line for every star at once.
    flux (N,P) float32, valid (N,P) bool. Both surveys' flux is already continuum-normalized
    to ~1, so the local pseudo-continuum is a HIGH percentile of flux in a window around the
    line (the peaks BETWEEN absorption), NOT a sideband median -- in the crowded H-band the
    sidebands sit inside other lines and a median there inverts the metallicity trend.
    NaN for a star with too few valid pixels in the line or a non-positive continuum."""
    co = cont
    line = (wave >= w0 - lw) & (wave <= w0 + lw)
    win = (wave >= w0 - co) & (wave <= w0 + co)
    if line.sum() < 2 or win.sum() < 5:
        return np.full(len(flux), np.nan, np.float32)
    fl = np.where(valid, flux, np.nan)
    with np.errstate(invalid="ignore"):
        cont_lvl = np.nanpercentile(fl[:, win], 90, axis=1)          # (N,) pseudo-continuum
        depth = 1.0 - fl[:, line] / cont_lvl[:, None]                # (N, n_line)
        ew = np.nansum(depth * dlam[line][None, :], axis=1)          # (N,)
        nvalid = np.isfinite(fl[:, line]).sum(1)
    ew[(cont_lvl <= 0.2) | ~np.isfinite(cont_lvl)] = np.nan
    ew[nvalid < max(2, int(0.5 * line.sum()))] = np.nan
    return ew.astype(np.float32)


def ew_group(flux, valid, wave, dlam, lines, lw, cont):
    """Mean EW over a group's lines (nanmean, so a missing line doesn't void the star)."""
    ews = [ew_line(flux, valid, wave, dlam, w0, lw, cont) for w0 in lines]
    return np.nanmean(np.stack(ews, 1), axis=1)


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return np.nan, int(m.sum())
    return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())


def partial_corr(x, y, Z):
    """corr(x, y | Z): Pearson of the residuals after linearly regressing each on Z (+intercept)."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    if m.sum() < 30:
        return np.nan, int(m.sum())
    xm, ym, Zm = x[m], y[m], Z[m]
    A = np.column_stack([Zm, np.ones(len(Zm))])
    rx = xm - A @ np.linalg.lstsq(A, xm, rcond=None)[0]
    ry = ym - A @ np.linalg.lstsq(A, ym, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1]), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=list(LINES), default="apogee")
    ap.add_argument("--eval-name", default="flow_eval.npz",
                    help="eval npz in flow_<target>/, e.g. flow_eval_v2.npz for the v2 run")
    ap.add_argument("--null-name", default=None,
                    help="eval npz of the PARAMS arm (e.g. flow_eval_aparams.npz). REQUIRED for a "
                         "verdict: partial_corr removes the confounds only LINEARLY, so a flow "
                         "given nothing but teff/logg/feh/alpha already scores Ba II 0.27. Only "
                         "partial(arm) - partial(params) is a result.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "plots" / "flow_lines")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = LINES[args.target]
    tag = args.eval_name.replace("flow_eval", "").replace(".npz", "")   # "" or "_v2"

    d = np.load(FLOW / f"flow_{args.target}" / args.eval_name, allow_pickle=True)
    gaia = d["gaia"].astype(np.int64)
    true = d["true"].astype(np.float32)
    gen = d["mean"].astype(np.float32)
    valid = d["valid"].astype(bool)
    N, P = true.shape
    print(f"[lines] {args.target}: {N} test stars, {P} px")

    if args.target == "apogee":
        wave = apogee_wave(P)
    else:
        wave = np.load(FLOW / f"flow_{args.target}" / "wave.npy").astype(np.float64)
    dlam = np.gradient(wave).astype(np.float64)

    # --- survey-native abundances + bulk-parameter confounds ---
    lab = load_labels(args.target, gaia)
    feh, alpha, teff, logg = lab["feh"], lab["alpha"], lab["teff"], lab["logg"]
    abund_cols = {g: c["abund"] for g, c in cfg["groups"].items()}
    print(f"[lines] native label coverage: feh {np.isfinite(feh).mean():.2f} "
          f"alpha {np.isfinite(alpha).mean():.2f} teff {np.isfinite(teff).mean():.2f}")

    # Role-specific confound set for the partial correlation:
    #   test -> remove EVERYTHING the other modalities plausibly know (feh, alpha, teff, logg);
    #           a surviving corr with [X/Fe] is element-specific info -> the discovery.
    #   ctrl -> Mg vs [Fe/H], confound on teff/logg only. A strong positive partial VALIDATES
    #           that the EW reads a real, reconstructed metal line (Mg strength tracks metallicity).
    Zcols = dict(teff=teff, logg=logg, feh=feh, alpha=alpha)
    ZBY = {"test": ["feh", "alpha", "teff", "logg"],
           "ctrl": ["teff", "logg"]}

    # --- measure EWs and correlate ---
    rows = []
    ew_store = {}
    for gname, g in cfg["groups"].items():
        ew_t = ew_group(true, valid, wave, dlam, g["w"], cfg["lw"], cfg["cont"])
        ew_g = ew_group(gen, valid, wave, dlam, g["w"], cfg["lw"], cfg["cont"])
        ew_store[gname] = (ew_t, ew_g)
        if g["role"] == "ctrl":                              # Mg method-gate targets metallicity
            xfe, xfe_name = feh, "feh"
        else:
            xfe, xfe_name = lab[abund_cols[gname]], abund_cols[gname]
        Z = np.column_stack([Zcols[c] for c in ZBY[g["role"]]])
        r_rep, n = pearson(ew_g, ew_t)                       # does gen reproduce the real line?
        r_gx, _ = pearson(ew_g, xfe)                         # gen EW vs its element's abundance
        r_ga, _ = pearson(ew_g, alpha)                       # vs [alpha/M]
        r_gf, _ = pearson(ew_g, feh)                         # vs [Fe/H]
        r_tx, _ = pearson(ew_t, xfe)                         # CEILING: true EW vs abundance
        pr_g, npc = partial_corr(ew_g, xfe, Z)               # gen EW vs abundance | confounds
        pr_t, _ = partial_corr(ew_t, xfe, Z)                 # ceiling partial
        rows.append(dict(group=gname, role=g["role"], target_abund=xfe_name, n=n,
                         r_gen_vs_true=r_rep, r_gen_vs_abund=r_gx, r_gen_vs_alpha=r_ga,
                         r_gen_vs_feh=r_gf, partial_gen_abund=pr_g,
                         r_true_vs_abund=r_tx, partial_true_abund=pr_t, n_partial=npc))
    tab = pd.DataFrame(rows)
    csv = args.out_dir / f"flow_lines_{args.target}{tag}.csv"
    tab.to_csv(csv, index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n" + tab.round(3).to_string(index=False))

    # --- verdict ---
    print("\n[verdict]")
    mg = tab[tab.role == "ctrl"]
    mg_t = mg.iloc[0]["partial_true_abund"] if len(mg) else np.nan
    mg_g = mg.iloc[0]["partial_gen_abund"] if len(mg) else np.nan
    method_ok = np.isfinite(mg_g) and mg_g > 0.15
    print(f"  METHOD GATE (Mg->[Fe/H] | teff,logg): true partial={mg_t:.2f}, generated "
          f"partial={mg_g:.2f} -> "
          f"{'generated spectrum reads a real metal line, so a null on n-capture is meaningful' if method_ok else 'EW method NOT validated on the generated spectrum — tests inconclusive'}")
    # ⚠️ 2026-07-12: a partial correlation referenced against ZERO is NOT a result. `partial_corr`
    # removes teff/logg/feh/alpha only LINEARLY, so a flow conditioned on nothing but those four
    # (--cond-mode params) still scores Ba II 0.270 while knowing ZERO barium, purely by emitting a
    # NONLINEAR function of them. The only honest contrast is NESTED: partial(this arm) minus
    # partial(the params arm). Measured that way Ba II survives (+0.075) but Y II DIES (+0.015,
    # p=0.11) -- and the old zero-referenced verdict called Y II "REAL element info". Pass
    # --null-name flow_eval_aparams.npz to get the nested number; without it we refuse to conclude.
    null_gp = {}
    if args.null_name:
        dn = np.load(FLOW / f"flow_{args.target}" / args.null_name, allow_pickle=True)
        gen_n = dn["mean"].astype(np.float32)
        if not (dn["gaia"].astype(np.int64) == gaia).all():
            raise SystemExit("[fatal] --null-name arm has different test stars; not comparable")
        for gname, g in cfg["groups"].items():
            ew_n = ew_group(gen_n, valid, wave, dlam, g["w"], cfg["lw"], cfg["cont"])
            xfe = feh if g["role"] == "ctrl" else lab[g["abund"]]
            conf = np.stack([teff, logg] if g["role"] == "ctrl" else [feh, alpha, teff, logg], 1)
            null_gp[gname] = partial_corr(ew_n, xfe, conf)[0]

    for _, r in tab.iterrows():
        if r["role"] != "test":
            continue
        ceil, gp = r["partial_true_abund"], r["partial_gen_abund"]
        # The TRUE line must positively carry [X/Fe] beyond bulk params before the generated
        # spectrum can be judged; a near-zero/negative ceiling means the line is unmeasurable
        # per-star at this SNR, so the test simply cannot decide (not a null result).
        if not (np.isfinite(ceil) and ceil > 0.12):
            note = "line too weak to measure [X/Fe] even on the TRUE spectrum -> test UNDERPOWERED"
        elif not args.null_name:
            note = ("NO VERDICT -- rerun with --null-name flow_eval_<params-arm>.npz. Referencing "
                    "this against zero would call a nonlinear function of teff/logg/feh 'element "
                    "info' (it did, for Y II).")
        else:
            nl = null_gp[r["group"]]
            gain, head = gp - nl, ceil - nl
            if gain >= 0.04 and head > 0:
                note = (f"params-null {nl:.2f} -> gain {gain:+.2f} ({gain/head:.0%} of the headroom "
                        f"to the {ceil:.2f} ceiling) -> REAL element info BEYOND bulk parameters")
            else:
                note = (f"params-null {nl:.2f} -> gain {gain:+.2f} -> NULL: the generated line is "
                        f"explained by a (nonlinear) function of teff/logg/feh/alpha alone")
        print(f"  {r['group']:7} true-line partial(|{r['target_abund']})={ceil:.2f}; "
              f"generated partial={gp:.2f} -> {note}")
    if not args.null_name:
        print("\n  ⚠️  NO --null-name GIVEN: the per-line numbers above are referenced against ZERO,\n"
              "      which is NOT a valid null (see the comment in the source). No verdict issued.")

    _plot(args.target, cfg, ew_store, lab, abund_cols, feh, alpha, tab, args.out_dir, tag)
    print(f"\nartifacts -> {csv}  and  flow_lines_{args.target}{tag}.png")


def _plot(target, cfg, ew_store, lab, abund_cols, feh, alpha, tab, out_dir, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "axes.labelweight": "bold",
                         "axes.titleweight": "bold"})
    tests = list(cfg["groups"])                              # all groups (tests + Mg control)
    ncol = len(tests)
    fig, axes = plt.subplots(2, ncol, figsize=(3.4 * ncol, 6.6), squeeze=False)
    for j, gname in enumerate(tests):
        ew_t, ew_g = ew_store[gname]
        ctrl = cfg["groups"][gname]["role"] == "ctrl"
        xfe = feh if ctrl else lab[abund_cols[gname]]
        xlbl = ("feh" if ctrl else abund_cols[gname]).replace("_", " ")
        row = tab[tab.group == gname].iloc[0]
        # top: generated EW vs the element's true abundance, coloured by [Fe/H]
        ax = axes[0][j]
        m = np.isfinite(ew_g) & np.isfinite(xfe)
        sc = ax.scatter(xfe[m], ew_g[m], c=feh[m], s=8, cmap="viridis", alpha=0.7,
                        vmin=np.nanpercentile(feh, 5), vmax=np.nanpercentile(feh, 95))
        ax.set_title(f"{gname}  ({cfg['groups'][gname]['role']})", fontsize=12)
        ax.set_xlabel(f"true {xlbl}", fontsize=11)
        if j == 0:
            ax.set_ylabel("generated EW [Å]", fontsize=11)
        ax.text(0.04, 0.94, f"r={row.r_gen_vs_abund:.2f}\npartial={row.partial_gen_abund:.2f}",
                transform=ax.transAxes, va="top", fontsize=9.5,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
        # bottom: generated vs true EW (reproduction) coloured by [alpha/M]
        ax2 = axes[1][j]
        m2 = np.isfinite(ew_g) & np.isfinite(ew_t)
        ax2.scatter(ew_t[m2], ew_g[m2], c=alpha[m2], s=8, cmap="plasma", alpha=0.7,
                    vmin=np.nanpercentile(alpha, 5), vmax=np.nanpercentile(alpha, 95))
        lim = np.nanpercentile(np.concatenate([ew_t[m2], ew_g[m2]]), [2, 98])
        ax2.plot(lim, lim, "k--", lw=1, alpha=0.6)
        ax2.set_xlabel("true EW [Å]", fontsize=11)
        if j == 0:
            ax2.set_ylabel("generated EW [Å]", fontsize=11)
        ax2.text(0.04, 0.94, f"r={row.r_gen_vs_true:.2f}", transform=ax2.transAxes,
                 va="top", fontsize=9.5,
                 bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
    fig.colorbar(sc, ax=axes[0].tolist(), label="[Fe/H]", fraction=0.02, pad=0.01)
    fig.suptitle(f"{target.upper()} flow — do generated lines read the element? "
                 f"(top: EW vs true abundance; bottom: EW reproduction)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / f"flow_lines_{target}{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
