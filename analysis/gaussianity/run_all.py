"""Entry point for the Gaussianity / marginal-shape sweep.

  PYTHONPATH=. python -m analysis.gaussianity.dump_arms   # once (forward pass)
  PYTHONPATH=. python -m analysis.gaussianity.run_all     # CPU only, no GPU

Writes <OUT>/{summary.csv, results.md, figures/*.png, arrays/*}.
Preregistration: analysis/gaussianity/REGISTERED_PREDICTIONS.md (commit b51a189).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

from analysis.gaussianity import control, dump_arms, figures, sample, stats
from analysis.gaussianity.config import (ARM_LABEL, ARM_ORDER, ARR, CLIP_SIGMA,
                                         CROSS_BLOCKS, DIP_ALPHA, ENCODER_ARMS,
                                         FIG, MIN_N, MODS, N_DIP_PCS, N_MAX,
                                         N_NULL, N_PC_MAX, N_RANDOM, NULL_HI,
                                         NULL_LO, OUT, PREREG, RESULTS, SEED,
                                         SUMMARY_CSV, ZI_NPZ_NAME)

EP_NULL_RANKS = 16          # EP is secondary; band it on the head only


# --------------------------------------------------------------------------- #
def analyse(X: np.ndarray, arm: str, block: str, tier: str,
            rng: np.random.Generator, do_ep: bool) -> tuple[pd.DataFrame, dict]:
    """One panel: PCA + random directions, all statistics, null bands."""
    n, d = X.shape
    n_pc = min(d, N_PC_MAX)
    V, lam, var_total = stats.pca_directions(X, n_pc, with_total=True)
    n_pc = len(V)
    P_pc = stats.project(X, V)
    A = stats.random_directions(d, N_RANDOM, rng)
    P_rd = stats.project(X, A)

    k_pc, kc_pc = stats.excess_kurtosis(P_pc), stats.excess_kurtosis_clipped(P_pc)
    k_rd, kc_rd = stats.excess_kurtosis(P_rd), stats.excess_kurtosis_clipped(P_rd)
    dip_pc = np.full(n_pc, np.nan)
    dipp_pc = np.full(n_pc, np.nan)
    m = min(N_DIP_PCS, n_pc)
    dip_pc[:m], dipp_pc[:m] = stats.dip(P_pc[:m])
    dip_rd, dipp_rd = stats.dip(P_rd[:m])

    ep_pc = stats.epps_pulley(P_pc) if do_ep else np.full(n_pc, np.nan)
    ep_rd = stats.epps_pulley(P_rd) if do_ep else np.full(N_RANDOM, np.nan)

    nb = stats.null_band_pc(lam, n, N_NULL, NULL_LO, NULL_HI, rng,
                            with_dip=m, with_ep=EP_NULL_RANKS if do_ep else 0)
    nr = stats.null_band_random(n, N_RANDOM, N_NULL, NULL_LO, NULL_HI, rng,
                                with_dip=True, with_ep=do_ep)

    def rows(kind, k, kc, dp, dpp, ep, lo, hi):
        out = []
        for i in range(len(k)):
            out.append(dict(
                arm=arm, block=block, tier=tier, direction_type=kind,
                rank=i + 1, n=n, d=d,
                kurtosis=k[i], kurtosis_clipped=kc[i],
                dip=dp[i] if i < len(dp) else np.nan,
                dip_p=dpp[i] if i < len(dpp) else np.nan,
                epps_pulley=ep[i] if i < len(ep) else np.nan,
                null_lo=lo[i] if np.ndim(lo) else lo,
                null_hi=hi[i] if np.ndim(hi) else hi,
                var_frac=lam[i] / var_total if kind == "pc" and i < len(lam)
                else np.nan))
        return out

    r = rows("pc", k_pc, kc_pc, dip_pc, dipp_pc, ep_pc,
             nb["kurtosis"][0], nb["kurtosis"][1])
    r += rows("random", k_rd, kc_rd,
              np.concatenate([dip_rd, np.full(N_RANDOM - len(dip_rd), np.nan)]),
              np.concatenate([dipp_rd, np.full(N_RANDOM - len(dipp_rd), np.nan)]),
              ep_rd,
              np.full(N_RANDOM, nr["kurtosis"][0][0]),
              np.full(N_RANDOM, nr["kurtosis"][1][0]))
    df = pd.DataFrame(r)
    df["kurtosis_clipped_null_lo"] = np.nan
    df.loc[df.direction_type == "pc", "kurtosis_clipped_null_lo"] = \
        nb["kurtosis_clipped"][0]
    df.loc[df.direction_type == "pc", "kurtosis_clipped_null_hi"] = \
        nb["kurtosis_clipped"][1]

    verdict, note = stats.head_verdict(k_pc, kc_pc, nb["kurtosis"][0],
                                       nb["kurtosis"][1], dipp_pc, DIP_ALPHA)
    # Secondary, outlier-robust twin of the SAME rule, against the clipped null.
    # The registered primary stays the unclipped one; this is reported beside
    # it because the brief's own worry is that outliers mask a platykurtic head.
    verdict_clipped, _ = stats.head_verdict(
        kc_pc, kc_pc, nb["kurtosis_clipped"][0], nb["kurtosis_clipped"][1],
        dipp_pc, DIP_ALPHA)
    depth = stats.arcsine_depth(k_pc, nb["kurtosis"][0])
    depth_clipped = stats.arcsine_depth(kc_pc, nb["kurtosis_clipped"][0])
    bulk = stats.bulk_inside(k_pc, nb["kurtosis"][0], nb["kurtosis"][1])
    outl = stats.outlier_fraction(P_pc[:8])
    panel = dict(arm=arm, block=block, tier=tier, n=n, d=d, n_pc=n_pc,
                 verdict=verdict, note=note, verdict_clipped=verdict_clipped,
                 arcsine_depth=depth, arcsine_depth_clipped=depth_clipped,
                 bulk_inside=bulk, outlier_frac_head=outl.tolist(),
                 max_outlier_frac_head=float(outl.max()),
                 kurt_head=k_pc[:8].tolist(),
                 kurt_head_clipped=kc_pc[:8].tolist(),
                 null_lo_head=nb["kurtosis"][0][:8].tolist(),
                 null_hi_head=nb["kurtosis"][1][:8].tolist(),
                 dip_p_head=dipp_pc[:m].tolist(),
                 kurt_random_median=float(np.median(k_rd)),
                 random_null=[float(nr["kurtosis"][0][0]),
                              float(nr["kurtosis"][1][0])],
                 ep_head=ep_pc[:8].tolist(),
                 ep_null_head=[nb.get("ep", (np.full(8, np.nan),) * 2)[0][:8].tolist(),
                               nb.get("ep", (np.full(8, np.nan),) * 2)[1][:8].tolist()],
                 curves=dict(rank=list(range(1, n_pc + 1)),
                             kurt=k_pc.tolist(), kurt_clipped=kc_pc.tolist(),
                             null_lo=nb["kurtosis"][0].tolist(),
                             null_hi=nb["kurtosis"][1].tolist()))
    # marginal shapes of PC1-4, on a fixed grid, for the histogram figure --
    # kurtosis is a summary and the reader should be able to see the shape it
    # is summarising (arcsine has visible horns; a heavy tail does not).
    edges = np.linspace(-4, 4, 61)
    panel["hist_edges"] = edges.tolist()
    panel["hist"] = [np.histogram(P_pc[i], bins=edges, density=True)[0].tolist()
                     for i in range(min(4, n_pc))]
    return df, panel


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true",
                    help="allow rewriting an existing results.md")
    ap.add_argument("--no-ep", action="store_true",
                    help="skip the Epps-Pulley secondary statistic")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: fewer null draws, per-block arms only")
    ap.add_argument("--rerender", action="store_true",
                    help="rewrite results.md from the stored panels.json + "
                         "summary.csv without recomputing anything (for "
                         "iterating on the writeup)")
    args = ap.parse_args()
    if args.rerender:
        return rerender()
    if RESULTS.exists() and not args.overwrite:
        raise SystemExit(f"{RESULTS} exists; pass --overwrite to replace it")
    do_ep = not args.no_ep
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    S = sample.build()
    print(sample.describe(S), flush=True)
    rows_all = np.where(S["clean_ms"])[0]
    pos = {int(r): i for i, r in enumerate(rows_all)}     # global row -> dump row
    teff_all = S["teff"][rows_all]

    def sub(rows: np.ndarray, cap: int = N_MAX) -> np.ndarray:
        """Dump-local indices for a set of global rows, subsampled to `cap`."""
        loc = np.array([pos[int(r)] for r in rows], np.int64)
        if len(loc) > cap:
            loc = rng.choice(loc, size=cap, replace=False)
        return np.sort(loc)

    raw = np.load(S["npz"], allow_pickle=True)
    feats = {a: dump_arms.load_arm(a) for a in ENCODER_ARMS}

    frames, panels = [], []

    def run(arm, block, tier, X):
        if len(X) < MIN_N:
            print(f"  [skip] {arm}/{block}/{tier}: n={len(X)} < {MIN_N}")
            return
        t = time.time()
        df, p = analyse(np.asarray(X, np.float64), arm, block, tier, rng, do_ep)
        frames.append(df)
        panels.append(p)
        print(f"  {arm:16s} {block:10s} {tier:12s} n={p['n']:6,d} d={p['d']:5d} "
              f"-> {p['verdict']:12s} ({time.time()-t:5.1f}s)  {p['note']}",
              flush=True)

    # ---- arm 1: raw z_i, per survey, on per-block clean sets ---------------
    print("\n[1/5] raw z_i, per survey", flush=True)
    for j, m in enumerate(MODS):
        loc = sub(S["blocks"][m])
        run("raw_zi", m, f"block:{m}",
            raw[f"z__{m}"][rows_all[loc]].astype(np.float64))

    # ---- arms 2/3/4/5: per-survey tokens on the same per-block sets ---------
    for arm in ["shared_smooth", "shared_nosmooth", "vanilla_vicreg",
                "residual_smooth"]:
        print(f"\n[{ARM_ORDER.index(arm)+1}/5] {arm}, per survey", flush=True)
        F = feats[arm]
        for j, m in enumerate(MODS):
            loc = sub(S["blocks"][m])
            run(arm, m, f"block:{m}", F["per_block"][loc, j, :])

    if not args.quick:
        # ---- modality-averaged shared token, signature-consistent tier -----
        print("\n[pooled] modality-averaged shared token "
              f"(tier cross_sig = {S['cross_sig_name']})", flush=True)
        if S["cross_sig_usable"]:
            loc = sub(S["rows_cross_sig"])
            for arm in ["shared_smooth", "shared_nosmooth", "vanilla_vicreg"]:
                run(arm, "pooled", f"cross_sig:{S['cross_sig_name']}",
                    feats[arm]["pooled"][loc])
        else:
            print("  [skip] largest signature cell below SIG_CELL_MIN_N")

        # ---- cross-arm common-sample panels (tier `cross`) -----------------
        print("\n[cross] common 'cross' star set, lamost + apogee blocks",
              flush=True)
        loc = sub(S["rows_cross"])
        for m in CROSS_BLOCKS:
            j = MODS.index(m)
            run("raw_zi", m, "cross",
                raw[f"z__{m}"][rows_all[loc]].astype(np.float64))
            for arm in ["shared_smooth", "shared_nosmooth", "vanilla_vicreg",
                        "residual_smooth"]:
                run(arm, m, "cross", feats[arm]["per_block"][loc, j, :])

    # ---- positive controls ------------------------------------------------
    print("\n[control] synthetic pure-Fourier manifolds", flush=True)
    loc = sub(S["rows_cross_sig"] if S["cross_sig_usable"] else S["rows_cross"])
    X_ref = np.asarray(feats["shared_smooth"]["pooled"][loc], np.float64)
    snr, amps = control.measure_snr(X_ref, teff_all[loc])
    print(f"  measured signal fraction (between-Teff-bin var / total, "
          f"mean over PC1-4) = {snr:.4f}; mode amplitude ratios "
          f"{np.round(amps, 3).tolist()}", flush=True)
    crng = np.random.default_rng(7)
    for kind in ("uniform", "measured"):
        Xc = control.synth(kind, len(loc), snr, amps, crng,
                           coord_samples=teff_all[loc])
        run("control_fourier", kind, f"synthetic (SNR-matched, n={len(loc)})", Xc)
        if panels and panels[-1]["arm"] == "control_fourier":
            panels[-1]["snr"] = float(snr)
            panels[-1]["amps"] = np.asarray(amps, float).tolist()
    # a negative control: pure isotropic Gaussian through the same pipeline
    run("control_gaussian", "iid", f"synthetic (n={len(loc)})",
        crng.standard_normal((len(loc), 64)))

    # ---- write ------------------------------------------------------------
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(SUMMARY_CSV, index=False)
    with open(ARR / "panels.json", "w") as f:
        json.dump(panels, f, indent=1)
    print(f"\n[write] {SUMMARY_CSV}  ({len(df):,} rows)")

    figures.make_all(df, panels, S)
    write_results(df, panels, S, snr, amps, time.time() - t0, do_ep)
    print(f"[write] {RESULTS}\n[done] {time.time()-t0:.0f}s")


# --------------------------------------------------------------------------- #
def rerender() -> None:
    """Rewrite results.md (and the figures) from stored artifacts. No statistic
    is recomputed, so the numbers cannot drift while the prose is edited."""
    panels = json.load(open(ARR / "panels.json"))
    df = pd.read_csv(SUMMARY_CSV)
    S = sample.build()
    ctrl = next((p for p in panels if p["arm"] == "control_fourier"), None)
    snr = float(ctrl.get("snr", np.nan)) if ctrl else float("nan")
    amps = np.array(ctrl.get("amps", [np.nan] * 4)) if ctrl else np.zeros(4)
    figures.make_all(df, panels, S)
    write_results(df, panels, S, snr, amps, 0.0, True)
    print(f"[rerender] {RESULTS}")


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def write_results(df, panels, S, snr, amps, secs, do_ep) -> None:
    from analysis.gaussianity.report import render
    RESULTS.write_text(render(df, panels, S, snr, amps, secs, do_ep,
                              _git_hash(), PREREG.read_text()))


if __name__ == "__main__":
    main()
