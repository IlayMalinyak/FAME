"""Geometry battery on the smoothness-control arms.

    PYTHONPATH=. python -m analysis.smoothctl_geometry.run [--arms fame,perm,...]
        [--skip-suite] [--skip-gauss] [--nboot 200]

Reads ONLY the full-set per-survey shared tokens (every aligned
star; same extraction code as the test-fold dump, asserted). No statistic is re-implemented; this file only
routes arrays into the existing code:

  star set   analysis.gaussianity.sample.build(ids, masks, sidecar_dir)
             -- the paper's clean-MS-singles construction + tiers
             (cross / cross_sig / block:<m>), applied to the test-fold stars
  A1.1       modality-averaged shared token on `cross_sig`, Figure-1 lattice
             (Teff 4200-6800 K, 32 equal-width bins, >=50 stars/bin):
             analysis.plot_fourier_layers.lattice_modes  (R2_Toep, mode shapes)
             analysis.plot_shared_money.count_nodes     (Figure-1 node rule)
             analysis.fourier_suite.common.fit_mode     (sinusoid fit per mode)
             + analysis.fourier_suite.run_all tasks 2,4 on the same rows (task 1 builds
               logg/[Fe/H] sequences that are empty on this MS-only tier)
               (equal-count R2 + GP/shuffle nulls; eigen-ladder + wavenumbers;
               arclength reparametrisation)
  A1.2       per-survey shared tokens, block:<m> clean singles, Teff and logg
             lattices exactly as analysis/plot_fourier_layers.py (lattices())
             + Teff arclength R2 via analysis.fourier_suite.task4
  A1.1'      (Part B, results.md §4.6) the same Figure-1 cell with Teff
             replaced by its warped coordinate c' (precompute_graph_tables.warp,
             parameters from smoothctl_graph_warp.json), 32 equal-width bins over
             [g(4200 K), g(6800 K)], bootstrap draws identical to A1.1's
  A2         analysis.alpha1.gaussianity_arms --features-npz (unchanged
             analyse(): PCA, kurtosis, dip, EP, null bands)

Bootstraps resample STARS with the same index draws for every arm (seeded per
cell), so arm differences get paired CIs.
Outputs -> $FAME_OUT/smoothctl_geometry/{arrays,suite/<arm>,gaussianity}/
"""
from __future__ import annotations

import os

# Figure-1 lattice for every suite import below (config reads env at import).
os.environ.setdefault("FOURIER_TEFF_LO", "4200")
os.environ.setdefault("FOURIER_TEFF_HI", "6800")
os.environ.setdefault("FOURIER_NBINS", "32")
os.environ.setdefault("FOURIER_MS_LOGG_HI", "9.9")   # Figure 1: logg > 4.2, no cap

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from analysis.fourier_suite.common import fit_mode, parity_of, rescale_x
from analysis.fourier_suite import task4
from analysis.gaussianity import sample
from analysis.gaussianity.config import MODS
from analysis.plot_fourier_layers import lattice_modes, lattices
from analysis.plot_shared_money import count_nodes
from analysis.smoothctl_geometry import features as F
from util.paths import FAME_OUT

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("SMOOTHCTL_GEOM_OUT", str(Path(FAME_OUT) / "smoothctl_geometry")))
ARR = OUT / "arrays"
FIG1 = dict(lo=4200.0, hi=6800.0, nbins=32, min_per_bin=50)
NMODE = 4
SEED = 0
WARP_JSON = Path(FAME_OUT) / "multimodal_alignment/labeled_datasets/smoothctl_graph_warp.json"


def teff_warp():
    """Kelvin -> warped normalised Teff, the Teff axis of the Part B warp graph
    (registered map, read back from the prepare job's record; no refit)."""
    from multimodal_alignment.dataset import normalize_label
    from multimodal_alignment.scripts.precompute_graph_tables import warp
    b = json.load(open(WARP_JSON))["build"]
    m, s, k = b["centre"][0], b["scale"][0], b["kappa"]
    return lambda t: warp(normalize_label(np.asarray(t, float), "teff"), m, s, k)


def cell(F_, x, lo, hi, nbins, min_per_bin, with_arc=False):
    """One lattice cell: R2_Toep, Figure-1 nodes, per-mode sinusoid fit R2,
    fitted wavenumbers, optional Teff arclength R2."""
    res = lattice_modes(F_, x, lo, hi, nbins, min_per_bin)
    if res is None:
        return None
    centers, phi, r2 = res
    xr = rescale_x(centers)
    fits = [fit_mode(xr, phi[:, n], parity_of(n + 1)) for n in range(NMODE)]
    out = dict(r2=float(r2), nb=len(centers), centers=centers, phi=phi,
               nodes=[count_nodes(phi[:, n]) for n in range(NMODE)],
               k=[float(k) for k, _, _ in fits],
               fit_r2=[float(r) for _, _, r in fits])
    if with_arc:
        c_arc, t_arc = task4._arclength_t(x, F_)
        out["r2_arc"] = float(task4._r2_of_t(np.interp(x, c_arc, t_arc), F_))
        out["r2_native_t4"] = float(task4._r2_of_t(x, F_))
    return out


def boot_r2(F_, x, lo, hi, nbins, min_per_bin, nboot, seed):
    """Star bootstrap of R2_Toep; identical index draws for every arm."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.full(nboot, np.nan)
    for b in range(nboot):
        i = rng.integers(0, n, n)
        r = lattice_modes(F_[i], x[i], lo, hi, nbins, min_per_bin)
        if r is not None:
            out[b] = r[2]
    return out


def run_suite(arm, fe, S, rows):
    """fourier_suite tasks 1,2,4 on the cross_sig rows of this arm."""
    od = OUT / "suite" / arm
    (od / "arrays").mkdir(parents=True, exist_ok=True)
    M = fe["M"][rows]
    np.savez(od / "arrays/latents.npz", mods=np.array(MODS),
             rows=rows, ids=fe["ids"][rows], teff=S["teff"][rows],
             logg=S["logg"][rows], feh=S["feh"][rows], mask=M,
             S=fe["S"][rows].astype(np.float16), Sbar=fe["Sbar"][rows])
    env = dict(os.environ, FOURIER_OUT=str(od), PYTHONPATH=str(REPO),
               FOURIER_RUN_DIR=str(F.LOGS / F.ARMS[arm]))
    log = od / "run_all.log"
    with open(log, "w") as fh:
        rc = subprocess.call([sys.executable, "-m", "analysis.fourier_suite.run_all",
                              "--tasks", "2,4"], env=env, cwd=REPO,
                             stdout=fh, stderr=subprocess.STDOUT)
    print(f"  [suite] {arm} exit {rc} -> {log}", flush=True)
    return rc


def run_gauss(arm):
    od = OUT / "gaussianity"
    od.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GAUSSIANITY_OUT=str(od), PYTHONPATH=str(REPO))
    log = od / f"log_{arm}.txt"
    with open(log, "w") as fh:
        rc = subprocess.call([sys.executable, "-m", "analysis.alpha1.gaussianity_arms",
                              "--run-dir", str(F.LOGS / F.ARMS[arm]), "--arm", arm,
                              "--features-npz", str(F.features_path(arm))],
                             env=env, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    print(f"  [gauss] {arm} exit {rc} -> {log}", flush=True)
    return rc


def run_control(S, ref, rng_seed=7):
    """Density-matched synthetic Fourier controls + iid Gaussian, through the
    unchanged analyse(); measured SNR/amplitudes from FAME on
    cross_sig -- the same recipe analysis/gaussianity/run_all.py uses with the
    published encoder as reference."""
    import pandas as pd
    from analysis.gaussianity import control
    from analysis.gaussianity.config import N_MAX
    from analysis.gaussianity.run_all import analyse
    rng = np.random.default_rng(SEED)
    rows = S["rows_cross_sig"]
    if len(rows) > N_MAX:
        rows = np.sort(rng.choice(rows, N_MAX, replace=False))
    X_ref = ref["Sbar"][rows].astype(np.float64)
    snr, amps = control.measure_snr(X_ref, S["teff"][rows])
    crng = np.random.default_rng(rng_seed)
    frames, panels = [], []
    for kind in ("uniform", "measured"):
        Xc = control.synth(kind, len(rows), snr, amps, crng,
                           coord_samples=S["teff"][rows])
        df, pnl = analyse(Xc, "control_fourier", kind,
                          f"synthetic (SNR-matched, n={len(rows)})", rng, True)
        pnl["snr"], pnl["amps"] = float(snr), np.asarray(amps, float).tolist()
        frames.append(df), panels.append(pnl)
    df, pnl = analyse(crng.standard_normal((len(rows), 64)), "control_gaussian",
                      "iid", f"synthetic (n={len(rows)})", rng, True)
    frames.append(df), panels.append(pnl)
    od = OUT / "gaussianity"
    od.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(od / "summary_control.csv", index=False)
    json.dump(panels, open(od / "panels_control.json", "w"), indent=1)
    print(f"  [control] snr={snr:.4f} amps={np.round(amps, 3).tolist()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(F.ARMS))
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--skip-suite", action="store_true")
    ap.add_argument("--skip-gauss", action="store_true")
    ap.add_argument("--add-arms", default="",
                    help="register extra runs as name=RUN_DIR_NAME,...; "
                         "they join --arms. FAME stays the reference.")
    args = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in args.add_arms.split(",") if kv.strip())
    F.ARMS.update(extra)
    for a in extra:
        F.LABEL.setdefault(a, a)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms += [a for a in extra if a not in arms]
    ARR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    imgs = {a: F.container(a) for a in arms}
    assert len(set(imgs.values())) == 1, f"mixed extraction containers: {imgs}"
    print(f"[run] extraction container (all arms): {imgs[arms[0]]}", flush=True)

    # ---- the star set: built ONCE, asserted identical for every arm --------
    ref = F.load(F.features_path("fame"))
    S = sample.build(ids=ref["ids"], masks=ref["masks"], sidecar_dir=F.SIDECAR_DIR)
    desc = sample.describe(S)
    print(desc, flush=True)
    (OUT / "sample.txt").write_text(desc + "\n\n" + S["sig_table"].to_string() + "\n")
    teff, logg, feh = S["teff"], S["logg"], S["feh"]
    nan = np.full(len(teff), np.nan)
    LAT = lattices(teff, logg, feh, nan, nan)
    rows_sig = S["rows_cross_sig"]
    if not S["cross_sig_usable"]:
        raise SystemExit("cross_sig tier below SIG_CELL_MIN_N on the test fold")

    mods = list(S["masks"])
    g = teff_warp() if WARP_JSON.exists() else None
    for arm in arms:
        t = time.time()
        fe = ref if arm == "fame" else F.load(F.features_path(arm))
        assert np.array_equal(fe["ids"], ref["ids"]), f"{arm}: star set differs"
        out = dict(arm=arm, run=F.ARMS[arm])

        # A1.1 -- Figure-1 lattice, modality-averaged shared token, cross_sig
        x = teff[rows_sig]
        X = fe["Sbar"][rows_sig].astype(np.float64)
        c = cell(X, x, **FIG1, with_arc=True)
        c["boot"] = boot_r2(X, x, **FIG1, nboot=args.nboot, seed=SEED)
        c["n"] = len(rows_sig)
        # PCA fit ONCE per arm on the Figure-1 star set (for the trajectory
        # panel; display only -- no statistic is computed from it)
        Xc = X - X.mean(axis=0)
        _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        c["proj"] = (Xc @ Vt[:3].T).astype(np.float32)
        c["pc_var"] = (sv[:3] ** 2 / (sv ** 2).sum()).tolist()
        c["teff"] = x.astype(np.float32)
        out["fig1"] = c

        # A1.1' -- same rows, same bootstrap draws, lattice in warped Teff c'
        if g is not None:
            lo_p, hi_p = g(np.array([FIG1["lo"], FIG1["hi"]]))
            kw = dict(lo=float(lo_p), hi=float(hi_p), nbins=FIG1["nbins"],
                      min_per_bin=FIG1["min_per_bin"])
            cp = cell(X, g(x), **kw)
            cp["boot"] = boot_r2(X, g(x), **kw, nboot=args.nboot, seed=SEED)
            cp["n"] = len(rows_sig)
            out["fig1_cprime"] = cp

        # A1.2 -- per-survey shared tokens, Teff and logg lattices
        out["blocks"] = {}
        for coord in ("teff", "logg"):
            L = LAT[coord]
            xv = L["xv"]
            lo, hi = L["rng"]
            base = S["clean"] & L["slice"] & np.isfinite(xv) & (xv >= lo) & (xv < hi)
            for j, m in enumerate(mods):
                r = np.where(base & S["masks"][m])[0]
                Xm = fe["S"][r, j, :].astype(np.float64)
                cc = cell(Xm, xv[r], lo, hi, L["nbins"], L["min_per_bin"],
                          with_arc=(coord == "teff"))
                if cc is not None:
                    cc["boot"] = boot_r2(Xm, xv[r], lo, hi, L["nbins"],
                                         L["min_per_bin"], args.nboot,
                                         seed=SEED + 1 + 10 * j + (coord == "logg"))
                    cc["n"] = len(r)
                out["blocks"][f"{coord}:{m}"] = cc

        np.save(ARR / f"geom_{arm}.npy", out, allow_pickle=True)
        print(f"[A1] {arm:13s} fig1 R2={c['r2']:.3f} nodes={c['nodes']} "
              f"arc={c['r2_arc']:.3f} n={c['n']} ({time.time()-t:.0f}s)", flush=True)
        if "fig1_cprime" in out:
            print(f"[A1'] {arm:13s} fig1 c' R2={out['fig1_cprime']['r2']:.3f} "
                  f"nodes={out['fig1_cprime']['nodes']}", flush=True)

        if not args.skip_suite:
            run_suite(arm, fe, S, rows_sig)
        if not args.skip_gauss:
            run_gauss(arm)
        del fe

    if not args.skip_gauss and "fame" in arms:
        run_control(S, ref)

    json.dump(dict(arms=arms, nboot=args.nboot, fig1=FIG1,
                   cross_sig=S["cross_sig_name"], n_cross_sig=int(len(rows_sig)),
                   runtime_s=time.time() - t0),
              open(OUT / "run_config.json", "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
