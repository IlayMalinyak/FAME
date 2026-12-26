"""Leak-free latent comparison, with vs without L_smooth.

Metric list fixed BEFORE reading any number. Every run is read from its
sky-test dump `<run>/features_permod/features_test.npz`; no forward pass, same stars in every run (asserted).
No statistic is re-implemented where one existed: this file routes arrays into the smoothness battery.

  cka        linear CKA between every pair of runs (gate: with-vs-without against seed twins)
  toep       R2_Toep, mode nodes, arclength R2 (analysis.smoothctl_geometry.run.cell / boot_r2):
             Figure-1 Teff lattice on the pooled shared token, and per-survey Teff / logg / [Fe/H] lattices
  dirichlet  E / E_shuffled on the (Teff, logg) kNN graph + latent-kNN dispersion and R2
             (analysis.compare_umap_smoothness.dirichlet_ratio / latent_knn_stats)
  gauss      analysis.gaussianity.run_all.analyse (kurtosis, dip, Epps-Pulley) on the Figure-1 stars
  pr         participation ratio of the covariance spectrum
  ridge      R2 per label from pooled shared / pooled residual / full latent, and MAE per region of the HR diagram
  retr       same-star retrieval between two surveys' shared tokens (median rank / N)
  umap       pooled tokens of the first run of every arm, same stars, coloured by Teff / logg / [Fe/H]

Spaces: `shared` = dump pooled_shared (vanilla: its single 256-d token), `residual` = pooled_residual (absent for
vanilla), `full` = [shared|residual] of the 6 surveys + astrometry, zeros where absent (the ladder layout).

A with/without difference counts only when the three seeds of one arm all lie on one side of
the three seeds of the other (`separated` column). Ridge uses one fixed 50/50 split, alpha 1 on z-scored features.

    python analysis/smooth_latent_compare.py --out DIR --run fame:1:RUN --run fame:2:RUN ... [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "multimodal_alignment" / "evaluation" / "fine_tune"))

from analysis.compare_umap_smoothness import dirichlet_ratio, latent_knn_stats   # noqa: E402
from analysis.gaussianity import sample                                         # noqa: E402
from analysis.gaussianity.config import MODS, N_MAX                             # noqa: E402
from analysis.plot_fourier_layers import lattices                               # noqa: E402
from analysis.smoothctl_geometry.features import SIDECAR_DIR                     # noqa: E402
from analysis.smoothctl_geometry.run import FIG1, boot_r2, cell                  # noqa: E402

from util.paths import FAME_OUT  # noqa: E402
LOGS = Path(FAME_OUT) / "multimodal_alignment/logs"
SLOTS = MODS + ["astrometry"]
PAIRS = [("lamost", "apogee"), ("lamost", "gaia"), ("apogee", "gaia"), ("apogee", "galah"), ("kepler_lc", "tess_lc"),
         ("lamost", "tess_lc"), ("tess_lc", "gaia")]
SEED = 0


def load(run: str) -> dict:
    d = np.load(LOGS / run / "features_permod/features_test.npz", allow_pickle=True)
    M = {m: d[f"mask__{m}"].astype(bool) for m in SLOTS}
    S = {m: d[f"shared__{m}"].astype(np.float32) for m in SLOTS}
    has_res = d[f"residual__{MODS[0]}"].ndim == 2
    blocks = []
    for m in SLOTS:
        t = S[m] if not has_res else np.concatenate([S[m], d[f"residual__{m}"].astype(np.float32)], 1)
        blocks.append(np.where(M[m][:, None], t, 0.0))
    out = dict(ids=d["star_ids"].astype(np.int64), M=M, S=S, shared=d["pooled_shared"].astype(np.float32),
               full=np.concatenate(blocks, 1), cat=d["catalog"].astype(np.float32),
               labels=[str(s) for s in d["catalog_labels"]])
    if has_res and d["pooled_residual"].shape[1]:
        out["residual"] = d["pooled_residual"].astype(np.float32)
    return out


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def part_ratio(X):
    lam = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def ridge(X, y, tr, te):
    from sklearn.linear_model import Ridge
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    p = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
    return 1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum(), np.abs(y[te] - p)


def retrieval(A, B, n_max, rng):
    if len(A) > n_max:
        i = rng.choice(len(A), n_max, replace=False); A, B = A[i], B[i]
    A = A - A.mean(0); B = B - B.mean(0)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-9
    sim = A @ B.T
    return float(np.median((sim > np.diag(sim)[:, None]).sum(1)) / len(A)), len(A)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="arm:seed:run folder name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="smoke: small subsamples, few bootstraps, no gaussianity")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = [r.split(":", 2) for r in a.run]
    n_sub, nboot, n_ret = (4000, 5, 1000) if a.quick else (40000, 200, 5000)

    import datasets as D
    S = lab = sub = None
    rows, keep, umaps = [], {}, []
    add = lambda arm, seed, metric, v, n=np.nan: rows.append(dict(arm=arm, seed=seed, metric=metric, value=float(v), n=n))

    for arm, seed, run in runs:
        fe = load(run)
        if S is None:       # star set, labels, splits: built once from the first run
            ids = fe["ids"]
            S = sample.build(ids=ids, masks={m: fe["M"][m] for m in MODS}, sidecar_dir=SIDECAR_DIR)
            (out / "sample.txt").write_text(sample.describe(S) + "\n")
            print(sample.describe(S), flush=True)
            c = dict(zip(fe["labels"], fe["cat"].T))
            lab = dict(teff=c["teff"], logg=c["logg"], feh=c["feh"], logprot=c["log_Prot"],
                       age=np.asarray(D.load_age(ids)["y"], float), activity=np.asarray(D.load_activity(ids)["y"], float),
                       vsini=np.asarray(D.load_vsini(ids)["y"], float))
            rng = np.random.default_rng(SEED)
            sub = np.sort(rng.choice(len(ids), min(n_sub, len(ids)), replace=False))
            split = {}
            for t, y in lab.items():
                ok = rng.permutation(np.where(np.isfinite(y))[0])
                if a.quick: ok = ok[:4000]
                split[t] = (ok[: min(len(ok) // 2, 20000)], ok[len(ok) // 2:])
            region = dict(giant=lab["logg"] < 3.5, hot=lab["teff"] > 6500, cool=lab["teff"] < 4500, metal_poor=lab["feh"] < -0.5)
            region["bulk"] = ~np.any(list(region.values()), axis=0)
            LAT = lattices(lab["teff"], lab["logg"], lab["feh"], np.full(len(ids), np.nan), np.full(len(ids), np.nan))
            ref = np.stack([lab["teff"], lab["logg"]], 1)[sub]
            ref_ok = np.isfinite(ref).all(1)
            ref = (ref[ref_ok] - ref[ref_ok].mean(0)) / ref[ref_ok].std(0)
        assert np.array_equal(fe["ids"], ids), f"{run}: star set differs"
        spaces = [s for s in ("shared", "residual", "full") if s in fe]
        print(f"[run] {arm} seed {seed} {run} spaces {[(s, fe[s].shape[1]) for s in spaces]}", flush=True)

        # toep: Figure-1 lattice on the pooled shared token (largest exact availability signature of clean MS singles)
        # the test fold has no exact signature with 2,000 clean MS stars (largest 1,363), so the
        # pooled lattice uses every clean MS single (mixed availability); the per-survey lattices below are the clean test
        r = np.where(S["clean_ms"])[0]
        cc = cell(fe["shared"][r].astype(np.float64), S["teff"][r], **FIG1, with_arc=True)
        if cc is not None:
            b = boot_r2(fe["shared"][r].astype(np.float64), S["teff"][r], **FIG1, nboot=nboot, seed=SEED)
            add(arm, seed, "toep/fig1/r2", cc["r2"], len(r)); add(arm, seed, "toep/fig1/r2_boot_sd", np.nanstd(b), len(r))
            add(arm, seed, "toep/fig1/r2_arc", cc["r2_arc"], len(r))
            add(arm, seed, "toep/fig1/nodes_ok", sum(n == i for i, n in enumerate(cc["nodes"], 1)), len(r))
        for coord in ("teff", "logg", "feh"):
            L = LAT[coord]; xv = L["xv"]; lo, hi = L["rng"]
            base = S["clean"] & L["slice"] & np.isfinite(xv) & (xv >= lo) & (xv < hi)
            for m in MODS:
                r = np.where(base & fe["M"][m])[0]
                cc = cell(fe["S"][m][r].astype(np.float64), xv[r], lo, hi, L["nbins"], L["min_per_bin"])
                if cc is not None:
                    add(arm, seed, f"toep/{coord}:{m}/r2", cc["r2"], len(r))

        for s in spaces:
            X = fe[s]
            add(arm, seed, f"pr/{s}", part_ratio(X))
            Z = X[sub]
            if Z.shape[1] > 256:    # kNN in 1,792-d: PCA to 256 first (cost only)
                Zc = Z - Z.mean(0); Z = Zc @ np.linalg.svd(Zc[:8000], full_matrices=False)[2][:256].T
            e, es = dirichlet_ratio(Z[ref_ok], ref, 8, np.random.default_rng(SEED))
            add(arm, seed, f"dirichlet/{s}/E_over_shuffled", e / es, int(ref_ok.sum()))
            for k, v in latent_knn_stats(Z, {t: y[sub] for t, y in lab.items()}, 8).items():
                add(arm, seed, f"knn/{s}/{k}", v, len(sub))
            for t, y in lab.items():
                tr, te = split[t]
                r2, err = ridge(X, y, tr, te)
                add(arm, seed, f"ridge/{s}/{t}", r2, len(te))
                if s == "full":
                    for g, msk in region.items():
                        if msk[te].sum() >= 100:
                            add(arm, seed, f"region_mae/{t}/{g}", np.median(err[msk[te]]), int(msk[te].sum()))
            keep[(arm, seed, s)] = X[sub[:10000]].astype(np.float64)

        rng = np.random.default_rng(SEED)
        for p, q in PAIRS:
            both = np.where(fe["M"][p] & fe["M"][q])[0]
            if len(both) >= 500:
                v, n = retrieval(fe["S"][p][both], fe["S"][q][both], n_ret, rng)
                add(arm, seed, f"retr/{p}-{q}", v, n)

        if not a.quick:
            try:
                from analysis.gaussianity.run_all import analyse
                r = np.where(S["clean_ms"])[0][:N_MAX]
                df, _ = analyse(fe["shared"][r].astype(np.float64), arm, f"seed{seed}", "cross_sig", np.random.default_rng(SEED), True)
                df.to_csv(out / f"gauss_{arm}_s{seed}.csv", index=False)
                for (kind,), g in df.groupby(["kind"] if "kind" in df else [df.columns[0]]):
                    for col, v in g.median(numeric_only=True).items():
                        add(arm, seed, f"gauss/{kind}/median_{col}", v, len(r))
            except Exception:       # the battery must not die on this optional block
                traceback.print_exc()

        if arm not in [u[0] for u in umaps]:
            umaps.append((arm, {s: fe[s][sub] for s in spaces if s != "full"}))
        pd.DataFrame(rows).to_csv(out / "metrics_long.csv", index=False)   # partial results survive a crash
        del fe

    T = pd.DataFrame(rows); T.to_csv(out / "metrics_long.csv", index=False)

    for s in ("shared", "full"):
        ks = [k for k in keep if k[2] == s]
        C = pd.DataFrame([[cka(keep[i], keep[j]) for j in ks] for i in ks], index=[f"{k[0]}_s{k[1]}" for k in ks],
                         columns=[f"{k[0]}_s{k[1]}" for k in ks])
        C.to_csv(out / f"cka_{s}.csv"); print(f"\n== linear CKA, {s}\n{C.round(3).to_string()}", flush=True)

    P = T.pivot_table(index="metric", columns="arm", values="value", aggfunc=["mean", "std", "min", "max"])
    arms = list(dict.fromkeys(r[0] for r in runs))
    for x, y in itertools.combinations(arms, 2):
        if ("min", x) in P and ("min", y) in P:
            P[("separated", f"{x}|{y}")] = (P[("min", x)] > P[("max", y)]) | (P[("max", x)] < P[("min", y)])
    P.to_csv(out / "summary.csv")
    pd.set_option("display.width", 250, "display.max_rows", 2000, "display.max_columns", 60)
    print("\n== mean over seeds\n", P["mean"].round(4).to_string(), "\n\n== separated (all seeds of one arm on one side)\n",
          P["separated"].to_string() if "separated" in P else "n/a", flush=True)

    # umap: display only, no statistic is computed from it
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.append(os.environ.get("UMAP_LIB", ""))   # appended last: the container's numpy stays first
    import umap
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 13, "font.weight": "bold",
                         "axes.labelweight": "bold", "axes.titleweight": "bold"})
    panels = [(arm, s, Z) for arm, sp in umaps for s, Z in sp.items()]
    cols = [("teff", r"$T_{\rm eff}$ [K]"), ("logg", r"$\log g$"), ("feh", "[Fe/H]")]
    fig, ax = plt.subplots(len(panels), 3, figsize=(15, 4.6 * len(panels)), squeeze=False)
    for i, (arm, s, Z) in enumerate(panels):
        E = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42).fit_transform(Z)
        np.save(out / f"umap_{arm}_{s}.npy", E)
        for j, (t, tl) in enumerate(cols):
            y = lab[t][sub]; ok = np.isfinite(y)
            sc = ax[i, j].scatter(E[ok, 0], E[ok, 1], c=y[ok], s=1.5, cmap="magma_r", rasterized=True,
                                  vmin=np.percentile(y[ok], 1), vmax=np.percentile(y[ok], 99))
            ax[i, j].set_title(f"{arm}, {s}: {tl}"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            fig.colorbar(sc, ax=ax[i, j])
    fig.tight_layout(); fig.savefig(out / "umap_grid.png", dpi=130)
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
