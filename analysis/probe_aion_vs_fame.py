#!/usr/bin/env python3
"""AION-1 vs FAME on OUR labels, frozen-ridge, paired, train-size swept.

THE TWO ARMS
------------
Arm A  AION(Gaia XP)  vs  FAME gaia-only  (shared__gaia + residual__gaia, 256-d)
       Both read Gaia XP -- AION as 55+55 Gauss-Hermite coefficients, FAME as a
       SpectralViT over the 343-bin sampled spectrum. This isolates PRETRAINING
       (AION's 300M-3.1B params / 200M objects vs a 5.7M-star encoder). It is
       the controlled comparison and the real result.
       🚩 NOT "same photons" -- AION is ALSO fed parallax, ra/dec and 3 band
       fluxes, which FAME's gaia stream does not see. Arm A is same-SURVEY, not
       same-input.

ALL THREE AION SIZES, TOGETHER
------------------------------
Pass every variant to `--aion` at once (base 768-d/12L, large 1024-d/24L,
xlarge 2048-d/24L). Scoring only `aion-base` would leave any FAME win open to
"you used the small one"; `best_aion` in the output is the max over variants per
(target, n_train), i.e. AION at its best. One run means one intersection and one
test fold shared by every arm, so the size comparison is a paired difference.

Arm B  AION(all its modalities)  vs  FAME full latent (1,536-d)
       Best-vs-best CONTEXT, not a model comparison: FAME sees six modalities
       including light curves. Report it, never as "we beat AION".

🛑 RETRACTED 2026-08-05 — "AION IS GAIA-ONLY HERE" WAS A MEASUREMENT ERROR.
This file used to justify a Gaia-only AION with "coverage in its other surveys
is negligible (DESI EDR 2.0%, HSC 0.3%, Legacy DR10-south 25.9% with our Kepler
field in the north)". Both halves were wrong:
  * The 0.03% that anchored it was SDSS — a SPECTROSCOPIC survey with a sparse,
    colour-selected target list. The Legacy Survey is an IMAGING survey and
    catalogues everything it detects; the rate does not carry over.
  * "Our Kepler field is north" describes 5.0% of this sample. It is all-sky
    TESS, median dec +34.7 deg, 46% below dec +32 — inside DECaLS/DES.
TRUE measured coverage (1", full sample): **Legacy Survey DR10 51.9%**
(75,237 stars), DESI DR1 1.8%, SDSS DR17 0.3%. AION had been running at about
half strength. It is now fed every modality it actually has per star.

🚩 THE TWO SUBSET ARMS (--require). A multimodal AION embedding is built from a
different modality set star to star, so "which modalities were present" is a
latent variable correlated with sky position — the availability-leak trap this
project has hit before. Hence:
  RESTRICTED (`--require ls img`) every arm sees identical stars AND AION sees
       an identical modality set on all of them. This is the defensible headline.
  FULL (no --require) AION uses whatever each star has. This is AION's true
       ceiling on our sample, and is reported as such, not as a controlled test.

WHY A RIDGE AND NOT A FINE-TUNE
-------------------------------
A fine-tuned head rebuilds whatever the representation failed to deposit, so
different representations converge: naive JEPA sits at CHANCE for cross-modal
retrieval (R@1 0.0002 vs 0.960) yet WINS age after fine-tuning. The L_smooth
ablation hit the same wall (|dR2|<=0.013 fine-tuned vs 0.2+ under a ridge).
A ridge measures what is LINEARLY PRESENT.

🚩 PAIRING IS THE WHOLE POINT. AION cannot embed a star without a Gaia XP
spectrum, so the comparison runs on the INTERSECTION (has_aion & finite label)
and every arm sees the SAME rows, the SAME test fold and the SAME training
subsamples. Deltas are paired differences. Scoring FAME on its full sample and
AION on a subset would not be a comparison.

🚩 DIMENSIONS DIFFER ON PURPOSE (AION 768/1024, FAME-gaia 256, FAME-full 1536)
and are NOT matched here -- the question is what each model's own
representation supports. `--pca-match` optionally slices every arm to a common
width via nested PCA components if you want the capacity-controlled version.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "multimodal_alignment" / "evaluation" / "fine_tune"))
sys.path.insert(0, str(REPO / "analysis"))

from probe_lsmooth_learning_curve import (  # noqa: E402
    ALPHAS, CATALOG_TARGETS, MODS, build_targets, ridge_loocv)

N_GRID = [200, 500, 1000, 2000, 5000, 10000, 20000]
N_REPEATS = 5
TEST_FRAC = 0.25
MIN_TEST = 200


def _r2(y, p):
    ss = ((y - p) ** 2).sum()
    tt = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ss / tt) if tt > 0 else 0.0


def _auc(y, p):
    o = np.argsort(p)
    r = np.empty(len(p), float)
    r[o] = np.arange(1, len(p) + 1)
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # 🔑 MULTIPLE AION FILES IN ONE RUN, not one run per model. The fold split
    # depends on `ok`, which ANDs in each view's finite mask -- so scoring
    # base/large/xlarge in separate runs could silently give them different test
    # sets if their NaN patterns ever differ. Passing them together forces one
    # intersection, one test fold, one set of training subsamples for all arms,
    # which is what makes the size comparison a PAIRED difference.
    ap.add_argument("--aion", required=True, nargs="+",
                    help="one or more npz from run_aion_embeddings.py. View names "
                         "come from each file's `model` field; pass `name=path` to "
                         "set one explicitly, which you MUST do when two files "
                         "share a model (e.g. gaia-only vs multimodal aion-base).")
    # 🔑 THE RESTRICTED ARM. AION's non-Gaia modalities cover only part of the
    # sample (Legacy Survey scalars 51.9%, 4-band DECam images ~25%), so a
    # multimodal AION embedding is built from a different modality set star to
    # star. Restricting to one coverage pattern makes every arm see identical
    # stars AND identical AION inputs -- otherwise "which modalities were
    # present" is a latent variable correlated with sky position, which is the
    # availability-leak trap this project has hit before.
    ap.add_argument("--require", nargs="*", default=[],
                    choices=["ls", "img", "desi", "sdss"],
                    help="restrict the intersection to stars having these AION "
                         "modalities (default: none = the masked full sample)")
    ap.add_argument("--fame", required=True,
                    help="FAME features_test.npz (needs shared__*/residual__* "
                         "for the gaia-only and full views)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="age,activity,vsini,binarity,logprot")
    ap.add_argument("--catalog-targets", default=",".join(CATALOG_TARGETS),
                    help="positive controls. NOTE plx is an AION INPUT "
                         "(GaiaParallax) and is in FAME's aux -- near-circular "
                         "for both, keep it only as a plumbing check.")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda",
                    help="'cuda' runs the ridge SVD on the GPU (see ridge_gpu.py); "
                         "'cpu' uses the original numpy ridge_loocv. Numerically "
                         "equivalent -- check with --verify.")
    ap.add_argument("--verify", type=int, default=0,
                    help="before probing, compare N GPU predictions against the "
                         "numpy path on real data and report max |diff|")
    ap.add_argument("--pca-match", type=int, default=0,
                    help="slice every arm to this width via nested PCA "
                         "components (0 = native widths, the default)")
    ap.add_argument("--exclude-ids", default=None,
                    help="npy of int64 star_ids to DROP from the intersection, "
                         "e.g. an external model's TRAINING stars (Leung & Bovy "
                         "clean arm). Default None = no exclusion.")
    args = ap.parse_args()

    t0 = time.time()
    F = np.load(args.fame, allow_pickle=True)
    fids = np.asarray(F["star_ids"]).astype("int64")

    views: dict[str, np.ndarray] = {}
    aion_models: dict[str, str] = {}
    has_aion = np.ones(len(fids), bool)
    cover: dict[str, np.ndarray] = {}
    for spec in args.aion:
        label, _, path = spec.rpartition("=")
        A = np.load(path)
        if not np.array_equal(A["star_ids"].astype("int64"), fids):
            raise SystemExit(f"[fatal] {path}: star_ids differ from FAME -- "
                             "run_aion_embeddings.py must be given the SAME "
                             "--star-ids file the FAME features were dumped over.")
        # aion-base -> "aion_base"; a single file keeps the historic name "aion"
        # so old CSVs/figures that key on it keep working.
        mdl = str(A["model"])
        name = label or ("aion" if len(args.aion) == 1 else
                         "aion_" + mdl.rsplit("/", 1)[-1]
                         .replace("aion-", "").replace("-", "_"))
        if name in views:
            raise SystemExit(
                f"[fatal] duplicate view name {name!r}. Two files share the "
                f"model {mdl!r} — pass `name=path` to tell them apart, e.g. "
                f"aion_mm={path}")
        views[name] = A["aion_emb"].astype(np.float64)
        aion_models[name] = mdl
        has_aion &= A["has_aion"].astype(bool)
        # 🐞 OR, not AND. `--require ls` asks "was this star's MULTIMODAL
        # embedding actually built with Legacy Survey", and the paired
        # Gaia-only view deliberately reports has_ls=False for every star.
        # ANDing across views drove the intersection to zero and silently
        # skipped every target.
        for m in ("ls", "img", "desi", "sdss"):
            if f"has_{m}" in A.files:
                cover[m] = cover.get(m, np.zeros(len(fids), bool)) | \
                    A[f"has_{m}"].astype(bool)
        print(f"[load] {name:12s} {mdl:28s} dim={views[name].shape[1]:5d} "
              f"{A['has_aion'].astype(bool).sum()} embedded", flush=True)
    print(f"[load] {len(has_aion)} stars, {has_aion.sum()} embeddable by ALL "
          f"AION variants ({100 * has_aion.mean():.1f}%)", flush=True)
    for m in sorted(cover):
        print(f"       coverage {m:5s} {cover[m].sum():7d} "
              f"({100 * cover[m].mean():.1f}%)", flush=True)
    for m in args.require:
        if m not in cover:
            raise SystemExit(f"[fatal] --require {m}: no `has_{m}` in the AION "
                             "npz — was it built by the multimodal "
                             "run_aion_embeddings.py?")
        has_aion &= cover[m]
    if args.require:
        print(f"[arm ] RESTRICTED to stars with {'+'.join(args.require)}: "
              f"{has_aion.sum()} stars", flush=True)
    else:
        print("[arm ] full sample (AION uses whatever modalities each star has)",
              flush=True)
    if args.exclude_ids:
        ex = np.load(args.exclude_ids).astype("int64")
        drop = np.isin(fids, ex)
        print(f"[arm ] EXCLUDING {int(drop.sum())} stars listed in "
              f"{args.exclude_ids} ({int((drop & has_aion).sum())} of them were "
              f"embeddable) -> {int((has_aion & ~drop).sum())} remain", flush=True)
        has_aion &= ~drop
    gaia_cols = [c for c in ("shared__gaia", "residual__gaia") if c in F.files]
    if not gaia_cols:
        raise SystemExit("[fatal] FAME file has no shared__gaia/residual__gaia "
                         "-- dump with --save-per-modality; Arm A needs them.")
    views["fame_gaia"] = np.concatenate([F[c] for c in gaia_cols],
                                        axis=1).astype(np.float64)
    permod = [f"{p}__{m}" for m in MODS for p in ("shared", "residual")]
    if all(c in F.files for c in permod):
        views["fame_full"] = np.concatenate([F[c] for c in permod],
                                            axis=1).astype(np.float64)
    else:
        print("[warn] no full per-modality latent -> Arm B skipped", flush=True)
    for k, v in views.items():
        print(f"  view {k:11s} dim={v.shape[1]}", flush=True)

    if args.pca_match:
        from sklearn.decomposition import PCA
        for k, v in list(views.items()):
            if v.shape[1] > args.pca_match:
                fin = np.isfinite(v).all(1)
                p = PCA(n_components=args.pca_match, random_state=0).fit(v[fin & has_aion])
                out = np.full((len(v), args.pca_match), np.nan)
                out[fin] = p.transform(v[fin])
                views[k] = out
        print(f"[pca ] all arms sliced to {args.pca_match} components", flush=True)

    want = [t.strip() for t in args.targets.split(",") if t.strip()]
    cat_want = tuple(t.strip() for t in args.catalog_targets.split(",") if t.strip())
    targets = build_targets(F, want, catalog=cat_want)
    print(f"[tgts] {list(targets)}", flush=True)

    from ridge_gpu import make_ridge  # noqa: E402
    ridge = make_ridge(args.device)
    print(f"[ridge] device={args.device}", flush=True)

    if args.verify:
        # Real data, real widths -- a synthetic check would not exercise the
        # rank-deficient / underdetermined branches the guard exists for.
        vt = next(iter(build_targets(F, [], catalog=("teff",)).values()))
        yv = np.asarray(vt["y"], float)
        okv = has_aion & np.isfinite(yv)
        for v in views.values():
            okv &= np.isfinite(v).all(axis=1)
        iv = np.flatnonzero(okv)[: args.verify + 500]
        rv = np.random.RandomState(0)
        worst = 0.0
        for k, V in views.items():
            tr, te = iv[: args.verify], iv[args.verify: args.verify + 500]
            a = ridge_loocv(V[tr], yv[tr], V[te], ALPHAS)
            b = ridge(V[tr], yv[tr], V[te], ALPHAS)
            d = float(np.max(np.abs(a - b)))
            worst = max(worst, d)
            print(f"  [verify] {k:11s} max|gpu-cpu| = {d:.3e}", flush=True)
        if worst > 1e-6:
            raise SystemExit(f"[fatal] GPU ridge disagrees with numpy ({worst:.2e})")
        print(f"  [verify] OK, worst {worst:.2e}", flush=True)

    rng0 = np.random.RandomState(args.seed)
    rows = []
    for tname, tinfo in targets.items():
        y = np.asarray(tinfo["y"], float)
        binary = tinfo["kind"] == "binary"
        # 🔑 the intersection: AION-embeddable AND labelled AND finite features
        ok = has_aion & np.isfinite(y)
        for v in views.values():
            ok &= np.isfinite(v).all(axis=1)
        idx = np.flatnonzero(ok)
        if binary:
            pos = int((y[idx] == 1).sum())
            neg = int((y[idx] == 0).sum())
            if min(pos, neg) < 50:
                print(f"  [skip] {tname}: {pos} pos / {neg} neg after "
                      "intersection", flush=True)
                continue
        if len(idx) < MIN_TEST * 2:
            print(f"  [skip] {tname}: only {len(idx)} usable stars", flush=True)
            continue

        perm = idx.copy()
        rng0.shuffle(perm)
        n_te = max(MIN_TEST, int(round(TEST_FRAC * len(perm))))
        te, pool = perm[:n_te], perm[n_te:]
        metric = _auc if binary else _r2
        print(f"\n### {tname}  n={len(idx)}  pool={len(pool)} test={len(te)}"
              f"  ({'AUC' if binary else 'R2'})", flush=True)

        for n_tr in [n for n in N_GRID if n <= len(pool)]:
            acc: dict[str, list[float]] = {k: [] for k in views}
            for rep in range(args.repeats):
                r = np.random.RandomState(args.seed * 1000 + rep)
                sub = r.choice(pool, size=n_tr, replace=False)
                for k, v in views.items():
                    p = ridge(v[sub], y[sub], v[te], ALPHAS)
                    acc[k].append(metric(y[te], p))
            row = dict(target=tname, kind=tinfo["kind"], n_train=n_tr,
                       n_pool=len(pool), n_test=len(te), repeats=args.repeats)
            for k in views:
                row[k] = float(np.mean(acc[k]))
                row[f"{k}_sd"] = float(np.std(acc[k], ddof=1)) if args.repeats > 1 else 0.0
            # Arm A/B deltas per AION variant. `best_aion` is the max over
            # variants -- the honest "AION at its best" number, so a FAME win is
            # never an artifact of having picked the small model.
            for k in aion_models:
                row[f"delta_A_{k}_minus_famegaia"] = row[k] - row["fame_gaia"]
                if "fame_full" in views:
                    row[f"delta_B_{k}_minus_famefull"] = row[k] - row["fame_full"]
            row["best_aion"] = max(row[k] for k in aion_models)
            row["best_aion_view"] = max(aion_models, key=lambda k: row[k])
            rows.append(row)
            msg = f"  n={n_tr:6d}  " + "  ".join(
                f"{k} {row[k]:.4f}" for k in aion_models)
            msg += f"  | fame_gaia {row['fame_gaia']:.4f}"
            if "fame_full" in views:
                msg += f"  fame_full {row['fame_full']:.4f}"
            msg += f"  | best={row['best_aion_view']}"
            print(msg, flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "aion_vs_fame.csv", index=False)
    with open(out / "meta.json", "w") as f:
        json.dump(dict(aion=[str(p) for p in args.aion], fame=str(args.fame),
                       aion_models=aion_models, pool=str(A["pool"]),
                       dims={k: int(v.shape[1]) for k, v in views.items()},
                       n_with_aion=int(has_aion.sum()), n_total=int(len(has_aion)),
                       require=list(args.require),
                       exclude_ids=args.exclude_ids,
                       coverage={m: int(v.sum()) for m, v in cover.items()},
                       pca_match=args.pca_match, seed=args.seed,
                       repeats=args.repeats, elapsed_s=time.time() - t0),
                  f, indent=2)
    print(f"\n[done] {len(df)} rows in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
