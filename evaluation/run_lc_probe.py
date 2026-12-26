#!/usr/bin/env python3
"""Run analysis/probe_lsmooth_learning_curve.py UNCHANGED, with three optional
wrapper-level interventions (none of which edits the repo):

  --exclude <npy>     star ids whose LABEL is set to NaN before the probe sees it
                      (they then drop out of n_labelled, the test fold and the
                      training pool exactly as unlabelled stars do). This is the
                      leak-free restriction: probe stars = complement.
  --alpha-floor <a>   restrict the ridge alpha grid to alphas >= a.
  --max-n <n>         score only n_train <= n for EVERY view (draws for larger
                      n are still made, so the RNG stream is untouched).
  --restrict <npz>    per-target star ids (npz key = target name): labels of
                      every OTHER star are set to NaN, so train pool and test
                      fold both come from the subset. Targets with no key
                      are untouched.
  --eval-restrict <npz>  per-target star ids: fit on the full pool as usual but
                      score R^2 only on the test-fold stars in the subset.
                      The fold is the probe's own
                      RandomState(seed+991) draw, replayed here.

Everything after `--` is passed verbatim to the probe's argparse.
The probe's ridge is its own numpy `ridge_loocv` (CPU); no GPU involved.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathfix  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--exclude", default="")
ap.add_argument("--alpha-floor", type=float, default=None)
ap.add_argument("--max-n", type=int, default=None)
ap.add_argument("--encoder", action="append", default=[], help="name=run_dir: override a built-in ENCODERS entry (ablation, seedtwin); control goes through the probe's own --control-run")
ap.add_argument("--min-n", type=int, default=None, help="score only n_train >= this (draws for smaller n still made, RNG untouched); ridge returns NaN below it")
ap.add_argument("--restrict", default="")
ap.add_argument("--eval-restrict", default="")
ap.add_argument("--device", default="cpu", help="cuda -> analysis/ridge_gpu.ridge_loocv_torch (same algorithm, float64; agrees with numpy to ~1e-10)")
ap.add_argument("--zi-run", default="", help="run dir holding probe_raw_tokens.npz for the zi_pca baseline (default: the paper run)")
ap.add_argument("--astrometry-view", action="store_true", help="add view full_latent1792 = full_latent1536 + the astrometry token (runs with aux_as_modality)")
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

M = pathfix.M
os.chdir(M)
sys.path.insert(0, M)
sys.path.insert(0, f"{M}/analysis")
sys.path.insert(0, f"{M}/multimodal_alignment/evaluation/fine_tune")
import datasets as D  # noqa
print("[wrap] patched datasets consts:", pathfix.patch_module(D))
import probe_lsmooth_learning_curve as P  # noqa
print("[wrap] patched probe consts:", pathfix.patch_module(P))

if args.exclude:
    excl = np.load(args.exclude).astype(np.int64)
    _orig = P.build_targets

    def build_targets_masked(feat, want, catalog=P.CATALOG_TARGETS):
        out = _orig(feat, want, catalog=catalog)
        m = np.isin(np.asarray(feat["star_ids"]).astype(np.int64), excl)
        for k, v in out.items():
            y = np.asarray(v["y"], float).copy()
            n0 = int(np.isfinite(y).sum())
            y[m] = np.nan
            v["y"] = y
            print(f"[wrap] exclude {k}: labelled {n0} -> {int(np.isfinite(y).sum())}", flush=True)
        return out
    P.build_targets = build_targets_masked
    print(f"[wrap] exclusion list {args.exclude}: {len(excl)} ids")

if args.restrict or args.eval_restrict:
    keep = dict(np.load(args.restrict)) if args.restrict else {}
    ev = dict(np.load(args.eval_restrict)) if args.eval_restrict else {}
    probe_seed = argparse.ArgumentParser(add_help=False)
    probe_seed.add_argument("--seed", type=int, default=0)
    probe_seed = probe_seed.parse_known_args(rest)[0].seed
    EVAL, HITS = {}, {}
    _inner = P.build_targets

    def build_targets_subset(feat, want, catalog=P.CATALOG_TARGETS):
        out = _inner(feat, want, catalog=catalog)
        sids = np.asarray(feat["star_ids"]).astype(np.int64)
        for k, v in out.items():
            y = np.asarray(v["y"], float).copy()
            if k in keep:
                n0 = int(np.isfinite(y).sum())
                y[~np.isin(sids, keep[k].astype(np.int64))] = np.nan
                v["y"] = y
                print(f"[wrap] restrict {k}: labelled {n0} -> {int(np.isfinite(y).sum())}", flush=True)
            elif args.restrict:
                print(f"[wrap] restrict {k}: no key, untouched", flush=True)
            if k in ev:
                idx = np.flatnonzero(np.isfinite(y))
                # replay of probe_lsmooth_learning_curve.main()'s test fold
                te = np.random.RandomState(probe_seed + 991).permutation(len(idx))[:max(P.MIN_TEST, int(P.TEST_FRAC * len(idx)))]
                m = np.isin(sids[idx][te], ev[k].astype(np.int64))
                EVAL[y[idx][te].tobytes()] = (k, m)
                HITS[k] = 0
                print(f"[wrap] eval-restrict {k}: score on {int(m.sum())}/{len(te)} test stars", flush=True)
        return out
    P.build_targets = build_targets_subset

    if ev:
        _r2 = P.r2_score

        def r2_eval_subset(y, p):
            hit = EVAL.get(np.asarray(y, float).tobytes())
            if hit is None:
                return _r2(y, p)
            HITS[hit[0]] += 1
            return _r2(np.asarray(y)[hit[1]], np.asarray(p)[hit[1]])
        P.r2_score = r2_eval_subset

if args.alpha_floor is not None:
    P.ALPHAS = P.ALPHAS[P.ALPHAS >= args.alpha_floor]
    print(f"[wrap] alpha floor {args.alpha_floor}: {len(P.ALPHAS)} alphas, min {P.ALPHAS.min():.3g}")

if args.max_n is not None:
    for v in list(P.VIEWS) + ["full_latent1536"]:
        P.VIEW_MAX_N[v] = args.max_n
    print(f"[wrap] scoring only n_train <= {args.max_n}")

if args.zi_run:
    P.ZI_CACHE_RUN = args.zi_run
    print(f"[wrap] zi_pca cache from {args.zi_run}")

if args.astrometry_view:
    P.VIEWS["full_latent1792"] = list(P.VIEWS["full_latent1536"]) + ["shared__astrometry", "residual__astrometry"]
    P.VIEW_MAX_N["full_latent1792"] = P.VIEW_MAX_N["full_latent1536"]
    print("[wrap] extra view full_latent1792 (six surveys + astrometry token)")

for spec in args.encoder:
    name, run = spec.split("=", 1)
    assert name in P.ENCODERS, f"--encoder {name!r} is not a built-in ({sorted(P.ENCODERS)})"
    P.ENCODERS[name] = run
    print(f"[wrap] encoder override {name} -> {run}")

if args.min_n is not None:
    _rl = P.ridge_loocv

    def _ridge_min_n(Xtr, ytr, Xte, alphas, _m=args.min_n):
        if len(ytr) < _m:
            return np.full(len(Xte), np.nan)
        return _rl(Xtr, ytr, Xte, alphas)
    P.ridge_loocv = _ridge_min_n
    print(f"[wrap] scoring only n_train >= {args.min_n} (NaN below)")

if args.device != "cpu":
    from ridge_gpu import ridge_loocv_torch
    P.ridge_loocv = lambda Xtr, ytr, Xte, alphas, _d=args.device: ridge_loocv_torch(Xtr, ytr, Xte, alphas, _d)
    print(f"[wrap] ridge on {args.device} (ridge_gpu.ridge_loocv_torch)", flush=True)
sys.argv = ["probe_lsmooth_learning_curve.py"] + rest
print("[wrap] argv:", sys.argv, flush=True)
P.main()
if args.eval_restrict:
    print(f"[wrap] eval-restrict scored calls per target: {HITS}", flush=True)
    assert all(HITS.values()), f"eval-restrict never matched a test fold: {HITS}"
