"""Single XGBoost age predictor on FROZEN features — capacity sweep.

A fair head-to-head with ``age_transformer.py`` (frozen version): same frozen
DualStreamBackbone features, same TARS-enriched labels (``load_age``), same loss
reweighting (1/density young upsample x flat cluster-member boost -> XGB
``sample_weight``), same PMS cut, same clean/full splits, same CQR bands, same
per-cluster / R^2 / MAE eval and prediction-CSV schema. The ONLY thing that
changes is the head: a gradient-boosted tree ensemble instead of a transformer.

Motivation
----------
In the pre-TARS regime-split experiment (memory ``age_regime_split``) a *single*
XGBoost was the WORST arm — trees cannot extrapolate, so fit on the old-dominated
label mass they pegged young rapid rotators at the local mean (R^2_young strongly
negative). This re-tests that conclusion now that the new TARS gyro ages add real
young-star label density: with the young tail upsampled (``--density-alpha``) and
every coeval open-cluster member boosted (``--cluster-weight``), does a single
tree model finally hold both regimes? Capacity is swept (tree depth x ensemble
size) to see whether the failure was capacity or fundamentally extrapolation.

Features (the frozen representation the FROZEN transformer head also consumes):
for every age-labelled aligned star, the frozen backbone's per-modality
(shared d_shared, residual d_res) outputs are concatenated, absent modalities
zeroed, plus a per-modality presence bit and the aux vector ->
``len(mods)*(d_shared+d_res) + len(mods) + aux_dim`` flat dims. Built once and
reused across the whole sweep and both splits.

    python -m multimodal_alignment.evaluation.fine_tune.age_xgb \
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
        --raw-cache .../age_raw_tokens_tars.npz \
        --capacity-sweep --split both \
        --density-alpha 1.0 --cluster-weight 10.0 --min-age-myr 50
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import torch

from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint,
)
from multimodal_alignment.evaluation.fine_tune.datasets import load_age
from multimodal_alignment.evaluation.fine_tune import runner as R
from multimodal_alignment.evaluation.fine_tune.age_regime_split import (
    QUANTILES, cqr_adjust, evaluate, plot_truth_vs_pred,
)
from multimodal_alignment.evaluation.fine_tune.age_transformer import (
    extract_raw, RawStore,
)

# Capacity sweep: gradient-boosted trees have two capacity knobs — per-tree depth
# and ensemble size. We grow depth (the dominant complexity axis for tabular
# tasks) over 8 rungs and let n_estimators be large + early-stopped, so each rung
# uses exactly as many trees as its depth can productively absorb (recorded as
# n_estimators_best). learning_rate is held fixed; deeper => fewer effective trees.
XGB_SWEEP = [
    dict(max_depth=2),
    dict(max_depth=3),
    dict(max_depth=4),
    dict(max_depth=5),
    dict(max_depth=6),
    dict(max_depth=8),
    dict(max_depth=10),
    dict(max_depth=12),
]


# --------------------------------------------------------------------------- #
# 1. frozen-feature matrix (one batched pass through the frozen backbone)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def build_features(store: RawStore, module, device, batch: int = 8192):
    """Flatten the frozen backbone's per-modality (shared, residual) outputs into
    a dense [N, D] table — the SAME representation the frozen transformer head
    sees. Absent modalities are zeroed and flagged with a presence bit; the aux
    vector is appended raw."""
    bb = module.latent_backbone.eval()
    mods = store.mods
    N = len(store.star_ids)
    feats: list[np.ndarray] = []
    t0 = time.time()
    for s in range(0, N, batch):
        idx = np.arange(s, min(s + batch, N))
        z, mask, aux = store.batch(idx)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda",
                                dtype=torch.bfloat16):
            sh, rd = bb(z, mask, aux)
        cols = []
        for m in mods:
            mm = mask[m].float().unsqueeze(1)        # [b,1] zero-out absent mod
            cols.append(sh[m].float() * mm)
            cols.append(rd[m].float() * mm)
        cols.append(torch.stack([mask[m].float() for m in mods], dim=1))  # presence
        cols.append(aux.float())
        feats.append(torch.cat(cols, dim=1).cpu().numpy().astype(np.float32))
    X = np.concatenate(feats, axis=0)
    d_per = module.config.d_shared + module.config.d_res
    print(f"[feat] frozen-feature matrix {X.shape} in {time.time()-t0:.1f}s "
          f"({len(mods)} mods x {d_per} + {len(mods)} presence + {aux.shape[1]} aux)")
    return X


# --------------------------------------------------------------------------- #
# 2. fit one XGBoost (multi-quantile) on a split, conformalize
# --------------------------------------------------------------------------- #
def _sample_weights(y, tr, density_alpha, cluster_weight, is_member):
    """Identical recipe to age_transformer.train_predict: young 1/density upsample
    x flat cluster-member boost, renormalised to mean 1."""
    w = (R._density_weights(y[tr], density_alpha) if density_alpha > 0
         else np.ones(len(tr), np.float32))
    boost = np.where(np.asarray(is_member, bool)[tr], cluster_weight, 1.0).astype(np.float32)
    w = (w * boost)
    return (w / w.mean()).astype(np.float32)


def fit_xgb(X, y, tr, cal, te, *, sample_weight, max_depth, n_estimators,
            learning_rate, subsample, colsample, min_child_weight, reg_lambda,
            early_stopping_rounds, val_frac, seed, device):
    """Fit a multi-quantile XGBoost on tr (carved val for early stop), predict
    the 5 quantiles on cal+te, split-conformalize. Returns (yp, q_cqr, info)."""
    import xgboost as xgb
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(tr))
    n_val = max(256, int(len(tr) * val_frac))
    val = tr[perm[:n_val]]
    fit = tr[perm[n_val:]]
    w_fit = sample_weight[perm[n_val:]]

    common = dict(
        objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=subsample, colsample_bytree=colsample,
        min_child_weight=min_child_weight, reg_lambda=reg_lambda,
        tree_method="hist", early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
    )
    t0 = time.time()
    try:
        if device.type != "cuda":
            raise RuntimeError("no cuda")
        model = xgb.XGBRegressor(device="cuda", **common)
        model.fit(X[fit], y[fit], sample_weight=w_fit,
                  eval_set=[(X[val], y[val])], verbose=False)
        used = "cuda"
    except Exception as e:           # multi-quantile GPU unsupported on some builds
        print(f"  [xgb] GPU fit failed ({type(e).__name__}: {str(e)[:80]}); CPU fallback")
        model = xgb.XGBRegressor(device="cpu", n_jobs=16, **common)
        model.fit(X[fit], y[fit], sample_weight=w_fit,
                  eval_set=[(X[val], y[val])], verbose=False)
        used = "cpu"

    def predict_q(idx):
        q = np.asarray(model.predict(X[idx]), dtype=float)
        return np.sort(q, axis=1)                  # enforce monotone quantiles
    q_cal = predict_q(cal)
    q_te = predict_q(te)
    q_cqr = cqr_adjust(q_cal, y[cal], q_te)
    yp = q_te[:, 2].copy()                          # median (index of 0.5)
    best_it = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
    info = {"n_estimators_best": best_it + 1, "max_depth": max_depth,
            "n_fit": int(len(fit)), "device": used, "fit_s": round(time.time() - t0, 1)}
    print(f"  fit({used}) depth={max_depth} trees={best_it+1} in {info['fit_s']}s")
    return yp, q_cqr, info


# --------------------------------------------------------------------------- #
# 3. one split end-to-end (mirrors age_transformer.run_split)
# --------------------------------------------------------------------------- #
def run_split(X, store, module, run_dir, split, thr_z, pms_z, args, out_dir,
              device, cap=None):
    max_depth = cap["max_depth"] if cap else args.max_depth
    cfg = json.load(open(run_dir / "config.json"))
    star_ids = store.star_ids
    age = load_age(star_ids)
    y = np.asarray(age["y"], dtype=float)
    clusters = np.asarray(age["meta"]["cluster_id"], dtype=object)
    is_member = np.array([len(str(c)) > 0 for c in clusters])

    fin = np.isfinite(y)
    eligible = np.flatnonzero(fin & (y >= pms_z))
    n_drop = int((fin & (y < pms_z)).sum())
    print(f"\n=== {split} split === dropped {n_drop} PMS stars "
          f"(< {10**pms_z*1e3:.0f} Myr); eligible={len(eligible)}")

    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    print(f"  n_tr={len(tr)} n_cal={len(cal)} n_te={len(te)} "
          f"| boundary={10**thr_z*1e3:.0f} Myr "
          f"(young tr={int((y[tr]<thr_z).sum())}, te={int((y[te]<thr_z).sum())})")

    w = _sample_weights(y, tr, args.density_alpha, args.cluster_weight, is_member)
    n_clu = int(is_member[tr].sum())
    print(f"  weights: density_alpha={args.density_alpha} "
          f"cluster_weight={args.cluster_weight}x (members in train={n_clu}; "
          f"w range [{w.min():.2f},{w.max():.2f}])")

    yp, q_cqr, info = fit_xgb(
        X, y, tr, cal, te, sample_weight=w,
        max_depth=max_depth, n_estimators=args.n_estimators,
        learning_rate=args.learning_rate, subsample=args.subsample,
        colsample=args.colsample, min_child_weight=args.min_child_weight,
        reg_lambda=args.reg_lambda, early_stopping_rounds=args.early_stopping_rounds,
        val_frac=0.1, seed=42, device=device)

    arm = (f"xgb_d{max_depth}_n{info['n_estimators_best']}" if cap else "xgb")
    yt = y[te]; clu_te = clusters[te]
    res, tab = evaluate(arm, yt, yp, q_cqr, clu_te, thr_z, args.min_cluster_n)
    res.update(max_depth=max_depth, n_estimators_best=info["n_estimators_best"],
               device=info["device"])
    summ = pd.DataFrame([res]).set_index("arm")
    print("\n--- summary (single XGBoost, no split) ---")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    print("\n--- per-cluster |bias| (dex), youngest -> oldest ---")
    print(tab[["n", "age_myr", "absbias", "pred_std", "w95"]]
          .sort_values("age_myr").round(3).to_string())
    print("  (single XGB was the WORST arm pre-TARS, see age_regime_split; "
          "transformer frozen ref: R2_all ~0.55, MAE_young ~0.18)")

    out_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_dir / f"summary__{split}__{arm}.csv")
    tab.sort_values("age_myr").to_csv(out_dir / f"per_cluster__{split}__{arm}.csv")
    plot_truth_vs_pred({arm: (yp, q_cqr)}, yt, clu_te, thr_z,
                       out_dir / f"cluster_truth_vs_pred__{split}__{arm}.png",
                       split, args.min_cluster_n)

    if args.dump_predictions:
        w95 = q_cqr[:, 4] - q_cqr[:, 0]
        pd.DataFrame({
            "gaia_source_id": star_ids[te], "split": split, "version": arm,
            "y_true": yt, "y_pred": yp,
            "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
            "q84": q_cqr[:, 3], "q975": q_cqr[:, 4], "w95": w95,
            "age_myr_true": 10 ** yt * 1e3, "age_myr_pred": 10 ** yp * 1e3,
            "cluster_id": clu_te,
            "age_source": np.asarray(age["meta"]["age_consensus_source"])[te],
        }).to_csv(out_dir / f"predictions__{split}__{arm}.csv", index=False)
        print(f"  dumped predictions -> predictions__{split}__{arm}.csv")
    print(f"\nartifacts -> {out_dir}")
    return res


# --------------------------------------------------------------------------- #
# 4. capacity-sweep plot
# --------------------------------------------------------------------------- #
def plot_sweep(df: pd.DataFrame, split: str, out: Path):
    import matplotlib.pyplot as plt
    df = df.sort_values("max_depth")
    x = df["max_depth"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(x, df["R2_all"], "o-", label="R² all", color="#1f77b4")
    ax.plot(x, df["R2_young"], "s-", label="R² young (<1 Gyr)", color="#d62728")
    ax.plot(x, df["R2_old"], "^-", label="R² old", color="#2ca02c")
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.set(xlabel="max_depth", ylabel="R²", title=f"XGB capacity sweep — R² ({split})")
    ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(x, df["MAE_young"], "s-", label="MAE young", color="#d62728")
    ax.plot(x, df["MAE_old"], "^-", label="MAE old", color="#2ca02c")
    ax.plot(x, df["scatter_young_cl"], "o--", label="young within-cluster σ",
            color="#ff7f0e")
    ax.set(xlabel="max_depth", ylabel="dex", title=f"XGB capacity sweep — error ({split})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  sweep plot -> {out}")


# --------------------------------------------------------------------------- #
# 5. main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="raw per-modality token cache (.npz); shared with age_transformer")
    ap.add_argument("--split", default="both", choices=["clean", "full", "both"])
    ap.add_argument("--boundary-gyr", type=float, default=1.0,
                    help="young/old boundary for REPORTING only (no split is used)")
    ap.add_argument("--min-age-myr", type=float, default=50.0,
                    help="drop stars younger than this (pre-MS, gyro-invalid)")
    # loss reweighting (identical knobs to age_transformer)
    ap.add_argument("--density-alpha", type=float, default=1.0)
    ap.add_argument("--cluster-weight", type=float, default=10.0)
    # xgboost capacity
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--capacity-sweep", action="store_true",
                    help="sweep the 8 XGB_SWEEP depths (2..12) instead of one fixed depth")
    ap.add_argument("--n-estimators", dest="n_estimators", type=int, default=3000)
    ap.add_argument("--learning-rate", dest="learning_rate", type=float, default=0.03)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample", type=float, default=0.8)
    ap.add_argument("--min-child-weight", dest="min_child_weight", type=float, default=5.0)
    ap.add_argument("--reg-lambda", dest="reg_lambda", type=float, default=1.0)
    ap.add_argument("--early-stopping-rounds", dest="early_stopping_rounds",
                    type=int, default=50)
    # extraction + io
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--min-cluster-n", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dump-predictions", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    raw_cache = args.raw_cache or (args.run_dir / "age_raw_tokens.npz")
    raw = extract_raw(args.run_dir, args.checkpoint, raw_cache,
                      args.extract_batch_size, args.num_workers)
    store = RawStore(raw, device)

    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint),
                      map_location="cpu", weights_only=False)
    # attach_v1_backbone_shim: no-op on encoders that already have a real
    # DualStreamBackbone (astro_perceiver). On the backbone-free encoders
    # (align_vanilla_*, align_naive_vicreg/jepa) latent_backbone is None and
    # the frozen-feature builder would AttributeError; the shim exposes the
    # per-modality shared/residual heads under that slot instead.
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    print(f"module {module.num_parameters():,} params | frozen-feature XGBoost")

    # frozen-feature matrix: built ONCE, reused across the whole sweep + both splits
    X = build_features(store, module, device)

    pms_z = np.log10(args.min_age_myr / 1e3)
    thr_z = np.log10(args.boundary_gyr)
    out_dir = args.out_dir or (args.run_dir / "age_xgb")

    splits = ["clean", "full"] if args.split == "both" else [args.split]
    for sp in splits:
        if args.capacity_sweep:
            rows = []
            for i, c in enumerate(XGB_SWEEP):
                print(f"\n########## xgb sweep [{i+1}/{len(XGB_SWEEP)}] "
                      f"max_depth={c['max_depth']} ({sp}) ##########")
                rows.append(run_split(X, store, module, args.run_dir, sp, thr_z,
                                      pms_z, args, out_dir, device, cap=c))
            df = pd.DataFrame(rows).set_index("arm")
            out_dir.mkdir(parents=True, exist_ok=True)
            cols = ["max_depth", "n_estimators_best", "R2_all", "R2_young",
                    "R2_old", "MAE_young", "MAE_old", "bias_young",
                    "scatter_young_cl", "scatter_all_cl", "w95_young"]
            df = df[[c for c in cols if c in df.columns]]
            df.to_csv(out_dir / f"capacity_sweep__{sp}.csv")
            print(f"\n===== XGB capacity sweep summary ({sp}) =====")
            print(df.round(3).to_string())
            plot_sweep(df.reset_index(), sp, out_dir / f"capacity_sweep__{sp}.png")
        else:
            run_split(X, store, module, args.run_dir, sp, thr_z, pms_z, args,
                      out_dir, device)


if __name__ == "__main__":
    main()
