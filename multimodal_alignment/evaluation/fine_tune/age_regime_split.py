"""Age regime-split A/B — does splitting the age probe into a young/old pair of
heads (oracle-routed) cut the young-cluster bias, and can a gradient-boosted
tree dissolve the routing problem altogether?

Background
----------
Fork-#1 (see memory ``age_cluster_modality_diag``) showed the young-cluster age
failure (alpha Per, Pleiades, ...) is *probe extrapolation*: a single head fit
on the old-Kepler-dominated label mass extrapolates into the young tail with
global R^2 = -1.70 on rapid TESS-only stars, even though a within-young-regime
fit reaches R^2 ~ 0.5-0.65. So the signal is in the features; the single linear/
MLP head just can't represent both regimes.

This script tests two remedies on the SAME frozen v11 ``mean_full`` + gaia_aux +
kinematics_aux features and the SAME clean/full splits as ``baseline_huntp24``:

  * **two-head (oracle)** — a young head (true age < boundary) and an old head,
    each trained AND CQR-calibrated within its regime, then *oracle-routed* by
    the TRUE age at test time. NOT deployable (needs a gate) — it measures the
    CEILING the routing idea can reach. If even the oracle does not beat the
    single head on young stars, a gate cannot help.

  * **XGBoost (single)** — gradient-boosted trees (``xgboost`` 3.x,
    ``reg:quantileerror`` multi-quantile, GPU ``hist``). Trees predict
    piecewise-constant within the
    convex hull of the training targets, so they CANNOT extrapolate to -1.70 —
    worst case they regress young stars toward the local mean. And because a
    tree partitions feature space, it can carve out the young regime *without an
    explicit gate* IF the features separate young from old. Comparing
    GBT-single vs the two-head oracle is therefore diagnostic:
      - GBT-single ~ oracle  -> the win is free + deployable (no routing).
      - GBT-single << oracle  -> features don't separate; need a gate / encoder.
    A GBT two-head oracle is also run for completeness.

Every arm yields split-CQR 95% bands (calibrated within-regime for the two-head
arms), so the cluster ``true vs predicted`` scatter is colored by CQR width.

GPU only for the one-time feature extraction (cached to --feature-cache); every
arm after that is CPU.

    python -m multimodal_alignment.evaluation.fine_tune.age_regime_split \
        --run-dir multimodal_alignment/logs/align_v11_s_smooth1_einv_aux \
        --split both --boundary-gyr 1.0 \
        --feature-cache multimodal_alignment/logs/align_v11_s_smooth1_einv_aux/age_meanfull_features.npz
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
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Subset

from multimodal_alignment.dataset import MultimodalRecordDataset, collate_records
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint, extract_tokens,
)
from multimodal_alignment.evaluation.checks.check_concept_recovery import _build_spaces
from multimodal_alignment.evaluation.fine_tune.datasets import (
    atomic_savez,
    load_age, load_gaia_aux, load_kinematics_aux,
)
from multimodal_alignment.evaluation.fine_tune import runner as R

QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
PAIRS = [(0, 4, 0.05), (1, 3, 0.32)]  # (lo_idx, hi_idx, alpha) for 95% / 68%

# xgboost device for every tree fit. "cuda" on a GPU node (the cluster default);
# set to "cpu" via --device for a login-node prediction dump (a few k stars fit
# in seconds on CPU). Read by every xgb constructor below.
DEVICE = "cuda"

# pre-main-sequence cut (in log10-Gyr): stars younger than this are dropped from
# the ENTIRE labelled pool (train + cal + test) because gyrochronology is invalid
# below ~50 Myr. Set in main() from --min-age-myr; matches age_probe_softgate's
# PMS cut so the study tool and the shipped probe see the same population.
PMS_Z = -np.inf


def _eligible(y, label=""):
    """Finite-age stars with age >= the PMS floor (PMS_Z, log10-Gyr).

    Centralizes the eligibility mask for every run_* mode so the <min-age-myr cut
    is applied consistently in train/cal/test. Prints how many gyro-invalid
    pre-MS stars were dropped (once per split)."""
    fin = np.isfinite(y)
    keep = fin & (y >= PMS_Z)
    n_drop = int((fin & (y < PMS_Z)).sum())
    if n_drop:
        tag = f" {label}" if label else ""
        print(f"  [pms-cut{tag}] dropped {n_drop} stars < {10 ** PMS_Z * 1e3:.0f} Myr "
              f"(pre-main-sequence, gyrochronology invalid)")
    return np.flatnonzero(keep)


# --------------------------------------------------------------------------- #
# 1. features (GPU, cached once)
# --------------------------------------------------------------------------- #
def extract_features(run_dir: Path, checkpoint: str, cache: Path,
                     batch_size: int, num_workers: int):
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        print(f"[features] cache hit: {cache} X={d['X'].shape}")
        return d["X"], d["star_ids"].astype(np.int64)

    cfg = json.load(open(run_dir / "config.json"))
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)
    label_entry = load_age(all_kids)
    lab = np.isfinite(label_entry["y"])
    labelled_idx = np.flatnonzero(lab).tolist()
    print(f"[features] {len(labelled_idx)} age-labelled stars (of {len(all_kids)})")

    loader = DataLoader(Subset(dataset, labelled_idx), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_records,
                        num_workers=num_workers, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(run_dir / checkpoint), map_location="cpu", weights_only=False)
    # attach_v1_backbone_shim: no-op where a real DualStreamBackbone exists
    # (astro_perceiver). On the backbone-free encoders (align_vanilla_*,
    # align_naive_vicreg/jepa) latent_backbone is None and this path would
    # AttributeError; the shim exposes the shared/residual heads instead.
    module = _build_module_from_checkpoint(
        ckpt, dataset.modality_dims, device, attach_v1_backbone_shim=True)
    print(f"[features] module {module.num_parameters():,} params on {device}; extracting...")
    t0 = time.time()
    ex = extract_tokens(module, loader, device, include_raw=False)
    print(f"[features] extracted in {time.time()-t0:.1f}s")

    star_ids = np.asarray(ex["star_ids"], dtype=np.int64)
    mods = list(ex["shared_tokens"].keys())
    spaces = _build_spaces(ex["shared_tokens"], ex["residual_tokens"], mods)
    shared_stack = np.stack([ex["shared_tokens"][m] for m in mods], axis=1)
    mod_mask = np.stack([ex["modality_mask"][m] for m in mods], axis=1).astype(np.float32)
    denom = mod_mask.sum(axis=1, keepdims=True).clip(min=1.0)
    shared_mean = (shared_stack * mod_mask[:, :, None]).sum(axis=1) / denom
    X = np.concatenate([shared_mean, spaces["residual"]], axis=1)  # mean_full

    aux = load_gaia_aux(star_ids, cfg["master_path"])
    kin = load_kinematics_aux(star_ids)
    X = np.concatenate([X, aux["X"], kin["X"]], axis=1).astype(np.float32)
    print(f"[features] mean_full+aux dim = {X.shape[1]}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(cache, X=X, star_ids=star_ids)
    print(f"[features] cached -> {cache}")
    return X, star_ids


# --------------------------------------------------------------------------- #
# 2. CQR helpers (model-agnostic, applied to raw quantile predictions)
# --------------------------------------------------------------------------- #
def cqr_adjust(q_cal: np.ndarray, y_cal: np.ndarray, q_te: np.ndarray) -> np.ndarray:
    """Split-CQR per symmetric quantile pair. q_*: [n, 5] raw quantile preds."""
    out = q_te.copy()
    n = len(y_cal)
    for lo, hi, alpha in PAIRS:
        score = np.maximum(q_cal[:, lo] - y_cal, y_cal - q_cal[:, hi])
        k = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        adj = np.quantile(score, k, method="higher")
        out[:, lo] = q_te[:, lo] - adj
        out[:, hi] = q_te[:, hi] + adj
    return out


# --------------------------------------------------------------------------- #
# 3. arms: each returns median preds + CQR-95 bands on the given `te` indices
# --------------------------------------------------------------------------- #
def fit_mlp(X, y, tr, cal, te, space_meta, density_alpha):
    out = R.run_probe_with_uq(
        "mlp", X, y, tr, cal, te, "regression", space_meta=space_meta,
        quantiles=QUANTILES, density_alpha=density_alpha, target_transform=None)
    yp = out["score"].predictions["y_pred"]
    q_cqr = out["uq"]["preds_q_cqr"]            # already CQR-calibrated, [n_te,5]
    return yp, q_cqr


def fit_xgb(X, y, tr, cal, te, density_alpha):
    """XGBoost multi-quantile (reg:quantileerror) — all 5 quantiles in one model."""
    import xgboost as xgb
    sw = R._density_weights(y[tr], density_alpha) if density_alpha > 0 else None
    qs = np.asarray(QUANTILES, dtype=float)
    m = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=qs,
        n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0,
        tree_method="hist", device=DEVICE, n_jobs=8, random_state=42)
    m.fit(np.ascontiguousarray(X[tr]), y[tr], sample_weight=sw)
    q_cal = np.sort(m.predict(np.ascontiguousarray(X[cal])), axis=1)
    q_te = np.sort(m.predict(np.ascontiguousarray(X[te])), axis=1)
    yp = q_te[:, 2].copy()                       # median (0.5 is index 2 of QUANTILES)
    q_cqr = cqr_adjust(q_cal, y[cal], q_te)
    return yp, q_cqr


def two_head(fit_fn, X, y, tr, cal, te, thr_z, route_cal=None, route_te=None, **kw):
    """Train a young head on {y<thr} and an old head on {y>=thr}.

    Heads are ALWAYS trained on the true-regime train split (labels are known at
    train time). cal/te are routed by ``route_cal``/``route_te`` (bool, True =>
    young head). Default routing (None) = ORACLE = route by TRUE age. A deployable
    gate passes its predicted-young masks instead.
    """
    if route_cal is None:
        route_cal = y[cal] < thr_z
    if route_te is None:
        route_te = y[te] < thr_z
    yp_full = np.full(len(te), np.nan)
    q_full = np.full((len(te), 5), np.nan)
    for young in (True, False):
        tr_h = tr[(y[tr] < thr_z) if young else (y[tr] >= thr_z)]
        cal_sel = route_cal if young else ~route_cal
        te_sel = route_te if young else ~route_te
        if te_sel.sum() == 0:
            continue
        if cal_sel.sum() < 10:  # too few to CQR-calibrate this head's regime
            print(f"    [warn] only {int(cal_sel.sum())} cal stars routed to "
                  f"{'young' if young else 'old'} head; bands may be unreliable")
            if cal_sel.sum() == 0:
                continue
        yp_h, q_h = fit_fn(X, y, tr_h, cal[cal_sel], te[te_sel], **kw)
        yp_full[te_sel] = yp_h
        q_full[te_sel] = q_h
    return yp_full, q_full


# --------------------------------------------------------------------------- #
# 3b. young/old gate (deployable router) + light point-only heads for tuning
# --------------------------------------------------------------------------- #
class _TxGate:
    """Adapts a classification TransformerProbe to the sklearn predict_proba API
    so gate call sites are model-agnostic (gate.predict_proba(X)[:, 1] = P(young))."""
    def __init__(self, probe):
        self.probe = probe

    def predict_proba(self, X):
        p = np.asarray(self.probe.predict(np.ascontiguousarray(X))).reshape(-1)
        return np.stack([1.0 - p, p], axis=1)


def fit_gate(X, y, tr, thr_z, importance_alpha=0.0, use_spw=True,
             model="xgb", space_meta=None):
    """Binary classifier: P(young = age < boundary).

    model="xgb"          — XGBoost on the flat mean_full vector.
    model="transformer"  — TransformerProbe: per-modality token slots
                           (space_meta) + cross-modality attention.

    Imbalance handling (~1.8% young):
      * ``scale_pos_weight`` (use_spw, xgb only) — single class-balance factor.
      * ``importance_alpha`` > 0 — per-sample weight = density(age)^(-alpha) on the
        CONTINUOUS age (1/density at alpha=1), upweighting the sparse young tail.
        Works for BOTH models (transformer applies it to the weighted BCE). When
        importance_alpha>0 we drop scale_pos_weight so the two don't compound.
    """
    yb = (y[tr] < thr_z).astype(int)
    sw = R._density_weights(y[tr], importance_alpha) if importance_alpha > 0 else None
    if model == "transformer":
        from multimodal_alignment.evaluation.fine_tune.probes import make_probe
        if not space_meta:
            raise ValueError("transformer gate needs space_meta (token layout)")
        probe = make_probe("transformer", "classification", space_meta=space_meta)
        probe.fit(np.ascontiguousarray(X[tr]), yb.astype(np.float32), sample_weights=sw)
        return _TxGate(probe)
    import xgboost as xgb
    spw = (float((yb == 0).sum()) / max(1, int((yb == 1).sum()))) if use_spw else 1.0
    clf = xgb.XGBClassifier(
        objective="binary:logistic", n_estimators=400, learning_rate=0.05,
        max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=1.0, scale_pos_weight=spw, tree_method="hist", device=DEVICE,
        n_jobs=8, random_state=42, eval_metric="logloss")
    clf.fit(np.ascontiguousarray(X[tr]), yb, sample_weight=sw)
    return clf


def _xgb_point(X, y, tr, eval_idx):
    """Cheap squared-error point predictor (for threshold tuning only)."""
    import xgboost as xgb
    m = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=600, learning_rate=0.05,
        max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=1.0, tree_method="hist", device=DEVICE, n_jobs=8,
        random_state=42)
    m.fit(np.ascontiguousarray(X[tr]), y[tr])
    return m.predict(np.ascontiguousarray(X[eval_idx])).ravel()


# --------------------------------------------------------------------------- #
# 3c. mixture-of-experts: one head trained per regime, predict ALL stars from
#     BOTH heads, then combine (hard-select / soft-blend / uncertainty-route).
# --------------------------------------------------------------------------- #
def xgb_raw_quantiles(X, y, tr_head, eval_idx, density_alpha=0.0):
    """Fit an XGB multi-quantile head on tr_head; return RAW (pre-CQR) sorted
    quantiles [n_eval, 5] for arbitrary eval_idx (so the same head scores both
    the cal and the test sets)."""
    import xgboost as xgb
    sw = R._density_weights(y[tr_head], density_alpha) if density_alpha > 0 else None
    qs = np.asarray(QUANTILES, dtype=float)
    m = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=qs,
        n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0,
        tree_method="hist", device=DEVICE, n_jobs=8, random_state=42)
    m.fit(np.ascontiguousarray(X[tr_head]), y[tr_head], sample_weight=sw)
    q = np.sort(m.predict(np.ascontiguousarray(X[eval_idx])), axis=1)
    return q


def _finalize(q_cal_pred, y_cal, q_te_pred):
    """Median (CQR doesn't move it) + split-CQR-calibrated bands for a combined
    predictor whose raw quantiles on cal/te are already assembled."""
    q_cqr = cqr_adjust(q_cal_pred, y_cal, q_te_pred)
    return q_te_pred[:, 2].copy(), q_cqr


def combine_select(qy, qo, route):
    """Hard pick: young head where route is True, else old head. route: [n] bool."""
    out = qo.copy()
    out[route] = qy[route]
    return out


def combine_blend(qy, qo, w):
    """Soft blend of the two heads' quantiles, weight w (=P(young)) per star."""
    w = np.clip(w, 0.0, 1.0)[:, None]
    return w * qy + (1.0 - w) * qo


def route_by_uncertainty(qy, qo):
    """'Errors as router': pick the head with the NARROWER 95% band per star.
    The in-distribution head should be more confident; returns a bool mask
    (True => young head)."""
    return (qy[:, 4] - qy[:, 0]) < (qo[:, 4] - qo[:, 0])


# --------------------------------------------------------------------------- #
# 4. eval + plot
# --------------------------------------------------------------------------- #
def r2(yt, yp):
    ss = np.sum((yt - yp) ** 2); tot = np.sum((yt - yt.mean()) ** 2)
    return 1.0 - ss / tot if tot > 0 else float("nan")


def evaluate(name, yt, yp, q_cqr, clusters, thr_z, min_n):
    young = yt < thr_z
    w95 = q_cqr[:, 4] - q_cqr[:, 0]
    # per-cluster table (|bias|, mean CQR width, AND within-cluster prediction
    # scatter = std of predicted age in dex; a cluster is coeval so this std is a
    # label-free precision measure independent of the band the model claims).
    df = pd.DataFrame({"cluster": clusters, "yt": yt, "yp": yp, "w95": w95})
    df = df[df.cluster.str.len() > 0]
    g = df.groupby("cluster")
    tab = g.agg(n=("yt", "size"), age_myr=("yt", lambda s: 10 ** s.median() * 1e3),
                absbias=("yp", lambda s: abs((s - df.loc[s.index, "yt"]).mean())),
                pred_std=("yp", "std"),
                w95=("w95", "mean"))
    tab = tab[tab.n >= min_n].sort_values("age_myr")
    bnd = 10 ** thr_z * 1e3
    young_clusters = tab[tab.age_myr < bnd]
    old_clusters = tab[tab.age_myr >= bnd]
    old = ~young
    res = {
        "arm": name,
        "R2_all": r2(yt, yp),
        "R2_young": r2(yt[young], yp[young]) if young.sum() > 5 else float("nan"),
        "R2_old": r2(yt[old], yp[old]) if old.sum() > 5 else float("nan"),
        "MAE_young": float(np.mean(np.abs(yp[young] - yt[young]))) if young.sum() else float("nan"),
        "MAE_old": float(np.mean(np.abs(yp[old] - yt[old]))) if old.sum() else float("nan"),
        "bias_young": float(np.mean(yp[young] - yt[young])) if young.sum() else float("nan"),
        "bias_old": float(np.mean(yp[old] - yt[old])) if old.sum() else float("nan"),
        "n_young": int(young.sum()),
        "n_old": int(old.sum()),
        "w95_young": float(np.mean(w95[young])) if young.sum() else float("nan"),
        "w95_old": float(np.mean(w95[old])) if old.sum() else float("nan"),
        # mean within-cluster prediction std (dex), over young / old / all clusters >= min_n
        "scatter_young_cl": float(young_clusters.pred_std.mean()) if len(young_clusters) else float("nan"),
        "scatter_old_cl": float(old_clusters.pred_std.mean()) if len(old_clusters) else float("nan"),
        "scatter_all_cl": float(tab.pred_std.mean()) if len(tab) else float("nan"),
        "n_young_cl": int(len(young_clusters)),
        "n_old_cl": int(len(old_clusters)),
    }
    return res, tab


def plot_truth_vs_pred(arms_pred, yt, clusters, thr_z, out, split, min_n):
    """One panel per arm: cluster-member true vs predicted age, colored by CQR width."""
    incl = np.array([len(c) > 0 for c in clusters])
    keep_clusters = (pd.Series(clusters[incl]).value_counts()
                     .pipe(lambda s: set(s[s >= min_n].index)))
    sel = np.array([incl[i] and clusters[i] in keep_clusters for i in range(len(yt))])
    wall = np.concatenate([(q[:, 4] - q[:, 0])[sel] for _, q in arms_pred.values()])
    vmin, vmax = np.percentile(wall, [2, 98])

    n = len(arms_pred)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 5.8), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]
    lo, hi = 0.5, 2e4
    true_myr = 10 ** yt * 1e3
    sc = None
    for ax, (name, (yp, q)) in zip(axes, arms_pred.items()):
        pred_myr = 10 ** yp * 1e3
        w95 = q[:, 4] - q[:, 0]
        ax.plot([lo, hi], [lo, hi], ls="--", c="grey", lw=1, zorder=0)
        ax.axvline(10 ** thr_z * 1e3, ls=":", c="navy", lw=1, alpha=0.6)
        sc = ax.scatter(true_myr[sel], pred_myr[sel], c=w95[sel], cmap="viridis_r",
                        vmin=vmin, vmax=vmax, s=24, alpha=0.85,
                        edgecolors="k", linewidths=0.2)
        sub = pd.DataFrame({"c": clusters[sel], "t": true_myr[sel], "p": pred_myr[sel]})
        gm = sub.groupby("c").median()
        ax.scatter(gm["t"], gm["p"], s=150, facecolors="none",
                   edgecolors="crimson", linewidths=1.5, zorder=5)
        for nm, rr in gm.iterrows():
            ax.annotate(nm, (rr["t"], rr["p"]), fontsize=7, color="crimson",
                        xytext=(4, 4), textcoords="offset points", zorder=6)
        yy, pp = yt[sel], yp[sel]
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("true age (Myr)")
        ax.set_title(f"{name}\nR2={r2(yy, pp):+.2f}  "
                     f"bias={np.mean(pp - yy):+.2f} dex", fontsize=10)
    axes[0].set_ylabel("predicted age (Myr)")
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("CQR-95 width (dex)")
    fig.suptitle(f"Cluster members: true vs predicted age, colored by CQR width "
                 f"— {split} split (navy = {10**thr_z*1e3:.0f} Myr boundary)", fontsize=12)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def run_split(X, star_ids, run_dir, split, thr_z, density_alpha, min_n, out_dir):
    cfg = json.load(open(run_dir / "config.json"))
    age = load_age(star_ids)
    y = np.asarray(age["y"], dtype=float)
    clusters = np.asarray(age["meta"]["cluster_id"], dtype=object)
    eligible = _eligible(y, split)
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    space_meta = None  # MLP probe ignores token layout
    print(f"\n=== {split} split: n_tr={len(tr)} n_cal={len(cal)} n_te={len(te)} "
          f"| boundary={10**thr_z*1e3:.0f} Myr "
          f"(young tr={int((y[tr]<thr_z).sum())}, te={int((y[te]<thr_z).sum())}) ===")

    arms = {}
    t = time.time(); print("  fitting mlp_single ...");
    arms["mlp_single"] = fit_mlp(X, y, tr, cal, te, space_meta, 0.0); print(f"    {time.time()-t:.0f}s")
    t = time.time(); print("  fitting mlp_2head(oracle) ...")
    arms["mlp_2head"] = two_head(fit_mlp, X, y, tr, cal, te, thr_z,
                                 space_meta=space_meta, density_alpha=0.0); print(f"    {time.time()-t:.0f}s")
    t = time.time(); print("  fitting xgb_single ...")
    arms["xgb_single"] = fit_xgb(X, y, tr, cal, te, 0.0); print(f"    {time.time()-t:.0f}s")
    t = time.time(); print("  fitting xgb_2head(oracle) ...")
    arms["xgb_2head"] = two_head(fit_xgb, X, y, tr, cal, te, thr_z, density_alpha=0.0); print(f"    {time.time()-t:.0f}s")

    yt = y[te]; clu_te = clusters[te]
    rows = []; tabs = {}
    for name, (yp, q) in arms.items():
        res, tab = evaluate(name, yt, yp, q, clu_te, thr_z, min_n)
        rows.append(res); tabs[name] = tab
    summ = pd.DataFrame(rows).set_index("arm")
    print("\n--- arm summary ---")
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())

    # per-cluster |bias| comparison
    base = tabs["mlp_single"][["n", "age_myr"]].copy()
    for name in arms:
        base[f"|bias| {name}"] = tabs[name]["absbias"].reindex(base.index)
    base = base.sort_values("age_myr")
    print("\n--- per-cluster |bias| (dex), youngest -> oldest ---")
    print(base.round(3).to_string())

    # per-cluster within-cluster prediction scatter (dex) = std of yp among members
    scat = tabs["mlp_single"][["n", "age_myr"]].copy()
    for name in arms:
        scat[f"std {name}"] = tabs[name]["pred_std"].reindex(scat.index)
    scat = scat.sort_values("age_myr")
    print("\n--- per-cluster prediction scatter std(yp) (dex), youngest -> oldest ---")
    print(scat.round(3).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_dir / f"arm_summary__{split}.csv")
    base.to_csv(out_dir / f"per_cluster_bias__{split}.csv")
    scat.to_csv(out_dir / f"per_cluster_scatter__{split}.csv")
    plot_truth_vs_pred(arms, yt, clu_te, thr_z,
                       out_dir / f"cluster_truth_vs_pred__{split}.png", split, min_n)
    print(f"\nartifacts -> {out_dir}")
    return summ, base


# --------------------------------------------------------------------------- #
# 3d. PURE GATE training + evaluation (no regression heads).
#     The young/old boundary is a 1.8%-base-rate problem, so ROC-AUC (~0.99 even
#     for a useless router) is the WRONG headline. We report PR-AUC / average
#     precision (baseline = base rate) and threshold operating points (max-F1,
#     recall at fixed purity, purity at fixed recall) chosen on the CALIBRATION
#     set, then frozen and reported on TEST. This isolates "is the gate any good"
#     from the downstream routed-regression question.
# --------------------------------------------------------------------------- #
def _gate_metrics(yb, p):
    """Threshold-free gate quality. AP (PR-AUC) is the headline under imbalance;
    ap_lift = AP / base_rate (1.0 = no better than always-young)."""
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 brier_score_loss)
    yb = np.asarray(yb, dtype=int)
    base = float(yb.mean())
    ap = float(average_precision_score(yb, p))
    return {
        "n": int(len(yb)), "n_pos": int(yb.sum()), "base_rate": base,
        "roc_auc": float(roc_auc_score(yb, p)),
        "pr_auc": ap, "ap_lift": ap / base if base > 0 else float("nan"),
        "brier": float(brier_score_loss(yb, p)),
    }


def _op_points(yb_cal, p_cal, yb_te, p_te, purities=(0.3, 0.5, 0.7),
               recalls=(0.7, 0.8, 0.9)):
    """Pick thresholds on CAL by classification objectives, report them on TEST.
      * max-F1, max-F0.5 (purity-leaning)
      * highest cal-recall s.t. cal-precision >= each purity target
      * lowest cal-threshold s.t. cal-recall >= each recall target (-> its purity)
    Returns (ops_rows, sweep_rows) — sweep is the full cal/test grid for plotting."""
    yb_cal = np.asarray(yb_cal, int); yb_te = np.asarray(yb_te, int)

    def stats(yb, p, tau):
        pred = p > tau
        tp = int((pred & (yb == 1)).sum()); fp = int((pred & (yb == 0)).sum())
        fn = int((~pred & (yb == 1)).sum()); tn = int((~pred & (yb == 0)).sum())
        rec = tp / max(1, tp + fn); prec = tp / max(1, tp + fp)
        return dict(tau=float(tau), recall=rec, purity=prec,
                    specificity=tn / max(1, tn + fp),
                    n_routed_young=tp + fp, TP=tp, FP=fp, FN=fn, TN=tn)

    grid = np.round(np.linspace(0.01, 0.99, 99), 4)
    cal = [stats(yb_cal, p_cal, t) for t in grid]
    sweep = []
    for c in cal:
        te = stats(yb_te, p_te, c["tau"])
        sweep.append({"tau": c["tau"],
                      "cal_recall": c["recall"], "cal_purity": c["purity"],
                      "test_recall": te["recall"], "test_purity": te["purity"],
                      "test_specificity": te["specificity"],
                      "test_n_routed_young": te["n_routed_young"]})

    def f_beta(c, b):
        p, r = c["purity"], c["recall"]
        b2 = b * b
        return (1 + b2) * p * r / (b2 * p + r + 1e-12)

    ops = []
    for label, beta in (("max_F1", 1.0), ("max_F0.5", 0.5)):
        best = max(cal, key=lambda c: f_beta(c, beta))
        te = stats(yb_te, p_te, best["tau"])
        ops.append({"objective": label, "tau": best["tau"],
                    "cal_recall": best["recall"], "cal_purity": best["purity"],
                    "test_recall": te["recall"], "test_purity": te["purity"],
                    "test_n_routed_young": te["n_routed_young"]})
    for pt in purities:
        ok = [c for c in cal if c["purity"] >= pt]
        if ok:
            best = max(ok, key=lambda c: c["recall"])
            te = stats(yb_te, p_te, best["tau"])
            ops.append({"objective": f"recall@cal_purity>={pt:g}", "tau": best["tau"],
                        "cal_recall": best["recall"], "cal_purity": best["purity"],
                        "test_recall": te["recall"], "test_purity": te["purity"],
                        "test_n_routed_young": te["n_routed_young"]})
    for rt in recalls:
        ok = [c for c in cal if c["recall"] >= rt]
        if ok:
            best = min(ok, key=lambda c: c["tau"])  # cheapest (highest-purity) tau hitting recall
            best = max([c for c in ok if abs(c["recall"] - best["recall"]) >= 0],
                       key=lambda c: c["purity"])
            te = stats(yb_te, p_te, best["tau"])
            ops.append({"objective": f"purity@cal_recall>={rt:g}", "tau": best["tau"],
                        "cal_recall": best["recall"], "cal_purity": best["purity"],
                        "test_recall": te["recall"], "test_purity": te["purity"],
                        "test_n_routed_young": te["n_routed_young"]})
    return ops, sweep


def _plot_gate_curves(variants, yb_te, out, split):
    """ROC + PR curves for every gate variant on the test set."""
    from sklearn.metrics import roc_curve, precision_recall_curve
    yb_te = np.asarray(yb_te, int)
    base = float(yb_te.mean())
    fig, (axr, axp) = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in variants.items():
        fpr, tpr, _ = roc_curve(yb_te, p)
        axr.plot(fpr, tpr, label=name, lw=1.6)
        prec, rec, _ = precision_recall_curve(yb_te, p)
        axp.plot(rec, prec, label=name, lw=1.6)
    axr.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    axr.set(xlabel="false-positive rate", ylabel="true-positive rate (recall)",
            title=f"ROC — {split}")
    axr.legend(fontsize=8); axr.grid(alpha=0.3)
    axp.axhline(base, color="k", ls="--", lw=0.8, alpha=0.5,
                label=f"base rate {base:.3f}")
    axp.set(xlabel="recall", ylabel="purity (precision)",
            title=f"precision-recall — {split}", ylim=(0, 1))
    axp.legend(fontsize=8); axp.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def run_gate_split(X, star_ids, run_dir, split, thr_z, min_n, out_dir,
                   gate_model="xgb", importance_alpha=1.0):
    """Train + evaluate the young/old GATE as a first-class model. Trains a panel
    of gate variants on the SAME features/splits and ranks them by PR-AUC, the
    metric that matters at the 1.8% young base rate. No regression heads — this is
    purely "how good is the classifier", decoupled from downstream routing."""
    cfg = json.load(open(run_dir / "config.json"))
    age = load_age(star_ids)
    y = np.asarray(age["y"], dtype=float)
    eligible = _eligible(y, split)
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    bnd = 10 ** thr_z * 1e3

    # transformer token layout: shared_mean(1) + per-mod residual(n_mod) + gaia(1) + kin(1)
    d_sh, d_re = int(cfg.get("d_shared", 64)), int(cfg.get("d_res", 192))
    n_mod = len(cfg.get("modalities", []))
    space_meta = [(d_sh, 1), (d_re, n_mod), (8, 1), (4, 1)]
    assert sum(d * n for d, n in space_meta) == X.shape[1], \
        f"space_meta {space_meta} sums to {sum(d*n for d,n in space_meta)} != {X.shape[1]}"

    yb_cal, yb_te = (y[cal] < thr_z).astype(int), (y[te] < thr_z).astype(int)
    print(f"\n=== {split} split GATE: n_tr={len(tr)} n_cal={len(cal)} n_te={len(te)} "
          f"| boundary={bnd:.0f} Myr | young base rate tr={float((y[tr]<thr_z).mean()):.3f} "
          f"te={float(yb_te.mean()):.3f} (n_young te={int(yb_te.sum())}) | tokens={space_meta} ===")

    # --- gate panel: same features, different imbalance handling / architecture ---
    a = importance_alpha
    panel = [
        ("xgb_spw",        dict(model="xgb", importance_alpha=0.0, use_spw=True)),
        (f"xgb_imp{a:g}",  dict(model="xgb", importance_alpha=a, use_spw=False)),
        (f"tx_imp{a:g}",   dict(model="transformer", importance_alpha=a, use_spw=False)),
        ("tx_plain",       dict(model="transformer", importance_alpha=0.0, use_spw=False)),
    ]
    if gate_model == "xgb":          # narrow the panel if the user asked for one family
        panel = [p for p in panel if p[1]["model"] == "xgb"]
    elif gate_model == "transformer":
        panel = [p for p in panel if p[1]["model"] == "transformer"]

    variants_p = {}; metric_rows = []; op_rows = []; sweep_all = {}
    for name, kw in panel:
        t = time.time(); print(f"  fitting gate '{name}' ({kw['model']}, "
                               f"imp_alpha={kw['importance_alpha']:g}, spw={kw['use_spw']}) ...")
        gate = fit_gate(X, y, tr, thr_z, space_meta=space_meta, **kw)
        p_cal = gate.predict_proba(np.ascontiguousarray(X[cal]))[:, 1]
        p_te = gate.predict_proba(np.ascontiguousarray(X[te]))[:, 1]
        variants_p[name] = p_te
        m = _gate_metrics(yb_te, p_te); m["gate"] = name
        metric_rows.append(m)
        ops, sweep = _op_points(yb_cal, p_cal, yb_te, p_te)
        for o in ops:
            o["gate"] = name
        op_rows.extend(ops)
        sweep_all[name] = sweep
        print(f"    {time.time()-t:.0f}s | ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
              f"(lift x{m['ap_lift']:.1f} over base {m['base_rate']:.3f})  Brier={m['brier']:.4f}")

    metrics = pd.DataFrame(metric_rows).set_index("gate").sort_values("pr_auc", ascending=False)
    print("\n--- gate quality (ranked by PR-AUC; ROC-AUC is near-1 for all and misleads) ---")
    pd.set_option("display.width", 220)
    print(metrics.round(4).to_string())

    ops_df = pd.DataFrame(op_rows).set_index(["gate", "objective"])
    print("\n--- operating points (threshold chosen on CAL, measured on TEST) ---")
    print(ops_df.round(3).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / f"gate_quality__{split}.csv")
    ops_df.to_csv(out_dir / f"gate_operating_points__{split}.csv")
    for name, sweep in sweep_all.items():
        safe = name.replace(".", "p")
        pd.DataFrame(sweep).to_csv(
            out_dir / f"gate_sweep__{split}__{safe}.csv", index=False)
    _plot_gate_curves(variants_p, yb_te, out_dir / f"gate_curves__{split}.png", split)
    print(f"\nartifacts -> {out_dir}")
    return metrics, ops_df


def run_moe_split(X, star_ids, run_dir, split, thr_z, min_n, out_dir,
                  young_hi_gyr, old_lo_gyr):
    """Mixture-of-experts: recover the oracle ceiling with a deployable combiner.

    Arms (all XGB heads, the precision winner):
      oracle       - std heads, route by TRUE age (ceiling).
      hardgate     - std heads, hard route by gate P(young)>tau* (known failure).
      softgate     - std heads, blend quantiles by w=P(young) (no threshold).
      overlap_soft - heads trained on OVERLAPPING windows (young < young_hi,
                     old >= old_lo) so both are competent near the boundary, soft
                     blended by P(young).
      unc_route    - overlap heads, route per star to the NARROWER-band head
                     ('errors as router'); no gate at all.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.isotonic import IsotonicRegression

    cfg = json.load(open(run_dir / "config.json"))
    age = load_age(star_ids)
    y = np.asarray(age["y"], dtype=float)
    clusters = np.asarray(age["meta"]["cluster_id"], dtype=object)
    eligible = _eligible(y, split)
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    bnd = 10 ** thr_z * 1e3
    y_hi, o_lo = float(np.log10(young_hi_gyr)), float(np.log10(old_lo_gyr))
    print(f"\n=== {split} split MoE: n_tr={len(tr)} n_cal={len(cal)} n_te={len(te)} "
          f"| boundary={bnd:.0f} Myr | overlap young<{young_hi_gyr:g} old>={old_lo_gyr:g} Gyr ===")

    # --- gate + tuned hard threshold (same recipe as run_gate_split) ---
    gate = fit_gate(X, y, tr, thr_z)
    p_cal = gate.predict_proba(np.ascontiguousarray(X[cal]))[:, 1]
    p_te = gate.predict_proba(np.ascontiguousarray(X[te]))[:, 1]
    auc = float(roc_auc_score((y[te] < thr_z).astype(int), p_te))
    # isotonic calibration of P(young) on cal: scale_pos_weight inflates the raw
    # gate probabilities, so as a soft-blend weight they pull OLD stars young.
    # Calibrated w => confident-old stars get w~0 (old R2 protected) while young
    # stars keep high w (young recovery kept).
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_cal, (y[cal] < thr_z).astype(float))
    w_cal, w_te = iso.predict(p_cal), iso.predict(p_te)
    print(f"  gate raw-w mean over true-old cal = {p_cal[y[cal]>=thr_z].mean():.3f} "
          f"-> calibrated = {w_cal[y[cal]>=thr_z].mean():.3f}")
    yh_cal = _xgb_point(X, y, tr[y[tr] < thr_z], cal)
    oh_cal = _xgb_point(X, y, tr[y[tr] >= thr_z], cal)
    grid = np.round(np.linspace(0.10, 0.95, 18), 3)
    tau = max(((float(t), r2(y[cal], np.where(p_cal > t, yh_cal, oh_cal)))
               for t in grid), key=lambda r: r[1])[0]
    print(f"  gate AUC={auc:.3f}  tau*={tau:.3f}")

    # --- head raw quantiles on cal+te (std regimes + overlap regimes) ---
    idx_cat = np.concatenate([cal, te])
    nc = len(cal)
    def heads(ylo_mask_tr, ohi_mask_tr):
        qy = xgb_raw_quantiles(X, y, ylo_mask_tr, idx_cat)
        qo = xgb_raw_quantiles(X, y, ohi_mask_tr, idx_cat)
        return (qy[:nc], qy[nc:]), (qo[:nc], qo[nc:])
    t = time.time(); print("  fitting std heads ...")
    (qy_std_c, qy_std_t), (qo_std_c, qo_std_t) = heads(
        tr[y[tr] < thr_z], tr[y[tr] >= thr_z]); print(f"    {time.time()-t:.0f}s")
    t = time.time(); print("  fitting overlap heads ...")
    (qy_ov_c, qy_ov_t), (qo_ov_c, qo_ov_t) = heads(
        tr[y[tr] < y_hi], tr[y[tr] >= o_lo]); print(f"    {time.time()-t:.0f}s")

    true_c, true_t = y[cal] < thr_z, y[te] < thr_z
    arms = {}
    # oracle (std, route by true)
    arms["oracle"] = _finalize(combine_select(qy_std_c, qo_std_c, true_c), y[cal],
                               combine_select(qy_std_t, qo_std_t, true_t))
    # hardgate (std)
    arms["hardgate"] = _finalize(combine_select(qy_std_c, qo_std_c, p_cal > tau), y[cal],
                                 combine_select(qy_std_t, qo_std_t, p_te > tau))
    # softgate (std) — raw gate prob as blend weight
    arms["softgate"] = _finalize(combine_blend(qy_std_c, qo_std_c, p_cal), y[cal],
                                 combine_blend(qy_std_t, qo_std_t, p_te))
    # softgate_cal (std) — isotonic-calibrated blend weight
    arms["softgate_cal"] = _finalize(combine_blend(qy_std_c, qo_std_c, w_cal), y[cal],
                                     combine_blend(qy_std_t, qo_std_t, w_te))
    # overlap_soft
    arms["overlap_soft"] = _finalize(combine_blend(qy_ov_c, qo_ov_c, p_cal), y[cal],
                                     combine_blend(qy_ov_t, qo_ov_t, p_te))
    # unc_route (overlap, no gate)
    arms["unc_route"] = _finalize(
        combine_select(qy_ov_c, qo_ov_c, route_by_uncertainty(qy_ov_c, qo_ov_c)), y[cal],
        combine_select(qy_ov_t, qo_ov_t, route_by_uncertainty(qy_ov_t, qo_ov_t)))

    yt = y[te]; clu_te = clusters[te]
    rows = []; tabs = {}
    for name, (yp, q) in arms.items():
        res, tab = evaluate(name, yt, yp, q, clu_te, thr_z, min_n)
        rows.append(res); tabs[name] = tab
    summ = pd.DataFrame(rows).set_index("arm")
    print("\n--- arm summary (MoE combiners vs oracle) ---")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    print("\n--- recovery of oracle young R2 (arm - hardgate, fraction of oracle-hardgate gap) ---")
    og = summ.loc["oracle", "R2_young"]; hg = summ.loc["hardgate", "R2_young"]
    for name in arms:
        if name in ("oracle", "hardgate"):
            continue
        frac = (summ.loc[name, "R2_young"] - hg) / (og - hg) if og != hg else float("nan")
        print(f"  {name:14s}: R2_young={summ.loc[name,'R2_young']:+.3f} "
              f"({100*frac:5.1f}% of the way from hardgate to oracle)")

    base = tabs["oracle"][["n", "age_myr"]].copy()
    for name in arms:
        base[f"|bias| {name}"] = tabs[name]["absbias"].reindex(base.index)
    base = base.sort_values("age_myr")
    print("\n--- per-cluster |bias| (dex), youngest -> oldest ---")
    print(base.round(3).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_dir / f"moe_arm_summary__{split}.csv")
    base.to_csv(out_dir / f"moe_per_cluster_bias__{split}.csv")
    plot_truth_vs_pred(arms, yt, clu_te, thr_z,
                       out_dir / f"moe_truth_vs_pred__{split}.png", split, min_n)
    print(f"\nartifacts -> {out_dir}")
    return summ


_QNAMES = [f"{q:g}" for q in QUANTILES]  # ['0.025','0.16','0.5','0.84','0.975']


def dump_twostep_predictions(out_path, *, star_ids, te, y, thr_z, clusters,
                             age_ref, p_te, route_te, tau, qy_t, qo_t, qs_t,
                             arms, master_path, split):
    """Per-star TEST-set prediction table (one row per held-out star).

    Carries the gate probability, BOTH regime heads' full quantile predictions,
    every combiner arm's median + CQR-calibrated 68/95 bands + residual, the
    ground-truth age + its source catalogue (``age_ref``), and physical
    properties (Teff, logg, [Fe/H], RUWE, mags, parallax) joined from the master
    table by ``gaia_source_id``. Generic columns -- the dashboard needs no
    special-casing.
    """
    sid = star_ids[te].astype(np.int64)
    n = len(sid)
    d = {
        "gaia_source_id": sid,
        "split": np.full(n, split),
        "cluster_id": clusters[te],
        "age_ref": age_ref[te],
        # ground truth (probe space = log10(age / Gyr))
        "target_logage": y[te],
        "target_age_gyr": 10.0 ** y[te],
        "target_age_myr": 10.0 ** y[te] * 1e3,
        "regime_true": np.where(y[te] < thr_z, "young", "old"),
        # gate (step 1)
        "p_young": p_te,
        "gate_route_young": route_te,
        "gate_tau": np.full(n, tau),
        "route_correct": route_te == (y[te] < thr_z),
    }
    # raw young / old / single-head quantiles (step-2 experts, pre-combine)
    for j, qn in enumerate(_QNAMES):
        d[f"pred_young_q{qn}"] = qy_t[:, j]
        d[f"pred_old_q{qn}"] = qo_t[:, j]
        d[f"pred_singleraw_q{qn}"] = qs_t[:, j]
    d["pred_young"] = qy_t[:, 2]
    d["pred_old"] = qo_t[:, 2]
    # combiner arms (oracle / twostep_hard / twostep_soft / xgb_single):
    # median + CQR-calibrated bands + residual / abs-error
    for name, (yp, q) in arms.items():
        d[f"pred_{name}"] = yp
        d[f"pred_{name}_lo95"] = q[:, 0]
        d[f"pred_{name}_lo68"] = q[:, 1]
        d[f"pred_{name}_hi68"] = q[:, 3]
        d[f"pred_{name}_hi95"] = q[:, 4]
        d[f"width95_{name}"] = q[:, 4] - q[:, 0]
        d[f"resid_{name}"] = yp - y[te]
        d[f"abserr_{name}"] = np.abs(yp - y[te])
    df = pd.DataFrame(d)

    # physical properties joined from the master table (intersect to be robust)
    phys_cols = ["teff", "logg", "feh", "ruwe", "teff_gspphot", "logg_gspphot",
                 "mh_gspphot", "phot_g_mean_mag", "phot_bp_mean_mag",
                 "phot_rp_mean_mag", "parallax"]
    try:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(master_path).schema.names)
        cols = [c for c in phys_cols if c in avail]
        m = (pd.read_parquet(master_path, columns=["gaia_source_id"] + cols)
             .drop_duplicates("gaia_source_id").set_index("gaia_source_id"))
        join = m.reindex(df["gaia_source_id"].values).reset_index(drop=True)
        if {"phot_bp_mean_mag", "phot_rp_mean_mag"}.issubset(join.columns):
            join["bp_rp"] = join["phot_bp_mean_mag"] - join["phot_rp_mean_mag"]
        df = pd.concat([df, join], axis=1)
    except Exception as exc:  # noqa: BLE001 - join is best-effort
        print(f"  [dump] master-table join skipped: {exc}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"  [dump] {len(df)} test stars x {df.shape[1]} cols -> {out_path}")
    return df


def run_twostep_split(X, star_ids, run_dir, split, thr_z, min_n, out_dir,
                      importance_alpha, gate_model="xgb", dump_predictions=False):
    """Deployable TWO-STEP age model:
      step 1 — a young/old classifier (importance-sampled, 1/density at alpha=1);
      step 2 — route to a young or old XGB regression head.
    Reports the gate quality and the two-step (hard route + soft blend) vs the
    oracle ceiling and the single head, on cluster members.
    """
    from sklearn.metrics import roc_auc_score

    cfg = json.load(open(run_dir / "config.json"))
    age = load_age(star_ids)
    y = np.asarray(age["y"], dtype=float)
    clusters = np.asarray(age["meta"]["cluster_id"], dtype=object)
    eligible = _eligible(y, split)
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    bnd = 10 ** thr_z * 1e3
    # token layout for a transformer gate: shared_mean(1) + per-mod residual(n_mod)
    # + gaia_aux(1) + kinematics(1). Derived from the encoder config; must sum to X dim.
    d_sh, d_re = int(cfg.get("d_shared", 64)), int(cfg.get("d_res", 192))
    n_mod = len(cfg.get("modalities", []))
    space_meta = [(d_sh, 1), (d_re, n_mod), (8, 1), (4, 1)]
    assert sum(d * n for d, n in space_meta) == X.shape[1], \
        f"space_meta {space_meta} sums to {sum(d*n for d,n in space_meta)} != {X.shape[1]}"
    print(f"\n=== {split} split TWO-STEP: n_tr={len(tr)} n_cal={len(cal)} n_te={len(te)} "
          f"| boundary={bnd:.0f} Myr | gate={gate_model} importance_alpha={importance_alpha:g} "
          f"| tokens={space_meta} "
          f"(young: tr={int((y[tr]<thr_z).sum())}, te={int((y[te]<thr_z).sum())}) ===")

    # ---- step 1: importance-sampled gate ----
    t = time.time(); print(f"  fitting gate ({gate_model}, importance-sampled) ...")
    gate = fit_gate(X, y, tr, thr_z, importance_alpha=importance_alpha,
                    use_spw=(importance_alpha <= 0), model=gate_model, space_meta=space_meta)
    p_cal = gate.predict_proba(np.ascontiguousarray(X[cal]))[:, 1]
    p_te = gate.predict_proba(np.ascontiguousarray(X[te]))[:, 1]
    yb_te, yb_cal = (y[te] < thr_z).astype(int), (y[cal] < thr_z).astype(int)
    auc = float(roc_auc_score(yb_te, p_te))
    print(f"    {time.time()-t:.0f}s | test AUC={auc:.3f}")

    # tune hard threshold on cal R2_all (point heads); record test recall/purity
    yh_cal = _xgb_point(X, y, tr[y[tr] < thr_z], cal)
    oh_cal = _xgb_point(X, y, tr[y[tr] >= thr_z], cal)
    grid = np.round(np.linspace(0.05, 0.95, 19), 3)
    sweep = []
    for tau in grid:
        rc = p_cal > tau
        pred = np.where(rc, yh_cal, oh_cal)
        rt = p_te > tau
        tp = int((rt & (yb_te == 1)).sum()); fp = int((rt & (yb_te == 0)).sum())
        fn = int((~rt & (yb_te == 1)).sum())
        sweep.append((float(tau), r2(y[cal], pred), int(rc.sum()),
                      tp / max(1, tp + fn), tp / max(1, tp + fp)))
    tau = max(sweep, key=lambda r: r[1])[0]
    route_cal, route_te = p_cal > tau, p_te > tau
    tp = int((route_te & (yb_te == 1)).sum()); fp = int((route_te & (yb_te == 0)).sum())
    fn = int((~route_te & (yb_te == 1)).sum()); tn = int((~route_te & (yb_te == 0)).sum())
    gate_diag = {
        "split": split, "boundary_myr": bnd, "importance_alpha": importance_alpha,
        "tau": tau, "auc": auc, "n_te": len(te),
        "n_true_young": tp + fn, "n_routed_young": tp + fp,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "young_recall": tp / max(1, tp + fn),
        "young_head_purity": tp / max(1, tp + fp),
        "old_specificity": tn / max(1, tn + fp),
    }
    print(f"  GATE: AUC={auc:.3f} tau*={tau:.3f} | young recall={gate_diag['young_recall']:.3f} "
          f"purity={gate_diag['young_head_purity']:.3f} spec={gate_diag['old_specificity']:.3f} "
          f"| routed_young={tp+fp} (TP={tp} FP={fp} FN={fn})")
    print("  threshold sweep (tau, cal_R2_all, n_routed_young, test_recall, test_purity):")
    for r in sweep:
        print(f"    tau={r[0]:.2f}  R2_all={r[1]:+.3f}  n_y={r[2]:5d}  "
              f"recall={r[3]:.3f}  purity={r[4]:.3f}")

    # ---- step 2: XGB heads (raw quantiles on cal+te), two-step combiners ----
    idx_cat = np.concatenate([cal, te]); nc = len(cal)
    t = time.time(); print("  fitting young/old XGB heads ...")
    qy = xgb_raw_quantiles(X, y, tr[y[tr] < thr_z], idx_cat)
    qo = xgb_raw_quantiles(X, y, tr[y[tr] >= thr_z], idx_cat)
    qy_c, qy_t, qo_c, qo_t = qy[:nc], qy[nc:], qo[:nc], qo[nc:]
    print(f"    {time.time()-t:.0f}s")
    t = time.time(); print("  fitting single head (reference) ...")
    qs = xgb_raw_quantiles(X, y, tr, idx_cat); qs_c, qs_t = qs[:nc], qs[nc:]
    print(f"    {time.time()-t:.0f}s")

    true_c, true_t = y[cal] < thr_z, y[te] < thr_z
    arms = {}
    arms["xgb_single"] = _finalize(qs_c, y[cal], qs_t)
    arms["oracle"] = _finalize(combine_select(qy_c, qo_c, true_c), y[cal],
                               combine_select(qy_t, qo_t, true_t))
    arms["twostep_hard"] = _finalize(combine_select(qy_c, qo_c, route_cal), y[cal],
                                     combine_select(qy_t, qo_t, route_te))
    arms["twostep_soft"] = _finalize(combine_blend(qy_c, qo_c, p_cal), y[cal],
                                     combine_blend(qy_t, qo_t, p_te))

    yt = y[te]; clu_te = clusters[te]
    rows = []; tabs = {}
    for name, (yp, q) in arms.items():
        res, tab = evaluate(name, yt, yp, q, clu_te, thr_z, min_n)
        rows.append(res); tabs[name] = tab
    summ = pd.DataFrame(rows).set_index("arm")
    print("\n--- arm summary (two-step vs oracle vs single) ---")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    og, sg = summ.loc["oracle", "R2_young"], summ.loc["xgb_single", "R2_young"]
    for name in ("twostep_hard", "twostep_soft"):
        frac = (summ.loc[name, "R2_young"] - sg) / (og - sg) if og != sg else float("nan")
        print(f"  {name}: R2_young={summ.loc[name,'R2_young']:+.3f} "
              f"({100*frac:.1f}% of the way from single to oracle)")

    base = tabs["oracle"][["n", "age_myr"]].copy()
    for name in arms:
        base[f"|bias| {name}"] = tabs[name]["absbias"].reindex(base.index)
    base = base.sort_values("age_myr")
    print("\n--- per-cluster |bias| (dex), youngest -> oldest ---")
    print(base.round(3).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{gate_model}_a{importance_alpha:g}"
    summ.to_csv(out_dir / f"twostep_arm_summary__{split}__{tag}.csv")
    base.to_csv(out_dir / f"twostep_per_cluster_bias__{split}__{tag}.csv")
    pd.DataFrame([gate_diag]).to_csv(out_dir / f"twostep_gate_diag__{split}__{tag}.csv", index=False)
    pd.DataFrame(sweep, columns=["tau", "cal_R2_all", "n_routed_young",
                                 "test_recall", "test_purity"]).to_csv(
        out_dir / f"twostep_gate_sweep__{split}__{tag}.csv", index=False)
    plot_truth_vs_pred(arms, yt, clu_te, thr_z,
                       out_dir / f"twostep_truth_vs_pred__{split}__{tag}.png", split, min_n)

    if dump_predictions:
        age_ref = np.asarray(age["meta"].get(
            "age_consensus_source", np.array([""] * len(star_ids), dtype=object)),
            dtype=object)
        dump_twostep_predictions(
            out_dir / f"twostep_predictions__{split}__{tag}.csv",
            star_ids=star_ids, te=te, y=y, thr_z=thr_z,
            clusters=clusters, age_ref=age_ref,
            p_te=p_te, route_te=route_te, tau=tau,
            qy_t=qy_t, qo_t=qo_t, qs_t=qs_t, arms=arms,
            master_path=cfg["master_path"], split=split)

    print(f"\nartifacts -> {out_dir}")
    return summ, gate_diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--split", default="both", choices=["clean", "full", "both"])
    ap.add_argument("--mode", default="arms",
                    choices=["arms", "gate", "moe", "twostep"],
                    help="arms = oracle/single A/B; "
                         "gate = train+rank the young/old classifier panel "
                         "(PR-AUC + operating points, no regression heads); "
                         "moe = soft/overlap/uncertainty combiners vs oracle; "
                         "twostep = importance-sampled gate + hard/soft route")
    ap.add_argument("--importance-alpha", type=float, default=1.0,
                    help="twostep gate importance sampling: weight=density(age)^-alpha "
                         "(1.0 = 1/density, the requested default)")
    ap.add_argument("--gate-model", default="xgb",
                    choices=["xgb", "transformer", "both"],
                    help="gate classifier family. twostep: xgb|transformer (single). "
                         "gate mode: xgb|transformer narrows the panel, 'both' trains "
                         "the full panel (xgb_spw, xgb_imp, tx_imp, tx_plain).")
    ap.add_argument("--young-hi-gyr", type=float, default=2.0,
                    help="overlap: young head trained on age < this (moe mode)")
    ap.add_argument("--old-lo-gyr", type=float, default=0.5,
                    help="overlap: old head trained on age >= this (moe mode)")
    ap.add_argument("--boundary-gyr", type=float, default=1.0)
    ap.add_argument("--min-age-myr", type=float, default=50.0,
                    help="drop labelled stars younger than this (Myr) from "
                         "train/cal/test entirely — gyrochronology is invalid "
                         "below ~50 Myr (pre-main-sequence). Matches "
                         "age_probe_softgate. 0 = keep all.")
    ap.add_argument("--density-alpha", type=float, default=0.0,
                    help="young-tail upweight inside each head (0 = off)")
    ap.add_argument("--min-cluster-n", type=int, default=5)
    ap.add_argument("--feature-cache", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="xgboost device for the tree fits. 'cpu' lets a "
                         "login-node prediction dump run without a GPU.")
    ap.add_argument("--dump-predictions", action="store_true",
                    help="twostep mode: write a per-star TEST-set prediction CSV "
                         "(gate prob + both heads' quantiles + every arm's bands "
                         "+ ground-truth age/age_ref + joined physical props).")
    args = ap.parse_args()

    global DEVICE, PMS_Z
    DEVICE = args.device
    PMS_Z = float(np.log10(args.min_age_myr / 1e3)) if args.min_age_myr > 0 else -np.inf

    cache = args.feature_cache or (args.run_dir / "age_meanfull_features.npz")
    out_root = args.out_dir or (args.run_dir / f"age_regime_split_b{args.boundary_gyr:g}")
    thr_z = float(np.log10(args.boundary_gyr))
    if args.min_age_myr > 0:
        print(f"[pms-cut] dropping labelled stars < {args.min_age_myr:g} Myr "
              f"(PMS_Z={PMS_Z:.4f} log10-Gyr) from train/cal/test")

    X, star_ids = extract_features(args.run_dir, args.checkpoint, cache,
                                   args.batch_size, args.num_workers)
    splits = ["clean", "full"] if args.split == "both" else [args.split]
    for sp in splits:
        if args.mode == "gate":
            run_gate_split(X, star_ids, args.run_dir, sp, thr_z,
                           args.min_cluster_n, out_root,
                           gate_model=args.gate_model,
                           importance_alpha=args.importance_alpha)
        elif args.mode == "moe":
            run_moe_split(X, star_ids, args.run_dir, sp, thr_z,
                          args.min_cluster_n, out_root,
                          args.young_hi_gyr, args.old_lo_gyr)
        elif args.mode == "twostep":
            run_twostep_split(X, star_ids, args.run_dir, sp, thr_z,
                              args.min_cluster_n, out_root, args.importance_alpha,
                              gate_model=args.gate_model,
                              dump_predictions=args.dump_predictions)
        else:
            run_split(X, star_ids, args.run_dir, sp, thr_z, args.density_alpha,
                      args.min_cluster_n, out_root)


if __name__ == "__main__":
    main()
