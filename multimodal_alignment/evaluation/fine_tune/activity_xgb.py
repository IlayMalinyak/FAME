"""Activity (logR'HK) predictor — multi-arm: XGBoost + CQR on frozen features, and
AgeTransformer heads on the frozen OR end-to-end-unfrozen bottleneck.

Replaces the quantile-MLP probe (``SELECTED["activity"]=(mlp,mean_full)``). Arms:
  * ``xgb``         — XGBoost multi-quantile on the frozen DualStreamBackbone feature
                      matrix (same as ``age_xgb.py``). Trees fit the right-skewed
                      logR'HK without the MLP's mean-regression.
  * ``zi_xgb``      — XGBoost on the RAW concatenated per-modality ``z_i`` (masked
                      z + per-modality presence bits + baked-in aux; same convention
                      as ``age_gyro_benchmark.zi_flat``). Bypasses the bottleneck
                      entirely → the information CEILING of the encoder outputs,
                      directly comparable to the age/binarity ``zi_xgb`` floors.
  * ``frozen_tx``   — AgeTransformer head on the FROZEN bottleneck.
  * ``unfrozen_tx`` — AgeTransformer head + the DualStreamBackbone trained
                      END-TO-END (only the bottleneck unfreezes; the per-modality
                      encoders stay frozen, so the z_i — incl. LAMOST's H&K — are
                      fixed). The arm that helped age/binarity.
The transformer arms support TOKEN-LEVEL modality dropout (``--modality-dropout-p``,
default modality ``lamost``): randomly mark LAMOST absent for a fraction of train
samples (mask False → token padded out of attention, identical to a naturally-missing
modality) so the model learns to recover the H&K signal cross-modally.

FIVE quantiles, identical to age — ``(0.025, 0.16, 0.5, 0.84, 0.975)``: the 0.5
head is the point estimate, the (0.025,0.975) and (0.16,0.84) pairs are split-CQR
95% and 68% bands (reuses ``age_regime_split.QUANTILES``/``cqr_adjust``).

ERROR-WEIGHTED loss (the headline knob): per-star inverse-variance weights from the
label std ``e_logRpHKcl`` (median per-visit err / √n_obs), ``w ∝ 1/(e²+floor²)^(p/2)``.
This undoes the regression dilution that biases the point prediction toward the
marginal mean in the inactive regime — there logR'HK = R_HK − R_phot is a small
difference of two larger numbers, so the label is ~2× noisier (median e 0.10 vs
0.045 active) and pulls the fit. Down-weighting those noisy labels removes that
attenuation component. Same ``_error_weights`` helper the MLP path uses. Cal split
stays UNWEIGHTED so the CQR coverage guarantee holds.

The summary buckets the point-prediction BIAS by activity regime, teff_class and
label-error quintile — the exact diagnostic that motivated the error weighting, so
an off/on A/B reads straight off the output.

    python -m multimodal_alignment.evaluation.fine_tune.activity_xgb \
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
        --error-weight --dump-predictions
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
from torch.utils.data import DataLoader, Subset

from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records, MODALITY_NAMES,
)
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint,
)
from multimodal_alignment.evaluation.fine_tune.datasets import atomic_savez, load_activity
from multimodal_alignment.evaluation.fine_tune import runner as R
from multimodal_alignment.evaluation.fine_tune import flex_dropout as FD
from multimodal_alignment.evaluation.fine_tune.age_transformer import (
    RawStore, AgeTransformer, ZiTransformer, zi_equiv_config,
    unfrozen_tx_n_trainable,
    _cqr_loss, save_fitted_head,
)
from multimodal_alignment.evaluation.fine_tune.age_xgb import build_features
# Same 5 quantiles as age: (0.025,0.16,0.5,0.84,0.975); median = index 2; CQR pairs
# give 95% (idx 0,4) and 68% (idx 1,3) bands. Reuse age's helpers verbatim.
from multimodal_alignment.evaluation.fine_tune.age_regime_split import (
    QUANTILES, cqr_adjust,
)
from multimodal_alignment.evaluation.fine_tune import age_transformer as _AT

# zi_tx / zi_unfrozen_equiv are the MISSING CELLS of the ladder: a strong
# (transformer) head on UNALIGNED raw z_i. Without them "frozen_tx > zi_xgb"
# confounds a stronger head with the alignment itself. See
# age_transformer.ZiTransformer.
ARMS = ["xgb", "zi_xgb", "frozen_tx", "unfrozen_tx", "zi_tx",
        "zi_unfrozen_equiv"]

ACTIVE_THRESHOLD = -4.6                # logR'HK > -4.6 ~ "active" (~13.5%)
INACTIVE_THRESHOLD = -4.95


# --------------------------------------------------------------------------- #
# 1. raw per-modality token extraction restricted to ACTIVITY-labelled stars
#    (copy of age_transformer.extract_raw but filtered by load_activity).
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_raw_activity(run_dir: Path, checkpoint: str, cache: Path,
                         batch_size: int, num_workers: int):
    if cache.exists():
        print(f"[raw] cache hit: {cache}")
        return np.load(cache, allow_pickle=True)
    cfg = json.load(open(run_dir / "config.json"))
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"))
    all_kids = np.array(dataset.kids, dtype=np.int64)
    lab = np.isfinite(load_activity(all_kids)["y"])
    idx = np.flatnonzero(lab).tolist()
    print(f"[raw] {len(idx):,} activity-labelled stars (of {len(all_kids):,})")

    loader = DataLoader(Subset(dataset, idx), batch_size=batch_size, shuffle=False,
                        collate_fn=collate_records, num_workers=num_workers,
                        pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(run_dir / checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)
    module.eval()
    mod_dims = module.config.modality_dims
    mods = [m for m in MODALITY_NAMES if m in mod_dims]
    z_buf = {m: [] for m in mods}; mask_buf = {m: [] for m in mods}
    aux_buf, star_ids = [], []
    t0 = time.time()
    for batch in loader:
        if batch is None:
            continue
        b = batch["modality_mask"].shape[0]
        for i, m in enumerate(MODALITY_NAMES):
            if m not in mod_dims:
                continue
            t = batch["modalities"][m]
            if t is None:
                z_buf[m].append(np.zeros((b, mod_dims[m]), dtype=np.float16))
                mask_buf[m].append(np.zeros(b, dtype=bool))
            else:
                z_buf[m].append(t.float().cpu().numpy().astype(np.float16))
                mask_buf[m].append(batch["modality_mask"][:, i].cpu().numpy().astype(bool))
        aux = batch.get("aux")
        aux_buf.append(np.zeros((b, module.config.latent_backbone.aux_dim), dtype=np.float32)
                       if aux is None else aux.float().cpu().numpy().astype(np.float32))
        star_ids.extend(int(s) for s in batch["star_ids"])
    out = {"mods": np.array(mods, dtype=object),
           "mod_dims": np.array([int(mod_dims[m]) for m in mods], dtype=np.int64),
           "aux": np.concatenate(aux_buf, axis=0),
           "star_ids": np.asarray(star_ids, dtype=np.int64)}
    for m in mods:
        out[f"z__{m}"] = np.concatenate(z_buf[m], axis=0)
        out[f"mask__{m}"] = np.concatenate(mask_buf[m], axis=0)
    print(f"[raw] extracted {len(star_ids):,} stars in {time.time()-t0:.1f}s; mods={mods}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(cache, **out)
    print(f"[raw] cached -> {cache}")
    return np.load(cache, allow_pickle=True)


# --------------------------------------------------------------------------- #
# 2. XGB multi-quantile fit (+ age's split-CQR on the 5 quantiles)
# --------------------------------------------------------------------------- #
def fit_xgb_q(X, y, tr, cal, te, *, sample_weight, max_depth, n_estimators,
              learning_rate, subsample, colsample, min_child_weight, reg_lambda,
              early_stopping_rounds, val_frac, seed, device):
    """Multi-quantile XGB on tr (carved val for early stop) -> 5 quantiles on
    cal+te, split-conformalize. Returns (yp_median, q_cqr[n,5], info)."""
    import xgboost as xgb
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(tr))
    n_val = max(256, int(len(tr) * val_frac))
    val, fit = tr[perm[:n_val]], tr[perm[n_val:]]
    w_fit = sample_weight[perm[n_val:]]
    common = dict(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                  n_estimators=n_estimators, max_depth=max_depth,
                  learning_rate=learning_rate, subsample=subsample,
                  colsample_bytree=colsample, min_child_weight=min_child_weight,
                  reg_lambda=reg_lambda, tree_method="hist",
                  early_stopping_rounds=early_stopping_rounds, random_state=seed)
    t0 = time.time()
    try:
        if device.type != "cuda":
            raise RuntimeError("no cuda")
        model = xgb.XGBRegressor(device="cuda", **common)
        model.fit(X[fit], y[fit], sample_weight=w_fit,
                  eval_set=[(X[val], y[val])], verbose=False)
        used = "cuda"
    except Exception as e:
        print(f"  [xgb] GPU fit failed ({type(e).__name__}: {str(e)[:80]}); CPU fallback")
        model = xgb.XGBRegressor(device="cpu", n_jobs=16, **common)
        model.fit(X[fit], y[fit], sample_weight=w_fit,
                  eval_set=[(X[val], y[val])], verbose=False)
        used = "cpu"
    pq = lambda idx: np.sort(np.asarray(model.predict(X[idx]), dtype=float), axis=1)
    q_cal, q_te = pq(cal), pq(te)
    q_cqr = cqr_adjust(q_cal, y[cal], q_te)
    best_it = int(getattr(model, "best_iteration", n_estimators) or n_estimators)
    info = {"n_estimators_best": best_it + 1, "max_depth": max_depth,
            "device": used, "fit_s": round(time.time() - t0, 1)}
    print(f"  fit({used}) depth={max_depth} trees={best_it+1} in {info['fit_s']}s")
    return q_te[:, 2].copy(), q_cqr, info          # median = index 2 of QUANTILES


# --------------------------------------------------------------------------- #
# 2b. AgeTransformer arm (frozen OR unfrozen bottleneck) — quantile-CQR fit with
#     a CUSTOM inverse-variance weight + TOKEN-LEVEL modality dropout. Mirrors
#     age_transformer.train_predict; modality encoders stay frozen either way (the
#     z_i are fixed), only the DualStreamBackbone bottleneck is unfrozen.
# --------------------------------------------------------------------------- #
def train_tx_activity(store, module, y, tr, cal, te, *, freeze_backbone, w_tr,
                      drop_mod, drop_p, d_model, n_heads, n_layers, ffn, dropout,
                      lr_head, lr_backbone, weight_decay, batch_size, max_epochs,
                      patience, val_frac, seed, device,
                      test_drop_mod=None, test_drop_p=0.0, flex_dropout=None,
                      return_extras=False, zi_direct=False):
    """Returns (yp_median_te, q_cqr_te[n,5], info). ``w_tr`` aligns to ``tr`` (the
    error/density weights). ``drop_p`` randomly marks ``drop_mod`` ABSENT (mask
    False -> token padded out of attention, the same as a naturally-missing
    modality) for that fraction of TRAIN samples, forcing the model to recover the
    H&K signal cross-modally. Train dropout sees every modality at cal/te.

    ``test_drop_p`` is an INDEPENDENT EVAL-only dropout: after training, the SAME
    model is scored a 2nd time with ``test_drop_mod`` marked absent for that fraction
    of cal+te stars (1.0 = removed everywhere). Results land in
    ``info['q_cqr_drop']`` / ``info['yp_drop']`` so the caller can emit the
    with-vs-without-modality comparison on one trained model.

    ``drop_mod`` / ``test_drop_mod`` accept EITHER a single modality name or a
    list, in which case the listed modalities are dropped **JOINTLY** — the same
    rows lose all of them at once. Joint is the right training augmentation
    whenever the label is measured by more than one modality (vsini: apogee AND
    galah), because an eval that removes both is otherwise a train/eval mismatch
    the model never saw: see runner.py's ``--dropout-joint``. A bare string keeps
    the single-modality behaviour byte-identical (activity/lamost)."""
    import copy
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    w = np.asarray(w_tr, np.float32)
    w = (w / w.mean()).astype(np.float32)
    y_mean, y_std = float(y[tr].mean()), float(y[tr].std() + 1e-6)
    yz = (y - y_mean) / y_std
    perm = rng.permutation(len(tr)); n_val = max(256, int(len(tr) * val_frac))
    val_idx, fit_idx = tr[perm[:n_val]], tr[perm[n_val:]]
    w_fit = w[perm[n_val:]]

    # zi_direct: the same head on RAW z_i, no alignment module. See
    # age_transformer.ZiTransformer -- everything after the input projection is
    # the identical object, so the arms differ only in what the head reads.
    n_in_proj = 0
    if zi_direct:
        if not freeze_backbone:
            raise ValueError("zi_direct=True has no backbone to unfreeze; "
                             "match capacity via n_layers/ffn instead")
        z_dims = {m: int(store.z[m].shape[1]) for m in store.mods}
        model = ZiTransformer(z_dims, store.mods, int(store.aux.shape[1]),
                              d_model=d_model, n_heads=n_heads,
                              n_layers=n_layers, ffn=ffn, dropout=dropout,
                              n_quantiles=len(QUANTILES)).to(device)
        n_in_proj = model.n_in_proj_params
        print(f"  [zi_direct] raw z_i head; input projections {n_in_proj:,} params")
    else:
        backbone = copy.deepcopy(module.latent_backbone)   # fresh per call
        model = AgeTransformer(backbone, store.mods, module.config.d_shared,
            module.config.d_res, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            ffn=ffn, dropout=dropout, n_quantiles=len(QUANTILES),
            freeze_backbone=freeze_backbone).to(device)
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith("backbone.") and p.requires_grad]
    groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    if not freeze_backbone:
        bb = [p for n, p in model.named_parameters()
              if n.startswith("backbone.") and p.requires_grad]
        groups.append({"params": bb, "lr": lr_backbone, "weight_decay": weight_decay})
        print(f"  unfreeze: backbone trainable={sum(p.numel() for p in bb):,}")
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = _cqr_loss()
    yz_t = torch.from_numpy(yz.astype(np.float32)).to(device)
    w_t = torch.from_numpy(w_fit).to(device)
    _as_list = lambda v: ([] if v is None else
                          ([v] if isinstance(v, str) else list(v)))
    drop_mods = [m for m in _as_list(drop_mod) if m in store.mods]
    missing = [m for m in _as_list(drop_mod) if m not in store.mods]
    can_drop = drop_p > 0 and bool(drop_mods)
    if drop_p > 0 and missing:
        print(f"  [warn] modality-dropout requested {missing} not in "
              f"{store.mods}; ignored")
    if can_drop and len(drop_mods) > 1:
        print(f"  train dropout is JOINT over {drop_mods} (same rows lose all)")

    def run_loss(b_idx, b_w=None, train=False):
        z, mask, aux = store.batch(b_idx)
        if train and flex_dropout is not None:         # mode-mixture (catalog heads)
            flex_dropout.torch_masks(mask, device)
        elif train and can_drop:                       # token-level modality dropout
            sel = torch.rand(aux.shape[0], device=device) < drop_p
            for _m in drop_mods:                       # JOINT: one `sel` for all
                mask[_m] = mask[_m] & ~sel
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            pred = model(z, mask, aux).float()
            yb = yz_t[torch.from_numpy(np.ascontiguousarray(b_idx)).to(device)]
            per = loss_fn(pred.unsqueeze(1), yb.view(-1, 1)).sum(dim=(-2, -1))   # [B]
        if b_w is None:
            return per.mean()
        return (per * b_w).sum() / b_w.sum().clamp(min=1e-6)

    best, best_state, bad = float("inf"), None, 0
    n_fit = len(fit_idx)
    for ep in range(max_epochs):
        model.train()
        order = rng.permutation(n_fit)
        for s in range(0, n_fit, batch_size):
            sl = order[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = run_loss(fit_idx[sl], w_t[sl], train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = []
            for s in range(0, len(val_idx), 4096):
                vl.append(run_loss(val_idx[s:s + 4096]).item() * min(4096, len(val_idx) - s))
            vloss = sum(vl) / len(val_idx)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad >= patience:
            print(f"    ep {ep:3d}  val_pinball={vloss:.4f}  best={best:.4f}  bad={bad}")
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    test_drop_mods = [m for m in _as_list(test_drop_mod) if m in store.mods]
    t_missing = [m for m in _as_list(test_drop_mod) if m not in store.mods]
    can_test_drop = test_drop_p > 0 and bool(test_drop_mods)
    if test_drop_p > 0 and t_missing:
        print(f"  [warn] test-dropout {t_missing} not in {store.mods}; ignored")
    drop_rng = np.random.RandomState(seed + 1)

    @torch.no_grad()
    def predict_q(idx, drop=False):
        model.eval(); out = []
        # for a partial (0<p<1) test drop, pick the dropped subset once, deterministically
        dsel = (drop_rng.rand(len(idx)) < test_drop_p) if (drop and can_test_drop and test_drop_p < 1.0) else None
        # Withholding is ASSERTED, not assumed. `store.batch` does NOT zero the
        # z of an absent modality -- it hands the head the real vectors and
        # relies entirely on the attention padding -- so the only thing standing
        # between "withheld" and a silent leak is this mask. At p>=1.0 the count
        # of still-live dropped tokens must be exactly 0 over every eval batch.
        # (Leak-invariance for both head classes is verified separately by
        # analysis/verify_lamost_withheld_masking.py.)
        n_live = n_tok = 0
        for s in range(0, len(idx), 4096):
            z, mask, aux = store.batch(idx[s:s + 4096])
            if drop and can_test_drop:
                for _m in test_drop_mods:              # JOINT: one `dsel` for all
                    if test_drop_p >= 1.0:
                        mask[_m] = torch.zeros_like(mask[_m])
                    else:
                        sub = torch.from_numpy(dsel[s:s + 4096]).to(mask[_m].device)
                        mask[_m] = mask[_m] & ~sub
                    n_live += int(mask[_m].sum()); n_tok += int(mask[_m].numel())
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                out.append(model(z, mask, aux).float().cpu().numpy())
        if drop and can_test_drop and test_drop_p >= 1.0:
            assert n_live == 0, (f"withholding FAILED: {n_live:,}/{n_tok:,} "
                                 f"{test_drop_mods} tokens still non-padding")
            print(f"    [withheld] {test_drop_mods} non-padding tokens "
                  f"{n_live}/{n_tok:,} over {len(idx):,} stars -- ASSERTED 0")
        return np.sort(np.concatenate(out, 0) * y_std + y_mean, axis=1)

    q_cal_pred = predict_q(cal)
    q_cqr = cqr_adjust(q_cal_pred, y[cal], predict_q(te))
    info = {"best_val_pinball": float(best), "stopped_epoch": int(ep),
            "frozen": bool(freeze_backbone), "n_estimators_best": 0,
            "device": device.type, "modality_dropout_p": float(drop_p if can_drop else 0.0),
            "n_head_params": int(sum(p.numel() for p in head_params)),
            "n_trainable": int(sum(p.numel() for p in model.parameters()
                                   if p.requires_grad)),
            "n_in_proj_params": int(n_in_proj), "zi_direct": bool(zi_direct),
            # the ACTUAL arch, not args -- zi_unfrozen_equiv overrides n_layers/ffn
            "d_model": int(d_model), "n_layers": int(n_layers), "ffn": int(ffn)}
    if can_test_drop:
        # SAME trained model, modality dropped at inference (cal calibrated under the
        # same drop so CQR coverage stays honest).
        q_drop = cqr_adjust(predict_q(cal, drop=True), y[cal], predict_q(te, drop=True))
        info["q_cqr_drop"] = q_drop
        info["yp_drop"] = q_drop[:, 2].copy()
        info["test_dropout_p"] = float(test_drop_p)
        info["test_dropout_modality"] = ",".join(test_drop_mods)
    # median (idx 2) is untouched by cqr_adjust, so q_cqr[:,2] == raw median.
    if return_extras:
        extras = {"model": model, "y_mean": y_mean, "y_std": y_std,
                  "q_cal": q_cal_pred,
                  "y_cal": np.asarray(y[cal], dtype=float).copy()}
        return q_cqr[:, 2].copy(), q_cqr, info, extras
    return q_cqr[:, 2].copy(), q_cqr, info


# --------------------------------------------------------------------------- #
# 3. scoring — overall metrics + the BIAS buckets that motivate error weighting
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 2c. UNIMODAL benchmark feature — one XGB per single modality. Mirrors
#     age_gyro_benchmark.modality_flat: masked raw z[m] + single presence bit +
#     the encoder's baked-in 13-d aux (gaia astrometry/kinematics condition,
#     shared by every arm so comparing arms reads each modality's marginal
#     activity signal on top of the same condition). ``m=None`` = condition-only
#     ("Astrometry") floor. No gaia_aux/kinematics flags here — the activity
#     cache already carries them inside ``store.aux``.
# --------------------------------------------------------------------------- #
def modality_flat(store: RawStore, m) -> np.ndarray:
    cols = []
    if m is not None:
        mm = store.mask[m].float().numpy()[:, None]
        cols.append(store.z[m].float().numpy() * mm)
        cols.append(mm)                                  # single presence bit
    cols.append(store.aux.float().numpy())
    return np.concatenate(cols, axis=1).astype(np.float32)


def zi_flat(store: RawStore) -> np.ndarray:
    """ALL modalities' masked raw z_i + per-modality presence bits + baked-in aux —
    the ``zi_xgb`` arm's feature matrix. Matches ``age_gyro_benchmark.zi_flat``
    (presence bits included: activity is a single stratified split like age, so
    availability is identically distributed across train/cal/test)."""
    cols = []
    for m in store.mods:
        mm = store.mask[m].float().numpy()[:, None]
        cols.append(store.z[m].float().numpy() * mm)
    cols.append(np.stack([store.mask[m].float().numpy() for m in store.mods], axis=1))
    cols.append(store.aux.float().numpy())
    return np.concatenate(cols, axis=1).astype(np.float32)


def _r2(yt, yp):
    ss = ((yt - yp) ** 2).sum(); tot = ((yt - yt.mean()) ** 2).sum()
    return float(1 - ss / tot) if tot > 0 else float("nan")


def score_activity(arm, yt, yp, q_cqr, teff_class, e_std, *, error_weight):
    from scipy.stats import spearmanr
    bias = yp - yt                                   # + = over-predict (too active)
    lo, hi = q_cqr[:, 0], q_cqr[:, 4]                # 95% band (idx 0,4)
    lo68, hi68 = q_cqr[:, 1], q_cqr[:, 3]            # 68% band (idx 1,3)
    cov95 = float(((yt >= lo) & (yt <= hi)).mean())
    cov68 = float(((yt >= lo68) & (yt <= hi68)).mean())
    res = {"arm": arm, "error_weight": bool(error_weight), "n_test": int(len(yt)),
           "R2": _r2(yt, yp), "MAE": float(np.abs(bias).mean()),
           "bias": float(bias.mean()), "rmse": float(np.sqrt((bias ** 2).mean())),
           "spearman": float(spearmanr(yt, yp).correlation),
           "cov95": cov95, "width95": float((hi - lo).mean()),
           "cov68": cov68, "width68": float((hi68 - lo68).mean())}

    def bucket(mask_fn, vals, name):
        rows = []
        for key, m in mask_fn(vals):
            if m.sum() < 20:
                continue
            rows.append({"bucket": name, "key": key, "n": int(m.sum()),
                         "mean_true": float(yt[m].mean()), "bias": float(bias[m].mean()),
                         "mae": float(np.abs(bias[m]).mean()), "cov95": float(((yt[m] >= lo[m]) & (yt[m] <= hi[m])).mean())})
        return rows

    reg = np.where(yt < INACTIVE_THRESHOLD, "inactive",
          np.where(yt > ACTIVE_THRESHOLD, "active", "mid"))
    buckets = []
    buckets += bucket(lambda v: [(k, v == k) for k in ["inactive", "mid", "active"]],
                      reg, "regime")
    buckets += bucket(lambda v: [(k, v == k) for k in ["F", "G", "K", "M", "A"]],
                      np.asarray(teff_class, dtype=object), "teff_class")
    fin = np.isfinite(e_std)
    if fin.sum() > 100:
        qs = np.quantile(e_std[fin], [0.2, 0.4, 0.6, 0.8])
        lab = np.digitize(e_std, qs)
        buckets += bucket(lambda v: [(f"e_q{k}", (v == k) & fin) for k in range(5)],
                          lab, "err_quintile")
    return res, pd.DataFrame(buckets)


# --------------------------------------------------------------------------- #
# 4. one split end-to-end
# --------------------------------------------------------------------------- #
def _train_weights(args, y, e_std, tr):
    """Per-sample train-fold weights, mean-1. error-weight (inverse-variance) and/or
    density; uniform baseline. Shared by every arm so they are directly comparable."""
    if args.error_weight and np.isfinite(e_std).any():
        w = R._error_weights(e_std[tr], args.error_weight_floor, args.error_weight_power)
        if args.density_alpha > 0:
            w = w * R._density_weights(y[tr], args.density_alpha)
        tag = "ew"
    elif args.density_alpha > 0:
        w = R._density_weights(y[tr], args.density_alpha); tag = "dens"
    else:
        w = np.ones(len(tr), np.float32); tag = "noew"
    w = (w / w.mean()).astype(np.float32)
    print(f"  weights={tag} (error_weight={args.error_weight}, density_alpha={args.density_alpha})"
          f" range [{w.min():.2f},{w.max():.2f}]")
    return w, tag


def run_split(X, Zi, store, module, run_dir, split, args, out_dir, device):
    cfg = json.load(open(run_dir / "config.json"))
    star_ids = store.star_ids
    act = load_activity(star_ids)
    y = np.asarray(act["y"], dtype=float)
    teff_class = np.asarray(act["meta"]["activity_teff_class"], dtype=object)
    e_std = (np.asarray(act["weight_std"], dtype=float) if "weight_std" in act
             else np.full(len(y), np.nan))

    eligible = np.flatnonzero(np.isfinite(y))
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    print(f"\n=== {split} split === eligible={len(eligible):,} "
          f"| n_tr={len(tr):,} n_cal={len(cal):,} n_te={len(te):,}")

    w, wtag = _train_weights(args, y, e_std, tr)
    md = f"_mdrop{int(round(args.modality_dropout_p*100))}" if args.modality_dropout_p > 0 else ""
    yt = y[te]
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    if args.unimodal:
        # one XGB per single modality (+ aux-only floor); same splits/weights/CQR
        # as the multimodal arms, so rows are directly comparable.
        for m in [None] + list(store.mods):
            arm_tag = "uni_aux" if m is None else f"uni_{m}"
            print(f"\n########## arm={arm_tag} ({split}) ##########")
            yp, q_cqr, info = fit_xgb_q(
                modality_flat(store, m), y, tr, cal, te, sample_weight=w,
                max_depth=args.max_depth, n_estimators=args.n_estimators,
                learning_rate=args.learning_rate, subsample=args.subsample,
                colsample=args.colsample, min_child_weight=args.min_child_weight,
                reg_lambda=args.reg_lambda,
                early_stopping_rounds=args.early_stopping_rounds, val_frac=0.1,
                seed=42, device=device)
            res, buckets = score_activity(arm_tag, yt, yp, q_cqr, teff_class[te],
                                          e_std[te], error_weight=args.error_weight)
            pf = 1.0 if m is None else float(store.mask[m].float().mean())
            res.update(split=split, modality=("aux" if m is None else m),
                       present_frac=round(pf, 4),
                       n_estimators_best=info.get("n_estimators_best", 0),
                       device=info.get("device", device.type))
            pd.DataFrame([res]).to_csv(out_dir / f"summary__{split}__{arm_tag}.csv", index=False)
            buckets.to_csv(out_dir / f"bias_buckets__{split}__{arm_tag}.csv", index=False)
            print("\n--- summary ---")
            print(pd.DataFrame([res]).round(4).to_string(index=False))
            if args.dump_predictions:
                pd.DataFrame({
                    "gaia_source_id": star_ids[te], "split": split, "version": arm_tag,
                    "logRpHK_true": yt, "logRpHK_pred": yp, "residual": yp - yt,
                    "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
                    "q84": q_cqr[:, 3], "q975": q_cqr[:, 4],
                    "width95": q_cqr[:, 4] - q_cqr[:, 0],
                    "covered_95": ((yt >= q_cqr[:, 0]) & (yt <= q_cqr[:, 4])).astype(int),
                    "teff_class": teff_class[te], "e_logRpHKcl": e_std[te],
                    "active_true": (yt > ACTIVE_THRESHOLD).astype(int),
                }).to_csv(out_dir / f"predictions__{split}__{arm_tag}.csv", index=False)
                print(f"  dumped predictions -> predictions__{split}__{arm_tag}.csv")
            results.append(res)
        print(f"\nartifacts -> {out_dir}")
        return results

    for arm in args.arms:
        print(f"\n########## arm={arm} ({split}) ##########")
        if arm in ("xgb", "zi_xgb"):
            M = X if arm == "xgb" else Zi
            if M is None:
                raise ValueError(f"{arm} arm requires its feature matrix")
            yp, q_cqr, info = fit_xgb_q(
                M, y, tr, cal, te, sample_weight=w, max_depth=args.max_depth,
                n_estimators=args.n_estimators, learning_rate=args.learning_rate,
                subsample=args.subsample, colsample=args.colsample,
                min_child_weight=args.min_child_weight, reg_lambda=args.reg_lambda,
                early_stopping_rounds=args.early_stopping_rounds, val_frac=0.1,
                seed=42, device=device)
            arm_tag = f"{arm}_{wtag}"
        else:  # frozen_tx / unfrozen_tx / zi_tx / zi_unfrozen_equiv
            save_head = bool(getattr(args, "save_head", False)) and split == "full"
            _zi = arm in ("zi_tx", "zi_unfrozen_equiv")
            # zi_unfrozen_equiv spends unfrozen_tx's parameter budget on
            # depth/width instead of on the alignment backbone -- see
            # age_transformer.zi_equiv_config.
            _nl, _ff = args.n_layers, args.ffn
            if arm == "zi_unfrozen_equiv":
                _tgt = args.zi_equiv_params
                if _tgt <= 0:
                    _tgt = unfrozen_tx_n_trainable(
                        module, store.mods, d_model=args.d_model,
                        n_heads=args.n_heads, n_layers=args.n_layers,
                        ffn=args.ffn)
                    print(f"  [zi_equiv] target auto = unfrozen_tx trainable "
                          f"= {_tgt:,}")
                _c = zi_equiv_config({m: int(store.z[m].shape[1]) for m in store.mods},
                                     store.mods, int(store.aux.shape[1]),
                                     _tgt, d_model=args.d_model)
                _nl, _ff = _c["n_layers"], _c["ffn"]
                print(f"  [zi_equiv] target {_tgt:,} -> "
                      f"n_layers={_nl} ffn={_ff} = {_c['n_params']:,} "
                      f"({_c['rel_err']*100:+.2f}%)")
            ret = train_tx_activity(
                store, module, y, tr, cal, te,
                freeze_backbone=(arm != "unfrozen_tx"), w_tr=w, zi_direct=_zi,
                drop_mod=args.dropout_modality, drop_p=args.modality_dropout_p,
                d_model=args.d_model, n_heads=args.n_heads, n_layers=_nl,
                ffn=_ff, dropout=args.dropout, lr_head=args.lr_head,
                lr_backbone=args.lr_backbone, weight_decay=args.weight_decay,
                batch_size=args.batch_size, max_epochs=args.max_epochs,
                patience=args.patience, val_frac=0.1, seed=args.seed, device=device,
                test_drop_mod=args.test_dropout_modality, test_drop_p=args.test_dropout_p,
                flex_dropout=FD.from_args(args, store.mods),
                return_extras=save_head)
            if save_head:
                yp, q_cqr, info, extras = ret
            else:
                yp, q_cqr, info = ret
            arm_tag = f"{arm}_{wtag}{md}"
            if getattr(args, "flex_dropout", False):
                arm_tag += "_flex"
            # ZiTransformer has no (d_shared, d_res) backbone, so the fitted-head
            # blob -- which load_fitted_head rebuilds an AgeTransformer from --
            # cannot represent it. Skip rather than write an unloadable file.
            if save_head and _zi:
                print(f"  [save-head] skipped for {arm}: ZiTransformer is not "
                      f"an AgeTransformer and would not round-trip")
            elif save_head:
                save_fitted_head(
                    out_dir / f"head_{arm_tag}", extras,
                    mods=store.mods, d_shared=module.config.d_shared,
                    d_res=module.config.d_res,
                    arch={"d_model": args.d_model, "n_heads": args.n_heads,
                          "n_layers": args.n_layers, "ffn": args.ffn,
                          "dropout": args.dropout,
                          "freeze_backbone": arm == "frozen_tx"},
                    recipe={"task": "activity_logRpHK", "arm": arm_tag,
                            "split": split, "seed": 42,
                            "error_weight": bool(args.error_weight),
                            "flex_dropout": bool(getattr(args, "flex_dropout", False)),
                            "checkpoint": args.checkpoint})

        res, buckets = score_activity(arm_tag, yt, yp, q_cqr, teff_class[te], e_std[te],
                                      error_weight=args.error_weight)
        res.update(split=split, n_estimators_best=info.get("n_estimators_best", 0),
                   device=info.get("device", device.type),
                   modality_dropout_p=info.get("modality_dropout_p", 0.0),
                   test_dropout_p=0.0, test_dropout_modality="")
        # Params + seed used to live only in stdout, so every published activity
        # summary before 2026-08-09 has no way to say how big its head was --
        # which is exactly what a "is this arm parameter-matched?" question needs.
        res.update(seed=int(args.seed),
                   d_model=info.get("d_model", args.d_model),
                   n_layers=info.get("n_layers", args.n_layers),
                   ffn=info.get("ffn", args.ffn),
                   zi_direct=bool(info.get("zi_direct", False)),
                   n_head_params=int(info.get("n_head_params", 0)),
                   n_trainable=int(info.get("n_trainable", 0)),
                   n_in_proj_params=int(info.get("n_in_proj_params", 0)))
        pd.DataFrame([res]).to_csv(out_dir / f"summary__{split}__{arm_tag}.csv", index=False)
        buckets.to_csv(out_dir / f"bias_buckets__{split}__{arm_tag}.csv", index=False)
        print("\n--- summary ---")
        print(pd.DataFrame([res]).round(4).to_string(index=False))
        print("\n--- bias by bucket (+ = over-predict / too active) ---")
        print(buckets.round(3).to_string(index=False))
        if args.dump_predictions:
            pd.DataFrame({
                "gaia_source_id": star_ids[te], "split": split, "version": arm_tag,
                "logRpHK_true": yt, "logRpHK_pred": yp, "residual": yp - yt,
                "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
                "q84": q_cqr[:, 3], "q975": q_cqr[:, 4],
                "width95": q_cqr[:, 4] - q_cqr[:, 0],
                "covered_95": ((yt >= q_cqr[:, 0]) & (yt <= q_cqr[:, 4])).astype(int),
                "teff_class": teff_class[te], "e_logRpHKcl": e_std[te],
                "active_true": (yt > ACTIVE_THRESHOLD).astype(int),
            }).to_csv(out_dir / f"predictions__{split}__{arm_tag}.csv", index=False)
            print(f"  dumped predictions -> predictions__{split}__{arm_tag}.csv")
        results.append(res)

        # --- INDEPENDENT test-time dropout: SAME trained model, modality removed at
        #     inference (e.g. 100% drop lamost). Second scored row + bias buckets. ---
        if "q_cqr_drop" in info:
            q_d = info["q_cqr_drop"]; yp_d = info["yp_drop"]
            pct = int(round(info["test_dropout_p"] * 100))
            drop_tag = f"{arm_tag}_testdrop{pct}_{info['test_dropout_modality']}"
            res_d, buckets_d = score_activity(drop_tag, yt, yp_d, q_d, teff_class[te],
                                              e_std[te], error_weight=args.error_weight)
            res_d.update(split=split, n_estimators_best=0,
                         device=info.get("device", device.type),
                         modality_dropout_p=info.get("modality_dropout_p", 0.0),
                         test_dropout_p=info["test_dropout_p"],
                         test_dropout_modality=info["test_dropout_modality"])
            pd.DataFrame([res_d]).to_csv(out_dir / f"summary__{split}__{drop_tag}.csv", index=False)
            buckets_d.to_csv(out_dir / f"bias_buckets__{split}__{drop_tag}.csv", index=False)
            print(f"\n--- summary (TEST-DROP {pct}% {info['test_dropout_modality']}, same model) ---")
            print(pd.DataFrame([res_d]).round(4).to_string(index=False))
            if args.dump_predictions:
                pd.DataFrame({
                    "gaia_source_id": star_ids[te], "split": split, "version": drop_tag,
                    "logRpHK_true": yt, "logRpHK_pred": yp_d, "residual": yp_d - yt,
                    "q025": q_d[:, 0], "q16": q_d[:, 1], "q50": q_d[:, 2],
                    "q84": q_d[:, 3], "q975": q_d[:, 4],
                    "width95": q_d[:, 4] - q_d[:, 0],
                    "covered_95": ((yt >= q_d[:, 0]) & (yt <= q_d[:, 4])).astype(int),
                    "teff_class": teff_class[te], "e_logRpHKcl": e_std[te],
                    "active_true": (yt > ACTIVE_THRESHOLD).astype(int),
                }).to_csv(out_dir / f"predictions__{split}__{drop_tag}.csv", index=False)
                print(f"  dumped predictions -> predictions__{split}__{drop_tag}.csv")
            results.append(res_d)
    print(f"\nartifacts -> {out_dir}")
    return results


# --------------------------------------------------------------------------- #
# 5. main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="activity raw-token cache; default <run-dir>/activity_raw_tokens.npz")
    ap.add_argument("--split", default="both", choices=["clean", "full", "both"])
    ap.add_argument("--arms", default="xgb",
                    help="comma list from " + ",".join(ARMS) + " (xgb on frozen feats; "
                         "zi_xgb on raw concatenated z_i = the encoder-output info "
                         "ceiling, age/binarity convention; frozen_tx/unfrozen_tx = "
                         "AgeTransformer head on the frozen vs END-TO-END-trained "
                         "bottleneck; modality encoders stay frozen)")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for the TRANSFORMER arms (init + val carve). "
                         "Default 42 reproduces every published run. The XGB "
                         "arms stay pinned at 42 on purpose -- they are "
                         "deterministic references, not seed-averaged.")
    ap.add_argument("--zi-equiv-params", dest="zi_equiv_params", type=int,
                    default=0,
                    help="trainable-param target for zi_unfrozen_equiv; "
                         "(n_layers, ffn) are searched to hit it.")
    ap.add_argument("--unimodal", action="store_true",
                    help="UNIMODAL benchmark instead of --arms: one XGB per single "
                         "modality (masked raw z_i + presence bit + the baked-in 13-d "
                         "aux condition) plus a uni_aux condition-only floor; same "
                         "splits/weights/CQR as the multimodal arms")
    # token-level modality dropout (transformer arms only)
    ap.add_argument("--modality-dropout-p", dest="modality_dropout_p", type=float, default=0.0,
                    help="prob of marking --dropout-modality ABSENT per train sample "
                         "(tx arms) — forces cross-modal recovery of the H&K signal")
    ap.add_argument("--dropout-modality", dest="dropout_modality", default="lamost")
    # TEST-TIME dropout — INDEPENDENT of train dropout. Evaluates the SAME trained
    # model a second time with --test-dropout-modality marked absent for a fraction
    # (1.0 = removed for every test star). The model still trained WITH the modality
    # (at --modality-dropout-p); this measures how well it recovers the target with
    # that modality gone at inference. Emits a second `*_testdrop<NN>` summary row
    # with R2/coverage on the dropped eval. tx arms only.
    ap.add_argument("--test-dropout-p", dest="test_dropout_p", type=float, default=0.0,
                    help="prob of marking --test-dropout-modality ABSENT per TEST star "
                         "(eval-only, decoupled from train dropout; 1.0 = drop it for "
                         "all test+cal stars)")
    ap.add_argument("--test-dropout-modality", dest="test_dropout_modality", default="lamost")
    # error-weighted loss (the headline knob)
    ap.add_argument("--error-weight", action="store_true",
                    help="inverse-variance loss from e_logRpHKcl (undo regression "
                         "dilution in the noisy inactive tail)")
    ap.add_argument("--error-weight-floor", type=float, default=0.05)
    ap.add_argument("--error-weight-power", type=float, default=2.0)
    ap.add_argument("--density-alpha", type=float, default=0.0,
                    help="optional 1/density^alpha balance, multiplied into the "
                         "error weights (off by default — density is not the lever)")
    # xgb capacity
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--n-estimators", dest="n_estimators", type=int, default=3000)
    ap.add_argument("--learning-rate", dest="learning_rate", type=float, default=0.03)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample", type=float, default=0.8)
    ap.add_argument("--min-child-weight", dest="min_child_weight", type=float, default=5.0)
    ap.add_argument("--reg-lambda", dest="reg_lambda", type=float, default=1.0)
    ap.add_argument("--early-stopping-rounds", dest="early_stopping_rounds", type=int, default=50)
    # transformer-arm head + optim (frozen_tx / unfrozen_tx)
    ap.add_argument("--d-model", dest="d_model", type=int, default=256)
    ap.add_argument("--n-heads", dest="n_heads", type=int, default=8)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-head", dest="lr_head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=512)
    ap.add_argument("--max-epochs", dest="max_epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    # extraction + io
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--token-mode", default="both",
                    choices=["both", "shared_mean"],
                    help="which alignment streams reach the head. 'both' (default) "
                         "= per-modality (shared 64, residual 192) tokens, the "
                         "published config. 'shared_mean' = ONE token, the "
                         "modality-mean shared vector (64 d) that L_smooth is "
                         "actually computed on. See the AgeTransformer docstring; "
                         "shared_mean arms are only comparable ACROSS encoders.")
    ap.add_argument("--dump-predictions", action="store_true")
    ap.add_argument("--save-head", dest="save_head", action="store_true",
                    help="persist trained tx heads (full split only) to "
                         "<out-dir>/head_<arm_tag>/ via age_transformer."
                         "save_fitted_head, for catalog load-and-predict")
    FD.add_flex_args(ap)
    args = ap.parse_args()
    # Set once, printed, and reflected in the out-dir below so a shared_mean run
    # can never be mistaken for a published 'both' run.
    _AT.TOKEN_MODE = args.token_mode
    print(f"[token-mode] {args.token_mode}"
          + ("" if args.token_mode == "both"
             else "  -- shared stream ONLY (modality-mean, 64 d); "
                  "NOT capacity-matched to 'both'"))
    args.arms = [a for a in args.arms.split(",") if a]
    bad = [a for a in args.arms if a not in ARMS]
    if bad:
        ap.error(f"unknown arm(s) {bad}; choose from {ARMS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    raw_cache = args.raw_cache or (args.run_dir / "activity_raw_tokens.npz")
    raw = extract_raw_activity(args.run_dir, args.checkpoint, raw_cache,
                               args.extract_batch_size, args.num_workers)
    store = RawStore(raw, device)
    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    print(f"module {module.num_parameters():,} params | arms={args.arms} (5-quantile CQR)")

    # feature matrices only needed for their arms; skip the pass otherwise.
    X = (build_features(store, module, device)
         if "xgb" in args.arms and not args.unimodal else None)
    Zi = (zi_flat(store)
          if "zi_xgb" in args.arms and not args.unimodal else None)
    out_dir = args.out_dir or (args.run_dir / (
        "activity_xgb_unimodal" if args.unimodal else
        f"activity_xgb_{'ew' if args.error_weight else 'noew'}"))
    if args.token_mode != "both":
        out_dir = out_dir.with_name(out_dir.name + "_sharedmean")
        print(f"[token-mode] out-dir tagged -> {out_dir}")
    for sp in (["clean", "full"] if args.split == "both" else [args.split]):
        run_split(X, Zi, store, module, args.run_dir, sp, args, out_dir, device)


if __name__ == "__main__":
    main()
