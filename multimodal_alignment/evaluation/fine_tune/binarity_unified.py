"""Binarity *unified* fine-tune — ONE binary/single classifier over the WHOLE
aligned dataset, instead of the per-physical-channel probes of
``binarity_finetune.py``.

Positive  = the star is flagged a binary in ANY physical channel
            (eclipsing OR sb1 OR sb2 OR astrometric OR wide) — the union of all
            ``phys_<cl>`` labels, with **NO modality gating** (user choice). This
            deliberately INCLUDES all-sky Gaia binaries whose signal may not live
            in a modality we encode — the unified task asks "given everything we
            see, can we call this star a binary?", so we keep every positive.
Negative  = ``confident_single`` (no +1 in any channel + photometric AND
            spectroscopic non-detection + RUWE<1.4) — the trustworthy-negative
            pool from ``binarity_physical_gold`` / [[binarity_clean_negatives]].

This is the nss_hard idea (one hard binary/single call) but over the FULL aligned
population rather than the Kepler-field ``nss_dataset.csv`` catalog.

Single training, TWO held-out evals (the user wanted "both" — and gold is already
near-solved, so it is kept only as a cheap reference, not a second training):

  * ``unified_cs``   — held-out ``confident_single`` negatives. **THE headline.**
                       Train- and test-negatives come from the same pool, so
                       modality availability is matched (no gold-style leak) and
                       the ROC is the honest full-dataset binary/single number.
  * ``unified_gold`` — gold singles (``binarity_class==0`` in nss_dataset.csv) as
                       negatives. Reference only. ⚠ Gold is ~99% kepler_lc while
                       the confident_single train-negs are ~6% kepler_lc, so a
                       "has kepler_lc" shortcut can bias this eval (the per-channel
                       tool gates train-negs to fix it; a unified OR-of-all-channels
                       positive has no single primary modality to gate to, and the
                       user asked for no gating). Read it as a sanity reference, not
                       a clean metric — the cs eval is the real one.

Arms (identical to binarity_finetune): zi_xgb, zi_tx, frozen_xgb, frozen_tx,
unfrozen_tx. Each arm is trained ONCE; both evals slice the SAME predictions
(test-positives are shared), so there is no double-training.

  python -m multimodal_alignment.evaluation.fine_tune.binarity_unified \
      --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
      --arms zi_xgb,zi_tx,frozen_xgb,frozen_tx,unfrozen_tx \
      --dump-predictions
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import torch

from multimodal_alignment.evaluation.fine_tune import flex_dropout as FD
from multimodal_alignment.dataset import MultimodalRecordDataset
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint,
)
from multimodal_alignment.evaluation.fine_tune.datasets import (
    load_binarity_merged, load_gaia_aux, load_kinematics_aux,
)
from multimodal_alignment.evaluation.fine_tune.binarity_physical_gold import (
    _load_confident_single_ids, _load_gold_single_ids, PHYS_CLASSES,
    DEFAULT_CONFORMAL_ALPHAS,
)
from multimodal_alignment.evaluation.fine_tune.binarity_finetune import (
    ALL_ARMS, extract_raw_binarity, zi_flat, frozen_flat, ZiTransformer,
    train_tx_cls, fit_xgb_cls, score_row, _join_phys, load_nss_hard,
)
from multimodal_alignment.evaluation.fine_tune.age_transformer import (
    AgeTransformer, RawStore, CAPACITY_SWEEP, SWEEP_N_HEADS,
)
from multimodal_alignment.evaluation.fine_tune import age_transformer as _AT


# --------------------------------------------------------------------------- #
# run every requested arm ONCE, score on BOTH eval populations by slicing the
# combined test predictions (test-positives are shared between the two evals).
# --------------------------------------------------------------------------- #
def _row_signatures(X: np.ndarray, dims: list[int]) -> np.ndarray:
    """Presence pattern per row read off the zero-blocks of the flat feature
    matrix (works uniformly for base and flex-augmented rows): [N, M] bool."""
    sig = np.zeros((len(X), len(dims)), dtype=bool)
    off = 0
    for j, d in enumerate(dims):
        sig[:, j] = np.abs(X[:, off:off + d]).max(axis=1) > 0
        off += d
    return sig


def _signature_balance_weights(sig: np.ndarray, y: np.ndarray, mods, *,
                               target: float, cap: float, min_n: int):
    """Per-row weights making P(y=1 | signature) == target within every
    signature (the presence shortcut then carries no gradient). Signatures
    with a single class or n < min_n get weight 0 — there is no counterfactual
    to learn from, and any nonzero weight would re-open the shortcut."""
    code = sig @ (1 << np.arange(sig.shape[1], dtype=np.int64))
    w = np.zeros(len(y), dtype=np.float32)
    rows = []
    for c in np.unique(code):
        m = code == c
        n, npos = int(m.sum()), int(y[m].sum())
        name = "+".join(str(mo) for mo, b in zip(mods, sig[np.argmax(m)]) if b) or "none"
        row = {"signature": name, "n": n, "pos_rate": npos / n, "w_pos": 0.0,
               "w_neg": 0.0, "excluded": True}
        if n >= min_n and 0 < npos < n:
            rate = npos / n
            w_pos, w_neg = target / rate, (1 - target) / (1 - rate)
            scale = n / (npos * w_pos + (n - npos) * w_neg)   # keep group mass
            w_pos, w_neg = (np.clip(v * scale, 1 / cap, cap) for v in (w_pos, w_neg))
            w[m] = np.where(y[m] == 1, w_pos, w_neg)
            row.update(w_pos=float(w_pos), w_neg=float(w_neg), excluded=False)
        rows.append(row)
    return w, pd.DataFrame(rows).sort_values("n", ascending=False)


def _within_signature_roc(X_zi, te_rows, p, yte, dims, mods, min_n=200):
    """Leak-free guardrail: ROC inside each fixed presence signature (presence
    is constant there by construction). Prints per-signature + n-weighted mean."""
    from sklearn.metrics import roc_auc_score
    sig = _row_signatures(X_zi[te_rows], dims)
    code = sig @ (1 << np.arange(sig.shape[1], dtype=np.int64))
    rows = []
    for c in np.unique(code):
        m = code == c
        if m.sum() < min_n or len(np.unique(yte[m])) < 2:
            continue
        name = "+".join(str(mo) for mo, b in zip(mods, sig[np.argmax(m)]) if b)
        rows.append({"signature": name, "n": int(m.sum()),
                     "pos_rate": float(yte[m].mean()),
                     "roc": float(roc_auc_score(yte[m], p[m]))})
    tab = pd.DataFrame(rows).sort_values("n", ascending=False)
    if len(tab):
        wmean = float(np.average(tab["roc"], weights=tab["n"]))
        print(f"  [zi_xgb] WITHIN-SIGNATURE ROC (cs test, n>={min_n}): "
              f"n-weighted mean = {wmean:.4f}")
        print(tab.round(4).to_string(index=False))
    return tab


def run_arms_unified(store, module, X_zi, X_fr, y, fit, cal, *, tp, tn_cs, gr,
                     arms, tx_caps, mod_dims_t, args, conformal_alphas, preds_dir,
                     all_rows, device, star_ids, pred_rows=None, dump=False):
    """tp = test positive rows; tn_cs = held-out confident_single test negatives;
    gr = gold-single rows. Trains each arm on (fit, cal), predicts once on the
    concatenation [tp, tn_cs, gr], then emits a ``unified_cs`` row (tp vs tn_cs)
    and a ``unified_gold`` row (tp vs gr) from the SAME predictions."""
    import copy
    n_tp, n_cs, n_gr = len(tp), len(tn_cs), len(gr)
    te_both = np.concatenate([tp, tn_cs, gr]).astype(np.int64)
    ycal = y[cal].astype(np.int32)

    # local index slices into te_both / p_both for each eval population
    cs_local = np.arange(0, n_tp + n_cs)                              # [pos | cs-neg]
    gold_local = np.concatenate([np.arange(0, n_tp),
                                 np.arange(n_tp + n_cs, n_tp + n_cs + n_gr)])
    yte_cs = np.concatenate([np.ones(n_tp), np.zeros(n_cs)]).astype(np.int32)
    yte_gold = np.concatenate([np.ones(n_tp), np.zeros(n_gr)]).astype(np.int32)

    def emit(arm, space, p_cal, p_both, info):
        for label, local, yte in (("unified_cs", cs_local, yte_cs),
                                   ("unified_gold", gold_local, yte_gold)):
            te_g = te_both[local]
            r = score_row(label, arm, space, p_cal, ycal, p_both[local], yte,
                          int((yte == 1).sum()), int((yte == 0).sum()), dict(info),
                          conformal_alphas, preds_dir, te=te_g, star_ids=star_ids,
                          pred_rows=pred_rows, dump=dump)
            r["eval_pop"] = "confident_single" if label == "unified_cs" else "gold_single"
            all_rows.append(r)
            print(f"  [{arm:18}|{label:12}] ROC={r['roc_auc']:.3f} PR={r['pr_auc']:.3f} "
                  f"prec={r['precision']:.3f} rec={r['recall']:.3f} ECE={r['ece_raw']:.3f}")

    if "zi_xgb" in arms and X_zi is not None:
        X_use, y_use, fit_use = X_zi, y, fit
        fd = FD.from_args(args, store.mods)
        if fd is not None:
            pres_fit = np.stack([store.mask[m].bool().numpy()[fit]
                                 for m in store.mods], axis=1)
            dims = [store.z[m].shape[1] for m in store.mods]
            X_use, y_use, fit_use = FD.augment_rows_zero_blocks(
                X_zi, y, fit, pres_fit, dims, fd,
                np.random.RandomState(args.seed), n_copies=args.flex_copies)
            print(f"  [zi_xgb] flex-dropout augmentation: fit "
                  f"{len(fit)} -> {len(fit_use)} rows (copies={args.flex_copies})")
        w_full = None
        if getattr(args, "signature_balance", False):
            dims = [store.z[m].shape[1] for m in store.mods]
            sig_fit = _row_signatures(X_use[fit_use], dims)
            w_fit, wtab = _signature_balance_weights(
                sig_fit, y_use[fit_use], store.mods, target=args.sigbal_target,
                cap=args.sigbal_cap, min_n=args.sigbal_min_n)
            keep = w_fit > 0
            n_drop = int((~keep).sum())
            print(f"  [zi_xgb] signature-balance: target={args.sigbal_target} "
                  f"cap={args.sigbal_cap} | {keep.sum():,} fit rows weighted, "
                  f"{n_drop:,} dropped (single-class / n<{args.sigbal_min_n} signatures)")
            print(wtab.round(4).to_string(index=False))
            w_full = np.zeros(len(X_use), dtype=np.float32)
            w_full[fit_use] = w_fit
            fit_use = fit_use[keep]
        save_head = bool(getattr(args, "save_head", False))
        ret = fit_xgb_cls(X_use, y_use, fit_use, cal, te_both, max_depth=args.xgb_depth,
            n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
            early_stopping_rounds=50, seed=args.seed, device=device,
            return_model=save_head, sample_weight=w_full)
        if save_head:
            pc, pt, info, booster = ret
            head_dir = preds_dir.parent / "head_zi_xgb"
            head_dir.mkdir(parents=True, exist_ok=True)
            booster.save_model(head_dir / "booster.json")
            np.savez(head_dir / "cal.npz", p_cal=pc,
                     y_cal=ycal.astype(np.int32))
            import json as _json
            (head_dir / "head_meta.json").write_text(_json.dumps({
                "class": "xgb.XGBClassifier", "arm": "zi_xgb",
                "mods": [str(m) for m in store.mods],
                "mod_dims": [int(store.z[m].shape[1]) for m in store.mods],
                "aux_dim": int(store.aux.shape[1]),
                "flex_dropout": FD.from_args(args, store.mods) is not None,
                "flex_copies": int(getattr(args, "flex_copies", 0) or 0),
                "signature_balance": ({"target": args.sigbal_target,
                                       "cap": args.sigbal_cap,
                                       "min_n": args.sigbal_min_n}
                                      if getattr(args, "signature_balance", False)
                                      else False),
                "seed": int(args.seed), "checkpoint": str(args.checkpoint),
                "contract": "X = concat(z_m * mask_m for m in mods) + aux(13); "
                            "NO presence bits, NO gaia/kin aux (this training). "
                            "p_raw = XGBClassifier.load_model(booster.json)."
                            "predict_proba(X)[:,1]; calibrated p via "
                            "calibrate_probabilities(p_cal, y_cal, p_raw) from "
                            "cal.npz (isotonic on the calibration fold).",
            }, indent=1))
            print(f"  [zi_xgb] saved head -> {head_dir}")
        else:
            pc, pt, info = ret
        emit("zi_xgb", "z_i", pc, pt, info)
        # leak-free guardrail: ROC with presence held fixed (deployed flex head
        # baseline 2026-07-14: n-weighted mean ~0.89, range 0.87-0.91)
        dims = [store.z[m].shape[1] for m in store.mods]
        sig_tab = _within_signature_roc(X_zi, te_both[cs_local], pt[cs_local],
                                        yte_cs, dims, store.mods)
        sig_tab.to_csv(preds_dir.parent / "within_signature_roc_zi_xgb.csv",
                       index=False)
    if "frozen_xgb" in arms and X_fr is not None:
        pc, pt, info = fit_xgb_cls(X_fr, y, fit, cal, te_both, max_depth=args.xgb_depth,
            n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
            early_stopping_rounds=50, seed=args.seed, device=device)
        emit("frozen_xgb", "mean_full", pc, pt, info)
    # `zi_tx` carries the aux token; `zi_tx_noaux` is the pre-2026-08-10 arm that
    # dropped it. Both run from the same code path so the ONLY difference is the
    # token -- which is what makes the aux effect measurable instead of assumed.
    for _arm, _aux_dim in (("zi_tx", int(store.aux.shape[1])),
                           ("zi_tx_noaux", None)):
        if _arm not in arms:
            continue
        mk = (lambda ad=_aux_dim: ZiTransformer(mod_dims_t, d_model=args.d_model,
            n_heads=SWEEP_N_HEADS, n_layers=args.n_layers, ffn=args.ffn,
            dropout=args.dropout, aux_dim=ad))
        pc, pt, info = train_tx_cls(mk, store, module, y, fit, cal, te_both,
            freeze_backbone=True, lr_head=args.lr_head, lr_backbone=args.lr_backbone,
            weight_decay=args.weight_decay, batch_size=args.batch_size,
            max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
            device=device, is_bottleneck=False)
        # The zi arms used to emit no arch at all, so a published row could not
        # answer "was this parameter-matched?". Record it.
        _probe = mk()
        info = dict(info, d_model=args.d_model, n_layers=args.n_layers,
                    ffn=args.ffn, zi_aux=bool(_aux_dim),
                    n_in_proj_params=_probe.n_in_proj_params,
                    n_trainable=sum(p.numel() for p in _probe.parameters()
                                    if p.requires_grad))
        del _probe
        emit(_arm, "z_i", pc, pt, info)
    for cap in tx_caps:
        pm_tag = f"{cap['d_model']}d{cap['n_layers']}L"
        for arm, frz in [("frozen_tx", True), ("unfrozen_tx", False)]:
            if arm not in arms:
                continue
            def mk(cap=cap, frz=frz):
                bb = copy.deepcopy(module.latent_backbone)
                return AgeTransformer(bb, store.mods, module.config.d_shared,
                    module.config.d_res, d_model=cap["d_model"], n_heads=cap["n_heads"],
                    n_layers=cap["n_layers"], ffn=cap["ffn"], dropout=args.dropout,
                    n_quantiles=1, freeze_backbone=frz)
            pc, pt, info = train_tx_cls(mk, store, module, y, fit, cal, te_both,
                freeze_backbone=frz, lr_head=args.lr_head, lr_backbone=args.lr_backbone,
                weight_decay=args.weight_decay, batch_size=args.batch_size,
                max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
                device=device, is_bottleneck=True)
            info = dict(info, d_model=cap["d_model"], n_layers=cap["n_layers"])
            emit(f"{arm}_{pm_tag}" if len(tx_caps) > 1 else arm, "mean_full", pc, pt, info)


# --------------------------------------------------------------------------- #
# UNIMODAL benchmark — one XGB per single modality. Each arm sees ONLY that
# modality's raw z_i (masked) plus the shared conditioning side-channel
# (encoder aux + optional gaia_aux/kinematics), so comparing arms isolates each
# modality's marginal binary/single signal on top of the same Gaia condition.
# A ``uni_aux`` baseline (condition only, no modality embedding) gives the floor.
# --------------------------------------------------------------------------- #
def _modality_feature(store, m, aux_extra):
    """Single-modality XGB feature: ``masked z[m]`` ++ encoder aux ++ optional
    gaia/kinematics aux (the conditioning side-channel). ``m=None`` builds the
    aux-only baseline. NB: deliberately NO per-modality presence bit — a single
    "has-<modality>" column is exactly the shortcut that collapses the gold ROC
    (gold singles are ~99% kepler_lc vs ~6% in the train negatives); see
    ``binarity_finetune.zi_flat``."""
    cols = []
    if m is not None:
        mm = store.mask[m].float().numpy()[:, None]
        cols.append(store.z[m].float().numpy() * mm)
    cols.append(store.aux.float().numpy())
    if aux_extra is not None:
        cols.append(aux_extra)
    return np.concatenate(cols, axis=1).astype(np.float32)


def run_unimodal_binarity(store, y, fit, cal, *, tp, tn_cs, gr, mods, aux_extra,
                          args, conformal_alphas, preds_dir, all_rows, device,
                          star_ids, pred_rows=None, dump=False):
    """Loop a single XGB over each modality in ``mods`` (plus ``None`` = aux-only
    baseline), scoring the SAME two eval populations (cs headline + gold ref) the
    multimodal tool does, by slicing the combined [tp, tn_cs, gr] predictions."""
    n_tp, n_cs, n_gr = len(tp), len(tn_cs), len(gr)
    te_both = np.concatenate([tp, tn_cs, gr]).astype(np.int64)
    ycal = y[cal].astype(np.int32)
    cs_local = np.arange(0, n_tp + n_cs)
    gold_local = np.concatenate([np.arange(0, n_tp),
                                 np.arange(n_tp + n_cs, n_tp + n_cs + n_gr)])
    yte_cs = np.concatenate([np.ones(n_tp), np.zeros(n_cs)]).astype(np.int32)
    yte_gold = np.concatenate([np.ones(n_tp), np.zeros(n_gr)]).astype(np.int32)

    for m in mods:
        arm = "uni_aux" if m is None else f"uni_{m}"
        present = 1.0 if m is None else float(store.mask[m].float().mean())
        X = _modality_feature(store, m, aux_extra)
        pc, pt, info = fit_xgb_cls(X, y, fit, cal, te_both, max_depth=args.xgb_depth,
            n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
            early_stopping_rounds=50, seed=args.seed, device=device)
        info = dict(info, modality=("aux" if m is None else m),
                    present_frac=round(present, 4), n_feat=int(X.shape[1]))
        for label, local, yte in (("unified_cs", cs_local, yte_cs),
                                   ("unified_gold", gold_local, yte_gold)):
            te_g = te_both[local]
            r = score_row(label, arm, "z_i", pc, ycal, pt[local], yte,
                          int((yte == 1).sum()), int((yte == 0).sum()), dict(info),
                          conformal_alphas, preds_dir, te=te_g, star_ids=star_ids,
                          pred_rows=pred_rows, dump=dump)
            r["eval_pop"] = "confident_single" if label == "unified_cs" else "gold_single"
            all_rows.append(r)
            print(f"  [{arm:18}|{label:12}] ROC={r['roc_auc']:.3f} PR={r['pr_auc']:.3f} "
                  f"prec={r['precision']:.3f} rec={r['recall']:.3f} present={present:.2f}")


# --------------------------------------------------------------------------- #
# MATCHED-CHANNEL unimodal benchmark — each modality is asked ONLY for the binary
# type(s) it can physically detect, using ONLY its own z_i. Positives = that
# modality's channel(s); negatives = confident_single. BOTH populations are
# restricted to stars where the modality is PRESENT (else "has-<modality>"
# trivially separates pos from neg — the same shortcut that wrecks the gold eval).
# --------------------------------------------------------------------------- #
MODALITY_CHANNELS = {
    "kepler_lc": ["eclipsing"],            # photometric eclipses
    "tess_lc":   ["eclipsing"],
    "apogee":    ["sb1", "sb2"],           # radial-velocity (spectroscopic) binaries
    "lamost":    ["sb1", "sb2"],
    "galah":     ["sb1", "sb2"],
    "gaia":      ["astrometric", "wide"],  # astrometric wobble / resolved wide pairs
}


def run_matched_binarity(store, chan_pos, sid_to_row, cs_rows, gold_rows, aux_extra,
                         *, args, conformal_alphas, preds_dir, all_rows, device,
                         star_ids, pred_rows=None, dump=False):
    """One XGB per modality: positives = the binary channel(s) that modality
    physically detects, negatives = confident_single, BOTH present-restricted to
    that modality, features = that modality's z_i (+ shared aux condition).
    Headline ``matched_cs`` (vs confident_single); ``matched_gold`` emitted as a
    reference when enough present gold singles remain."""
    rng = np.random.RandomState(args.seed)
    cs_set = set(cs_rows.tolist()); gold_set = set(gold_rows.tolist())
    cs_all = cs_set - gold_set

    def _split(a, frac):
        p = rng.permutation(len(a)); k = max(1, int(round(len(a) * frac)))
        return a[p[k:]], a[p[:k]]

    for m, chans in MODALITY_CHANNELS.items():
        if m not in store.mods:
            continue
        present = store.mask[m].numpy().astype(bool)
        pres_rows = set(np.flatnonzero(present).tolist())
        pos_ids = set().union(*[chan_pos(c) for c in chans])
        pos_rows = np.array(sorted(r for s in pos_ids
                                   if (r := sid_to_row.get(int(s))) is not None
                                   and r in pres_rows), dtype=np.int64)
        cs_pool = np.array(sorted(cs_all & pres_rows), dtype=np.int64)
        gold_pool = np.array(sorted(gold_set & pres_rows), dtype=np.int64)
        chan_tag = "|".join(chans)
        if len(pos_rows) < 50 or len(cs_pool) < 50:
            print(f"  [skip uni_{m:10}|{chan_tag}] too few present "
                  f"(pos={len(pos_rows)} cs_neg={len(cs_pool)})")
            continue

        train_pos, test_pos = _split(pos_rows, args.test_fraction)
        cs_train_pool, cs_test_pool = _split(cs_pool, args.test_fraction)
        n_tr_neg = min(len(cs_train_pool), args.neg_ratio * len(train_pos), args.max_train_neg)
        train_neg = cs_train_pool[rng.permutation(len(cs_train_pool))[:n_tr_neg]]
        tn_cs = cs_test_pool[rng.permutation(len(cs_test_pool))[:min(len(cs_test_pool), args.max_test_neg)]]
        gr = gold_pool

        y = np.zeros(len(star_ids), dtype=np.float32); y[pos_rows] = 1.0
        tr_idx = np.concatenate([train_pos, train_neg])
        cperm = rng.permutation(len(tr_idx)); n_cal = max(50, int(round(len(tr_idx) * args.cal_fraction)))
        cal = tr_idx[cperm[:n_cal]]; fit = tr_idx[cperm[n_cal:]]

        X = _modality_feature(store, m, aux_extra)
        n_tp, n_cs, n_gr = len(test_pos), len(tn_cs), len(gr)
        te_both = np.concatenate([test_pos, tn_cs, gr]).astype(np.int64)
        ycal = y[cal].astype(np.int32)
        pc, pt, info = fit_xgb_cls(X, y, fit, cal, te_both, max_depth=args.xgb_depth,
            n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
            early_stopping_rounds=50, seed=args.seed, device=device)
        info = dict(info, modality=m, channels=chan_tag,
                    present_frac=round(float(present.mean()), 4),
                    n_feat=int(X.shape[1]), n_pos_total=int(len(pos_rows)))

        cs_local = np.arange(0, n_tp + n_cs)
        gold_local = np.concatenate([np.arange(0, n_tp),
                                     np.arange(n_tp + n_cs, n_tp + n_cs + n_gr)])
        yte_cs = np.concatenate([np.ones(n_tp), np.zeros(n_cs)]).astype(np.int32)
        yte_gold = np.concatenate([np.ones(n_tp), np.zeros(n_gr)]).astype(np.int32)
        evals = [("matched_cs", cs_local, yte_cs)]
        if n_gr >= 20:
            evals.append(("matched_gold", gold_local, yte_gold))
        for label, local, yte in evals:
            r = score_row(label, f"uni_{m}", "z_i", pc, ycal, pt[local], yte,
                          int((yte == 1).sum()), int((yte == 0).sum()), dict(info),
                          conformal_alphas, preds_dir, te=te_both[local], star_ids=star_ids,
                          pred_rows=pred_rows, dump=dump)
            r["eval_pop"] = f"{m}:{'cs' if label == 'matched_cs' else 'gold'}"
            all_rows.append(r)
            print(f"  [uni_{m:10}|{chan_tag:16}|{label:12}] ROC={r['roc_auc']:.3f} "
                  f"PR={r['pr_auc']:.3f} n_pos={int((yte == 1).sum())} "
                  f"n_neg={int((yte == 0).sum())} present={present.mean():.2f}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="defaults to <run-dir>/binarity_raw_tokens.npz — SHARED with "
                         "binarity_finetune (same superset of stars), so a cache built "
                         "by either tool is reused")
    ap.add_argument("--fallback-root", default="multimodal_alignment/cache_fallback_relaxed")
    ap.add_argument("--arms", default=",".join(ALL_ARMS),
                    help="comma list from " + ",".join(ALL_ARMS))
    ap.add_argument("--channels", default=",".join(PHYS_CLASSES),
                    help="physical channels OR'd into the unified positive label")
    ap.add_argument("--capacity-sweep", action="store_true",
                    help="sweep the 8 CAPACITY_SWEEP heads for frozen_tx/unfrozen_tx")
    ap.add_argument("--neg-ratio", type=int, default=10,
                    help="max #train-negatives per #train-positive")
    ap.add_argument("--max-train-neg", dest="max_train_neg", type=int, default=60000,
                    help="absolute cap on #train negatives (keeps tx fits tractable)")
    ap.add_argument("--max-test-neg", dest="max_test_neg", type=int, default=20000,
                    help="cap on #held-out confident_single test negatives (ROC is "
                         "imbalance-robust; this just bounds eval cost)")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--cal-fraction", type=float, default=0.15)
    ap.add_argument("--unimodal", action="store_true",
                    help="UNIMODAL benchmark: ignore --arms and instead run one XGB "
                         "per single modality (+ an aux-only baseline), each seeing "
                         "ONLY that modality's z_i plus the shared aux condition. "
                         "Reads each modality's marginal binary/single signal.")
    ap.add_argument("--matched-channels", dest="matched_channels", action="store_true",
                    help="MATCHED-CHANNEL benchmark: per modality predict ONLY the "
                         "binary type(s) it physically detects (kepler/tess->eclipsing, "
                         "apogee/lamost/galah->sb1|sb2, gaia->astrometric|wide) from "
                         "that modality's z_i. Pos + neg are present-restricted to the "
                         "modality (avoids the has-<modality> shortcut).")
    ap.add_argument("--gaia-aux", action="store_true",
                    help="append gaia_aux features. NOTE: includes RUWE-derived columns; "
                         "astrometric/wide positives are RUWE-defined, so this can make "
                         "those positives partly circular. OFF by default for the unified "
                         "task (pure encoder).")
    ap.add_argument("--kinematics-aux", action="store_true")
    # tx head
    ap.add_argument("--d-model", dest="d_model", type=int, default=256)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-head", dest="lr_head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=512)
    ap.add_argument("--max-epochs", dest="max_epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    # xgb
    ap.add_argument("--xgb-depth", type=int, default=6)
    ap.add_argument("--xgb-n-estimators", type=int, default=2000)
    ap.add_argument("--xgb-lr", type=float, default=0.03)
    # io
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    FD.add_flex_args(ap)
    ap.add_argument("--signature-balance", dest="signature_balance",
                    action="store_true",
                    help="reweight zi_xgb fit rows so P(binary | modality "
                         "signature) is constant (= --sigbal-target) within every "
                         "presence signature, killing the survey-footprint "
                         "shortcut (presence-leak audit 2026-07-14: bits alone "
                         "ROC 0.859). Signatures with a single class or fewer "
                         "than --sigbal-min-n rows are dropped from the fit. "
                         "Signatures are read off the zero-blocks, so flex-"
                         "augmented copies are balanced by their EFFECTIVE "
                         "post-dropout signature.")
    ap.add_argument("--sigbal-target", type=float, default=0.5)
    ap.add_argument("--sigbal-cap", type=float, default=30.0,
                    help="per-row weight clip range [1/cap, cap]")
    ap.add_argument("--sigbal-min-n", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--token-mode", default="both",
                    choices=["both", "shared_mean"],
                    help="which alignment streams reach the head. 'both' (default) "
                         "= per-modality (shared 64, residual 192) tokens, the "
                         "published config. 'shared_mean' = ONE token, the "
                         "modality-mean shared vector (64 d) that L_smooth is "
                         "actually computed on. See the AgeTransformer docstring; "
                         "shared_mean arms are only comparable ACROSS encoders.")
    ap.add_argument("--dump-predictions", dest="dump_predictions", action="store_true",
                    help="write per-star dashboard CSVs (one per xgb arm, both evals "
                         "stacked) with standard stellar params joined")
    ap.add_argument("--save-head", dest="save_head", action="store_true",
                    help="persist the fitted zi_xgb booster + calibration fold "
                         "to <out-dir>/head_zi_xgb/ for catalog load-and-predict")
    args = ap.parse_args()
    # Set once, printed, and reflected in the out-dir below so a shared_mean run
    # can never be mistaken for a published 'both' run.
    _AT.TOKEN_MODE = args.token_mode
    print(f"[token-mode] {args.token_mode}"
          + ("" if args.token_mode == "both"
             else "  -- shared stream ONLY (modality-mean, 64 d); "
                  "NOT capacity-matched to 'both'"))
    arms = [a for a in args.arms.split(",") if a]
    channels = [c for c in args.channels.split(",") if c]
    conformal_alphas = DEFAULT_CONFORMAL_ALPHAS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = json.load(open(args.run_dir / "config.json"))
    # --- label/membership construction ---------------------------------------
    ds = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"), fallback_root=args.fallback_root)
    all_kids = np.array(ds.kids, dtype=np.int64)
    aligned_set = set(int(k) for k in all_kids)
    cs_ids = _load_confident_single_ids() & aligned_set
    gold_ids = _load_gold_single_ids() & aligned_set
    merged = {e["name"]: np.asarray(e["y"], dtype=np.float64)
              for e in load_binarity_merged(all_kids)}

    # unified positive = OR over the requested channels, NO modality gating
    def chan_pos(cl):
        col = merged.get(f"phys_{cl}", np.full(len(all_kids), np.nan))
        return {int(all_kids[i]) for i in np.flatnonzero(col == 1.0)}
    per_chan = {cl: chan_pos(cl) for cl in channels}
    pos_union = set().union(*per_chan.values()) if per_chan else set()
    print("[unified] per-channel positives (aligned): " +
          ", ".join(f"{cl}={len(per_chan[cl]):,}" for cl in channels))
    print(f"[unified] UNION positives={len(pos_union):,}  cs={len(cs_ids):,}  "
          f"gold={len(gold_ids):,}")

    # raw cache must always cover the SAME superset binarity_finetune builds, so
    # the on-disk cache is interchangeable between the two tools.
    pos_all = set().union(*[chan_pos(cl) for cl in PHYS_CLASSES])
    nss_aligned = set(load_nss_hard().keys()) & aligned_set
    needed = pos_all | cs_ids | gold_ids | nss_aligned
    del ds

    raw_cache = args.raw_cache or (args.run_dir / "binarity_raw_tokens.npz")
    raw = extract_raw_binarity(args.run_dir, args.checkpoint, raw_cache, needed,
                               args.extract_batch_size, args.num_workers, args.fallback_root)
    store = RawStore(raw, device)
    star_ids = store.star_ids
    sid_to_row = {int(s): i for i, s in enumerate(star_ids)}

    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    mod_dims_t = {m: int(d) for m, d in zip(store.mods, [dataset_dims[m] for m in store.mods])}

    # --- optional eval-time aux ----------------------------------------------
    aux_extra = None; aux_names = []
    if args.gaia_aux:
        gx = load_gaia_aux(star_ids, cfg["master_path"])
        aux_extra = gx["X"].astype(np.float32); aux_names += list(gx["feature_names"])
    if args.kinematics_aux:
        kx = load_kinematics_aux(star_ids)
        aux_extra = kx["X"].astype(np.float32) if aux_extra is None else \
            np.concatenate([aux_extra, kx["X"].astype(np.float32)], axis=1)
        aux_names += list(kx["feature_names"])
    if aux_extra is not None:
        print(f"[unified] eval-aux dim={aux_extra.shape[1]} ({len(aux_names)} names)")

    _multimodal = not (args.unimodal or args.matched_channels)
    X_zi = zi_flat(store, aux_extra) if ("zi_xgb" in arms and _multimodal) else None
    X_fr = (frozen_flat(store, module, device, aux_extra)
            if ("frozen_xgb" in arms and _multimodal) else None)
    if X_zi is not None: print(f"[unified] X_zi {X_zi.shape}")
    if X_fr is not None: print(f"[unified] X_frozen {X_fr.shape}")

    # --- rows + stratified splits --------------------------------------------
    pos_rows = np.array(sorted(sid_to_row[s] for s in pos_union if s in sid_to_row),
                        dtype=np.int64)
    gold_rows = np.array(sorted(sid_to_row[s] for s in gold_ids if s in sid_to_row),
                         dtype=np.int64)
    cs_rows = np.array(sorted(sid_to_row[s] for s in cs_ids if s in sid_to_row),
                       dtype=np.int64)
    # gold singles are held out of training entirely (and excluded from the cs
    # train/test pool so they never double-count as a confident_single negative).
    cs_pool = np.array(sorted(set(cs_rows.tolist()) - set(gold_rows.tolist())), dtype=np.int64)
    rng = np.random.RandomState(args.seed)

    def _split(a, frac):
        p = rng.permutation(len(a)); k = max(1, int(round(len(a) * frac)))
        return a[p[k:]], a[p[:k]]                              # (train, test)

    train_pos, tp = _split(pos_rows, args.test_fraction)
    cs_train_pool, cs_test_pool = _split(cs_pool, args.test_fraction)
    # train negatives: capped subsample of the confident_single train pool
    n_tr_neg = min(len(cs_train_pool), args.neg_ratio * len(train_pos), args.max_train_neg)
    train_neg = cs_train_pool[rng.permutation(len(cs_train_pool))[:n_tr_neg]]
    # held-out confident_single test negatives (capped, ROC is imbalance-robust)
    n_te_neg = min(len(cs_test_pool), args.max_test_neg)
    tn_cs = cs_test_pool[rng.permutation(len(cs_test_pool))[:n_te_neg]]

    y = np.zeros(len(star_ids), dtype=np.float32); y[pos_rows] = 1.0   # label every positive
    tr_idx = np.concatenate([train_pos, train_neg])
    cperm = rng.permutation(len(tr_idx)); n_cal = max(50, int(round(len(tr_idx) * args.cal_fraction)))
    cal = tr_idx[cperm[:n_cal]]; fit = tr_idx[cperm[n_cal:]]

    print(f"\n===== unified binary/single =====")
    print(f"  positives : train {len(train_pos):,} / test {len(tp):,}  (union of {channels})")
    print(f"  negatives : train_neg {len(train_neg):,} (cs)  | test: cs {len(tn_cs):,} + gold {len(gold_rows):,}")
    print(f"  fit={len(fit):,} cal={len(cal):,}\n")

    _suffix = ("_matched" if args.matched_channels else
               "_unimodal" if args.unimodal else "")
    out_dir = args.out_dir or (args.run_dir / f"binarity_unified{_suffix}")
    if args.token_mode != "both":
        out_dir = out_dir.with_name(out_dir.name + "_sharedmean")
        print(f"[token-mode] out-dir tagged -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "predictions"; preds_dir.mkdir(exist_ok=True)
    tx_caps = ([dict(c, n_heads=SWEEP_N_HEADS) for c in CAPACITY_SWEEP] if args.capacity_sweep
               else [dict(d_model=args.d_model, n_layers=args.n_layers, ffn=args.ffn,
                          n_heads=SWEEP_N_HEADS)])

    all_rows = []
    pred_rows = [] if args.dump_predictions else None
    if args.matched_channels:
        # one XGB per modality, each predicting only its own binary channel(s)
        run_matched_binarity(store, chan_pos, sid_to_row, cs_rows, gold_rows,
                             aux_extra, args=args, conformal_alphas=conformal_alphas,
                             preds_dir=preds_dir, all_rows=all_rows, device=device,
                             star_ids=star_ids, pred_rows=pred_rows, dump=args.dump_predictions)
    elif args.unimodal:
        # one XGB per modality (+ aux-only baseline), shared aux condition
        run_unimodal_binarity(store, y, fit, cal, tp=tp, tn_cs=tn_cs, gr=gold_rows,
                              mods=[None] + list(store.mods), aux_extra=aux_extra,
                              args=args, conformal_alphas=conformal_alphas,
                              preds_dir=preds_dir, all_rows=all_rows, device=device,
                              star_ids=star_ids, pred_rows=pred_rows, dump=args.dump_predictions)
    else:
        run_arms_unified(store, module, X_zi, X_fr, y, fit, cal, tp=tp, tn_cs=tn_cs,
                         gr=gold_rows, arms=arms, tx_caps=tx_caps, mod_dims_t=mod_dims_t,
                         args=args, conformal_alphas=conformal_alphas, preds_dir=preds_dir,
                         all_rows=all_rows, device=device, star_ids=star_ids,
                         pred_rows=pred_rows, dump=args.dump_predictions)

    # --- per-star dashboard CSVs (one per xgb arm, both evals stacked) --------
    if pred_rows:
        pdf = _join_phys(pd.DataFrame(pred_rows), cfg["master_path"])
        for arm in sorted(set(pdf["arm"])):
            sub = pdf[pdf["arm"] == arm].reset_index(drop=True)
            p = preds_dir / f"predictions_{arm}.csv"
            sub.to_csv(p, index=False)
            print(f"[dump] {len(sub)} rows x {sub.shape[1]} cols -> {p}")
        # consolidated stacked CSV (every arm) — convenient single load for the
        # dashboard; filter/group by `arm` to compare modalities vs the multimodal run.
        p_all = preds_dir / "predictions_all.csv"
        pdf.to_csv(p_all, index=False)
        print(f"[dump] {len(pdf)} rows x {pdf.shape[1]} cols (all {pdf['arm'].nunique()} arms) -> {p_all}")

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "binarity_unified_summary.csv", index=False)
    summary = {"run_dir": str(args.run_dir), "checkpoint": args.checkpoint,
               "arms": arms, "channels": channels, "capacity_sweep": args.capacity_sweep,
               "gaia_aux": args.gaia_aux, "kinematics_aux": args.kinematics_aux,
               "n_pos_union": int(len(pos_rows)), "neg_ratio": args.neg_ratio,
               "conformal_alphas": list(conformal_alphas), "rows": all_rows}
    (out_dir / "binarity_unified_summary.json").write_text(
        json.dumps(summary, indent=2, default=float))

    extra = [c for c in ("modality", "channels", "present_frac") if c in df.columns]
    for pop in df["label"].unique():
        cols = ["arm"] + extra + ["roc_auc", "pr_auc", "precision", "recall", "ece_raw"]
        sub = df[df.label == pop][[c for c in cols if c in df.columns]]
        if len(sub):
            print(f"\n===== {pop} arm comparison (ROC | PR | prec | rec | ECE) =====")
            print(sub.sort_values("roc_auc", ascending=False).round(3).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")


if __name__ == "__main__":
    main()
