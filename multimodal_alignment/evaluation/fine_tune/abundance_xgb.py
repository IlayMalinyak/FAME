"""Cross-modal ABUNDANCE prediction via modality dropout (plan WS2).

The two high-resolution spectroscopic surveys (APOGEE, GALAH) resolve individual
elements that LAMOST (R~1800) and the light curves physically cannot. This tool
tests whether the alignment can predict those abundances for stars that LACK the
survey that measured them — the exact analog of the activity (logR'HK ↔ LAMOST)
experiment, dropping the abundance-bearing survey instead of LAMOST.

For each (element, source-survey) target we report, per arm:
  * R2_full  — recovery WITH the source survey present (ceiling; that survey's
               residual carries the element directly).
  * R2_drop  — recovery with the source survey REMOVED at inference (the SAME
               trained model, source modality masked out) → the genuinely
               cross-modal number. gap = R2_full − R2_drop = the survey-unique
               fraction that no other modality can supply.

The transformer arms train WITH token-level modality dropout on the source survey
(``--modality-dropout-p``) so the model learns the cross-modal fallback, then are
scored a second time with the source dropped for every test star (test_drop_p=1.0).

For elements measured by BOTH surveys (Mg/Al/Si/Mn), the drop eval removes only the
labelling survey, so the OTHER high-res survey (when present) stays — a direct
cross-survey transfer test.

Reuses the activity pipeline's generic engine (fit_xgb_q, train_tx_activity,
zi_flat, modality_flat) verbatim — those helpers carry no activity-specific logic.

    python -m multimodal_alignment.evaluation.fine_tune.abundance_xgb \
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
        --arms xgb,frozen_tx --modality-dropout-p 0.5 --split full --dump-predictions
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
from multimodal_alignment.evaluation.evaluate_alignment import _build_module_from_checkpoint
from multimodal_alignment.evaluation.fine_tune.datasets import atomic_savez, load_abundance
from multimodal_alignment.evaluation.fine_tune.age_transformer import RawStore
from multimodal_alignment.evaluation.fine_tune.age_xgb import build_features
from multimodal_alignment.evaluation.fine_tune import runner as R
# Generic engine, imported straight from the activity tool (no activity-specifics):
from multimodal_alignment.evaluation.fine_tune.activity_xgb import (
    fit_xgb_q, train_tx_activity, zi_flat, modality_flat,
)

ARMS = ["xgb", "zi_xgb", "frozen_tx", "unfrozen_tx"]

# (parquet column, source-survey modality). Drop the source at eval → R2_drop.
ELEMENTS = [
    ("MG_FE_apogee", "apogee"), ("MG_FE_galah", "galah"),
    ("AL_FE_apogee", "apogee"), ("AL_FE_galah", "galah"),
    ("SI_FE_apogee", "apogee"), ("SI_FE_galah", "galah"),
    ("MN_FE_apogee", "apogee"), ("MN_FE_galah", "galah"),
    ("C_FE_apogee", "apogee"), ("N_FE_apogee", "apogee"),
    ("CE_FE_apogee", "apogee"), ("ALPHA_M_apogee", "apogee"),
    ("Y_FE_galah", "galah"), ("BA_FE_galah", "galah"), ("EU_FE_galah", "galah"),
]


# --------------------------------------------------------------------------- #
# raw per-modality token extraction, restricted to ABUNDANCE-labelled stars
# (any element). Mirrors activity_xgb.extract_raw_activity.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_raw_abundance(run_dir: Path, checkpoint: str, cache: Path,
                          batch_size: int, num_workers: int, elements):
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
    # union of labelled stars across all requested elements
    lab = np.zeros(len(all_kids), dtype=bool)
    for col, _ in elements:
        lab |= np.isfinite(load_abundance(all_kids, col)["y"])
    idx = np.flatnonzero(lab).tolist()
    print(f"[raw] {len(idx):,} abundance-labelled stars (of {len(all_kids):,})")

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


def _r2(yt, yp):
    ss = ((yt - yp) ** 2).sum(); tot = ((yt - yt.mean()) ** 2).sum()
    return float(1 - ss / tot) if tot > 0 else float("nan")


def score_abund(arm, element, survey, yt, yp, q_cqr, evol, present, *, drop=False):
    """Regression metrics + dwarf/giant + per-surviving-modality stratification.

    ``present`` = dict{modality: bool[n_test]} for the recovery-source breakdown on
    the drop eval (which surviving modality carries the recovered abundance)."""
    from scipy.stats import spearmanr
    bias = yp - yt
    lo, hi = q_cqr[:, 0], q_cqr[:, 4]
    res = {"arm": arm, "element": element, "survey": survey, "drop": bool(drop),
           "n_test": int(len(yt)), "R2": _r2(yt, yp), "MAE": float(np.abs(bias).mean()),
           "bias": float(bias.mean()), "rmse": float(np.sqrt((bias ** 2).mean())),
           "spearman": float(spearmanr(yt, yp).correlation),
           "cov95": float(((yt >= lo) & (yt <= hi)).mean())}
    buckets = []
    for cls in ("dwarf", "giant"):
        m = (np.asarray(evol, dtype=object) == cls)
        if m.sum() >= 20:
            buckets.append({"element": element, "survey": survey, "drop": bool(drop),
                            "bucket": "evol", "key": cls, "n": int(m.sum()),
                            "R2": _r2(yt[m], yp[m]), "bias": float((yp[m] - yt[m]).mean())})
    if drop and present is not None:
        # stratify the DROP eval by which surviving modality the star has
        for mod, pm in present.items():
            for key, mm in [(f"has_{mod}", pm), (f"no_{mod}", ~pm)]:
                if mm.sum() >= 30:
                    buckets.append({"element": element, "survey": survey, "drop": True,
                                    "bucket": "surviving_modality", "key": key,
                                    "n": int(mm.sum()), "R2": _r2(yt[mm], yp[mm]),
                                    "bias": float((yp[mm] - yt[mm]).mean())})
    return res, pd.DataFrame(buckets)


def run_split(X, Zi, store, module, run_dir, split, args, out_dir, device):
    cfg = json.load(open(run_dir / "config.json"))
    star_ids = store.star_ids
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res, all_buckets = [], []

    elements = [(c, s) for (c, s) in ELEMENTS
                if (args.elements is None or c in args.elements)]

    for col, survey in elements:
        ab = load_abundance(star_ids, col)
        y = np.asarray(ab["y"], dtype=float)
        evol = np.asarray(ab["meta"]["evol_class"], dtype=object)
        eligible = np.flatnonzero(np.isfinite(y))
        if len(eligible) < args.min_n:
            print(f"[skip] {col}: only {len(eligible)} labelled (< {args.min_n})")
            continue
        if split == "clean":
            tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
        else:
            tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
        w = np.ones(len(tr), np.float32)
        yt = y[te]
        present = {m: store.mask[m].cpu().numpy()[te].astype(bool) for m in store.mods}
        print(f"\n===== {col} (drop {survey}) [{split}] "
              f"n={len(eligible):,} tr/cal/te={len(tr)}/{len(cal)}/{len(te)} =====")

        for arm in args.arms:
            if arm in ("xgb", "zi_xgb"):
                M = X if arm == "xgb" else Zi
                yp, q_cqr, info = fit_xgb_q(
                    M, y, tr, cal, te, sample_weight=w, max_depth=args.max_depth,
                    n_estimators=args.n_estimators, learning_rate=args.learning_rate,
                    subsample=args.subsample, colsample=args.colsample,
                    min_child_weight=args.min_child_weight, reg_lambda=args.reg_lambda,
                    early_stopping_rounds=args.early_stopping_rounds, val_frac=0.1,
                    seed=42, device=device)
                res, bk = score_abund(arm, col, survey, yt, yp, q_cqr, evol[te], None)
                res.update(split=split)
                all_res.append(res); all_buckets.append(bk)
                print(f"  [{arm}] R2_full={res['R2']:.3f} (no drop mechanism)")
            else:  # frozen_tx / unfrozen_tx — train + eval WITH source-survey drop
                yp, q_cqr, info = train_tx_activity(
                    store, module, y, tr, cal, te,
                    freeze_backbone=(arm == "frozen_tx"), w_tr=w,
                    drop_mod=survey, drop_p=args.modality_dropout_p,
                    d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                    ffn=args.ffn, dropout=args.dropout, lr_head=args.lr_head,
                    lr_backbone=args.lr_backbone, weight_decay=args.weight_decay,
                    batch_size=args.batch_size, max_epochs=args.max_epochs,
                    patience=args.patience, val_frac=0.1, seed=42, device=device,
                    test_drop_mod=survey, test_drop_p=1.0)
                res, bk = score_abund(arm, col, survey, yt, yp, q_cqr, evol[te], None)
                res.update(split=split, mdrop_p=args.modality_dropout_p)
                all_res.append(res); all_buckets.append(bk)
                line = f"  [{arm}] R2_full={res['R2']:.3f}"
                if "yp_drop" in info:
                    yp_d = info["yp_drop"]; q_d = info["q_cqr_drop"]
                    res_d, bk_d = score_abund(arm, col, survey, yt, yp_d, q_d, evol[te],
                                              present, drop=True)
                    res_d.update(split=split, mdrop_p=args.modality_dropout_p)
                    all_res.append(res_d); all_buckets.append(bk_d)
                    line += f"  R2_drop={res_d['R2']:.3f}  gap={res['R2']-res_d['R2']:+.3f}"
                    if args.dump_predictions:
                        pd.DataFrame({
                            "gaia_source_id": star_ids[te], "element": col, "survey": survey,
                            "arm": arm, "true": yt, "pred_full": yp, "pred_drop": yp_d,
                            "evol_class": evol[te],
                            **{f"has_{m}": present[m].astype(int) for m in store.mods},
                        }).to_csv(out_dir / f"pred__{split}__{arm}__{col}.csv", index=False)
                print(line)

    res_df = pd.DataFrame(all_res)
    bk_df = pd.concat(all_buckets, ignore_index=True) if all_buckets else pd.DataFrame()
    res_df.to_csv(out_dir / f"summary__{split}.csv", index=False)
    bk_df.to_csv(out_dir / f"bias_buckets__{split}.csv", index=False)
    print(f"\n=== {split} summary (R2_full vs R2_drop) ===")
    piv = res_df[res_df.arm.str.endswith("_tx")] if "arm" in res_df else res_df
    print(res_df.round(3).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")
    return all_res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None)
    ap.add_argument("--split", default="full", choices=["clean", "full", "both"])
    ap.add_argument("--arms", default="xgb,frozen_tx")
    ap.add_argument("--elements", default=None,
                    help="comma list of parquet columns to restrict to (default all)")
    ap.add_argument("--min-n", type=int, default=2000)
    # token-level modality dropout on the SOURCE survey (tx arms)
    ap.add_argument("--modality-dropout-p", dest="modality_dropout_p", type=float, default=0.5)
    # xgb capacity
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--n-estimators", dest="n_estimators", type=int, default=2000)
    ap.add_argument("--learning-rate", dest="learning_rate", type=float, default=0.03)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample", type=float, default=0.8)
    ap.add_argument("--min-child-weight", dest="min_child_weight", type=float, default=5.0)
    ap.add_argument("--reg-lambda", dest="reg_lambda", type=float, default=1.0)
    ap.add_argument("--early-stopping-rounds", dest="early_stopping_rounds", type=int, default=50)
    # transformer head + optim
    ap.add_argument("--d-model", dest="d_model", type=int, default=256)
    ap.add_argument("--n-heads", dest="n_heads", type=int, default=8)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-head", dest="lr_head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=512)
    ap.add_argument("--max-epochs", dest="max_epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dump-predictions", action="store_true")
    args = ap.parse_args()
    args.arms = [a for a in args.arms.split(",") if a]
    bad = [a for a in args.arms if a not in ARMS]
    if bad:
        ap.error(f"unknown arm(s) {bad}; choose from {ARMS}")
    if args.elements:
        args.elements = set(c for c in args.elements.split(",") if c)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    raw_cache = args.raw_cache or (args.run_dir / "abundance_raw_tokens.npz")
    raw = extract_raw_abundance(args.run_dir, args.checkpoint, raw_cache,
                                args.extract_batch_size, args.num_workers, ELEMENTS)
    store = RawStore(raw, device)
    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    print(f"module {module.num_parameters():,} params | arms={args.arms}")

    X = (build_features(store, module, device)
         if "xgb" in args.arms else None)
    Zi = zi_flat(store) if "zi_xgb" in args.arms else None
    out_dir = args.out_dir or (args.run_dir / "abundance_xgb")
    for sp in (["clean", "full"] if args.split == "both" else [args.split]):
        run_split(X, Zi, store, module, args.run_dir, sp, args, out_dir, device)


if __name__ == "__main__":
    main()
