"""Adopt MultiDESA Kepler inference artifacts into the MultiLLM encoder cache.

Argument-driven twin of `adopt_kepler_activity_v2_features.py`, whose paths,
checkpoint and modality string are module-level constants (lines 32-38) and so
require editing the file for every new encoder. The logic below is identical --
same dedup rule, same [N,3,5] prediction tensor, same metadata keys -- only the
inputs are parameterised.

Written 2026-07-22 for the new-labels Kepler retrain
(kepler_activity_v2_newprot), driven by
cluster/kepler_activity_v2_newprot_eval_cache.sbatch.

The cache slot is {modality}_{sha256(checkpoint)[:12]}, so a different
checkpoint can never overwrite an existing slot. Passing a distinct --modality
additionally keeps the slot name self-describing.

Usage:
    PYTHONPATH=/home/users/ilay.kamai/work/MultiLLM \\
        python scripts/adopt_kepler_features_generic.py \\
            --features .../..._full_features.npy \\
            --preds    .../..._full_preds.csv \\
            --checkpoint .../..._best.pth \\
            --modality kepler_activity_v2_newprot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.encoder_cache import EncoderCache, checkpoint_hash

DEFAULT_CACHE_ROOT = "/home/users/ilay.kamai/work/MultiLLM/data/encoder_cache"
PREDICTION_LABELS = ["Prot", "logg", "kmag_abs"]
QUANTILES = [0.100, 0.250, 0.500, 0.750, 0.900]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--modality", required=True,
                    help="cache modality string, e.g. kepler_activity_v2_newprot")
    ap.add_argument("--cache-root", type=Path, default=Path(DEFAULT_CACHE_ROOT))
    ap.add_argument("--config-path", default="configs/kepler_activity_v2_newprot_inference.yaml")
    ap.add_argument("--labels", default=",".join(PREDICTION_LABELS),
                    help="comma list; must match the training prediction_labels")
    ap.add_argument("--source-note", default="")
    ap.add_argument("--overwrite", action="store_true",
                    help="permit writing into a cache slot that already exists")
    args = ap.parse_args()

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]

    for p in (args.features, args.preds, args.checkpoint):
        if not p.exists():
            raise SystemExit(f"[adopt] missing input: {p}")

    h = checkpoint_hash(str(args.checkpoint))
    slot = args.cache_root / f"{args.modality}_{h}"
    print(f"[adopt] checkpoint hash: {h}")
    print(f"[adopt] cache slot     : {slot}")
    if slot.exists() and not args.overwrite:
        raise SystemExit(
            f"[adopt] REFUSING: {slot} already exists. This would overwrite an "
            f"existing encoder cache. Pass --overwrite only if that is intended."
        )

    print(f"[adopt] reading features: {args.features}")
    feats = np.load(args.features)
    print(f"  shape={feats.shape}  dtype={feats.dtype}")

    print(f"[adopt] reading preds csv: {args.preds}")
    preds_df = pd.read_csv(args.preds, low_memory=False)
    print(f"  rows={len(preds_df)}  cols={preds_df.shape[1]}")

    if len(preds_df) != len(feats):
        raise SystemExit(f"row mismatch: features={len(feats)} vs preds={len(preds_df)}")

    dup_mask = preds_df["KID"].duplicated(keep="first")
    n_dups = int(dup_mask.sum())
    if n_dups:
        print(f"[adopt] dropping {n_dups} duplicate KID row(s)")
        keep = ~dup_mask.to_numpy()
        feats, preds_df = feats[keep], preds_df.loc[keep].reset_index(drop=True)
    n = len(preds_df)
    print(f"[adopt] after dedup: {n} stars")

    pred_arr = np.full((n, len(labels), len(QUANTILES)), np.nan, dtype=np.float32)
    for li, label in enumerate(labels):
        for qi, q in enumerate(QUANTILES):
            col = f"pred_{label}_q{q:.3f}"
            if col not in preds_df.columns:
                raise KeyError(f"missing prediction column: {col}")
            pred_arr[:, li, qi] = preds_df[col].astype(np.float32).to_numpy()

    tgt_arr = np.full((n, len(labels)), np.nan, dtype=np.float32)
    for li, label in enumerate(labels):
        col = f"target_{label}"
        if col not in preds_df.columns:
            raise KeyError(f"missing target column: {col}")
        tgt_arr[:, li] = preds_df[col].astype(np.float32).to_numpy()

    ids_df = pd.DataFrame({"KID": preds_df["KID"].astype(np.int64).to_numpy()})
    print(f"[adopt] ids: {len(ids_df)} rows, {list(ids_df.columns)}")

    cache = EncoderCache(str(args.cache_root), args.modality, str(args.checkpoint))
    cache.save(
        feats.astype(np.float32), ids_df,
        extra_metadata={
            "model_class": "DoubleInputRegressor+DualFormerSimSiam",
            "config_path": args.config_path,
            "checkpoint_path": str(args.checkpoint),
            "source": args.source_note or f"MultiDESA inference outputs at {args.features.parent}",
            "prediction_labels": labels,
            # `labels` mirrored for plot_encoder_features, which reads that key.
            "labels": labels,
            "quantiles": QUANTILES,
            "feature_dim": int(feats.shape[1]),
            "seq_len": 21600,
            "use_activity_proxy": True,
            "use_meta": True,
            "meta_labels": ["Prot_ci_width"],
            "n_stars": int(n),
            "duplicates_dropped": n_dups,
        },
    )
    cache_path = cache.path
    np.save(cache_path / "predictions.npy", pred_arr)
    np.save(cache_path / "targets.npy", tgt_arr)
    print(f"[adopt] wrote predictions {pred_arr.shape} and targets {tgt_arr.shape}")
    print(f"[adopt] cache dir: {cache_path}")

    print("\n[verify]")
    print(f"  feature norm mean={np.linalg.norm(feats, axis=1).mean():.3f}")
    # Effective rank -- catches the weight-decay/LayerNorm collapse mode that
    # silently produced a rank-7 APOGEE cache (see memory/spectralvit_norm_collapse).
    fc = feats - feats.mean(0, keepdims=True)
    ev = np.linalg.svd(fc, compute_uv=False) ** 2
    ev = ev[ev > 0] / ev.sum()
    print(f"  participation ratio={float(np.exp(-(ev * np.log(ev)).sum())):.1f} "
          f"of {feats.shape[1]} dims")
    for li, label in enumerate(labels):
        valid = ~np.isnan(tgt_arr[:, li])
        if valid.sum():
            r = np.corrcoef(pred_arr[valid, li, 2], tgt_arr[valid, li])[0, 1]
            print(f"  {label}: target-valid={int(valid.sum()):,}  corr(q0.5, target)={r:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
