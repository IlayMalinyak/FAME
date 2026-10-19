"""Adopt pre-computed MultiDESA Kepler activity-v2 inference artifacts.

The 2026-05-12-14-24 inference job already ran the full 193k-star encode
under the v2 config (configs/kepler_activity_v2_inference.yaml) and wrote
its outputs in MultiDESA's native layout:

    logs/kepler/2026-05-12-14-24/
        kepler_..._activity_v2_infer_..._full_features.npy   # (193952, 768)
        kepler_..._activity_v2_infer_..._full_preds.csv      # 193952 rows × 118 cols

Re-running the encode (~6-12h on 1 B200) only to repackage the outputs
is wasteful. This script adapts those artifacts into the MultiLLM
EncoderCache layout (features.npy / ids.parquet / predictions.npy /
targets.npy / metadata.json) at the cache slot derived from the
checkpoint hash — exactly the slot a fresh encode_modality run would
have written to.

Usage:
    PYTHONPATH=/home/users/ilay.kamai/work/MultiLLM \\
        python scripts/adopt_kepler_activity_v2_features.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.encoder_cache import EncoderCache, checkpoint_hash

SRC_ROOT = Path("/home/users/ilay.kamai/work/MultiDESA/logs/kepler/2026-05-12-14-24")
FEATURES_NPY = SRC_ROOT / "kepler_dualformer_dualvar_no_cov_activity_v2_infer_DoubleInputRegressor_full_features.npy"
PREDS_CSV = SRC_ROOT / "kepler_dualformer_dualvar_no_cov_activity_v2_infer_DoubleInputRegressor_full_preds.csv"
CKPT = SRC_ROOT / "kepler_dualformer_dualvar_no_cov_activity_v2_DoubleInputRegressor_best.pth"

CACHE_ROOT = Path("/home/users/ilay.kamai/work/MultiLLM/data/encoder_cache")
CACHE_MODALITY = "kepler_activity_v2"

PREDICTION_LABELS = ["Prot", "logg", "kmag_abs"]
QUANTILES = [0.100, 0.250, 0.500, 0.750, 0.900]


def main() -> int:
    print(f"[adopt] reading features: {FEATURES_NPY}")
    feats = np.load(FEATURES_NPY)
    print(f"  shape={feats.shape}  dtype={feats.dtype}")

    print(f"[adopt] reading preds csv: {PREDS_CSV}")
    preds_df = pd.read_csv(PREDS_CSV, low_memory=False)
    print(f"  rows={len(preds_df)}  cols={preds_df.shape[1]}")

    assert len(preds_df) == len(feats), (
        f"row mismatch: features={len(feats)} vs preds={len(preds_df)}"
    )

    # 1 KID is duplicated; keep the first occurrence and align features.
    dup_mask = preds_df["KID"].duplicated(keep="first")
    n_dups = int(dup_mask.sum())
    if n_dups:
        print(f"[adopt] dropping {n_dups} duplicate KID row(s)")
        keep_mask = ~dup_mask.to_numpy()
        feats = feats[keep_mask]
        preds_df = preds_df.loc[keep_mask].reset_index(drop=True)

    n = len(preds_df)
    print(f"[adopt] after dedup: {n} stars")

    # Build predictions tensor [N, output_dim=3, num_quantiles=5].
    pred_arr = np.full((n, len(PREDICTION_LABELS), len(QUANTILES)),
                       np.nan, dtype=np.float32)
    for li, label in enumerate(PREDICTION_LABELS):
        for qi, q in enumerate(QUANTILES):
            col = f"pred_{label}_q{q:.3f}"
            if col not in preds_df.columns:
                raise KeyError(f"missing prediction column: {col}")
            pred_arr[:, li, qi] = preds_df[col].astype(np.float32).to_numpy()

    # Targets [N, 3].
    tgt_arr = np.full((n, len(PREDICTION_LABELS)), np.nan, dtype=np.float32)
    for li, label in enumerate(PREDICTION_LABELS):
        col = f"target_{label}"
        if col not in preds_df.columns:
            raise KeyError(f"missing target column: {col}")
        tgt_arr[:, li] = preds_df[col].astype(np.float32).to_numpy()

    # IDs parquet — include KID at minimum. Other physical IDs aren't in
    # the preds CSV so the cache leaves them out (consumers can re-merge
    # from master_crossmatch by KID).
    ids_df = pd.DataFrame({"KID": preds_df["KID"].astype(np.int64).to_numpy()})
    print(f"[adopt] ids: {len(ids_df)} rows, {list(ids_df.columns)}")

    h = checkpoint_hash(str(CKPT))
    print(f"[adopt] checkpoint hash: {h}  (slot: {CACHE_MODALITY}_{h})")

    cache = EncoderCache(str(CACHE_ROOT), CACHE_MODALITY, str(CKPT))
    cache.save(
        feats.astype(np.float32), ids_df,
        extra_metadata={
            "model_class": "DoubleInputRegressor+DualFormerSimSiam",
            "config_path": "configs/kepler_activity_v2_inference.yaml",
            "checkpoint_path": str(CKPT),
            "source": ("adopted from MultiDESA inference outputs at "
                       "logs/kepler/2026-05-12-14-24/"),
            "prediction_labels": PREDICTION_LABELS,
            # Mirrored as `labels` for plot_encoder_features which reads
            # that key. Canonical kepler cache uses `labels`; keep both
            # so downstream tools find what they expect.
            "labels": PREDICTION_LABELS,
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
    # cache.save writes features + ids + metadata. predictions/targets are
    # written separately, mirroring encode_modality's behavior.
    cache_path = cache.path
    np.save(cache_path / "predictions.npy", pred_arr)
    np.save(cache_path / "targets.npy", tgt_arr)
    print(f"[adopt] wrote predictions {pred_arr.shape} and targets {tgt_arr.shape}")
    print(f"[adopt] cache dir: {cache_path}")

    # Sanity print
    print("\n[verify]")
    print(f"  feature norm mean={np.linalg.norm(feats, axis=1).mean():.3f}")
    for li, label in enumerate(PREDICTION_LABELS):
        valid = ~np.isnan(tgt_arr[:, li])
        n_valid = int(valid.sum())
        if n_valid:
            r = np.corrcoef(pred_arr[valid, li, 2], tgt_arr[valid, li])[0, 1]
            print(f"  {label}: target-valid={n_valid:,}  "
                  f"corr(q0.5, target)={r:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
