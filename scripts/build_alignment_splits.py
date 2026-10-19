"""
Build stratified train/val/test splits for the full-multimodal alignment.

Splits the aligned star set (>=2 modalities with cached features) by
`gaia_source_id`, **stratified by modality-combination** so every modality
pair is proportionally represented in each fold. 70/15/15, seeded.

Also smoke-tests the modality-pair-balanced sampler on the train split.

Output: multimodal_alignment/splits/multimodal_{train,val,test}.txt
Usage : python scripts/build_alignment_splits.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

MULTIDESA = Path("/home/ilay.kamai/work/MultiDESA")
sys.path.insert(0, str(MULTIDESA))

from multimodal_alignment.dataset import MultimodalRecordDataset, MODALITY_NAMES
from multimodal_alignment.training.sampling import (
    ModalityPairBalancedSampler, star_modalities)

OUT_DIR = MULTIDESA / "multimodal_alignment" / "splits"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("Loading aligned dataset ...")
    ds = MultimodalRecordDataset(mode="aligned")
    ids = np.asarray(ds.ids, dtype=np.int64)

    # Modality-combination key per star (stratification stratum).
    print("Computing modality combinations ...")
    combo = np.array(["+".join(ms) for ms in star_modalities(ds, ids.tolist())])

    # Stratified 70/15/15 split — every combination split independently so all
    # folds carry the same modality-combination (hence pair) proportions.
    rng = np.random.RandomState(args.seed)
    train, val, test = [], [], []
    for c in np.unique(combo):
        grp = ids[combo == c]
        grp = grp[rng.permutation(len(grp))]
        n_tr = int(round(len(grp) * args.train_frac))
        n_va = int(round(len(grp) * args.val_frac))
        train.append(grp[:n_tr])
        val.append(grp[n_tr:n_tr + n_va])
        test.append(grp[n_tr + n_va:])
    train = np.concatenate(train)
    val = np.concatenate(val)
    test = np.concatenate(test)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, arr in (("train", train), ("val", val), ("test", test)):
        np.savetxt(OUT_DIR / f"multimodal_{name}.txt", np.sort(arr), fmt="%d")

    print(f"\n{'='*60}\nALIGNMENT SPLITS  ->  {OUT_DIR}\n{'='*60}")
    print(f"  aligned stars      : {len(ids):,}")
    print(f"  modality-combos    : {len(np.unique(combo))}")
    print(f"  train / val / test : {len(train):,} / {len(val):,} / {len(test):,}")
    # top combinations
    uniq, cnt = np.unique(combo, return_counts=True)
    order = np.argsort(cnt)[::-1]
    print("  top combinations   :")
    for i in order[:6]:
        print(f"    {uniq[i]:38s} {cnt[i]:>9,}")

    # Smoke-test the pair-balanced sampler on the train split.
    print("\nSmoke-testing ModalityPairBalancedSampler on train ...")
    id_to_idx = {sid: i for i, sid in enumerate(ds.ids)}
    train_idx = [id_to_idx[s] for s in train.tolist()]
    smp = ModalityPairBalancedSampler(ds, train_idx, seed=args.seed)
    drawn = np.fromiter(smp, dtype=np.int64, count=len(smp))
    print(f"  sampler draws {len(drawn):,} indices/epoch over {len(train_idx):,} train stars")
    # uniform vs balanced representation of the rarest few pairs
    pc = smp.pair_count
    rare = sorted(pc.items(), key=lambda kv: kv[1])[:3]
    for pair, n in rare:
        nm = "×".join(sorted(pair))
        share_uniform = n / len(train_idx)
        print(f"  pair {nm:24s} natural {share_uniform:6.3%}  "
              f"(n={n:,}) — up-weighted by the sampler")


if __name__ == "__main__":
    main()
