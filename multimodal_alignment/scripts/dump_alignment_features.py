#!/usr/bin/env python3
"""Dump aligned features (shared + residual tokens) for a trained alignment run
and compute UMAP embeddings of them.

Runs the frozen alignment module over the n>=2 aligned population (mode="aligned")
and saves, per requested fold:
  * per-(star, modality) shared / residual tokens  (+ presence mask)
  * a per-star POOLED shared embedding  = masked-mean over present modalities'
    shared tokens (d_shared)   -> one vector per star, the natural "star feature"
  * a per-star POOLED residual embedding (d_res)
  * the denormalized catalog (physical units) for colouring
Then computes two UMAPs:
  * pooled: one point per star (masked-mean shared), coloured by logg / teff / n_mod
  * cloud : one point per (star, modality) shared token, coloured by modality / logg
            (matches evaluate_alignment's shared_embedding_umap)

This reuses evaluate_alignment.extract_tokens / MultimodalRecordDataset so the
tokens are IDENTICAL to what the eval checks see (same ablation-free forward,
same denormalization).

Usage:
  python -m multimodal_alignment.scripts.dump_alignment_features \
    --run-dir multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1 \
    --fold all --out-dir <dir>
  # fold: all (entire n>=2 dataset) | test | val | train
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records, CATALOG_LABELS,
)
from multimodal_alignment.evaluation.evaluate_alignment import (
    extract_tokens, load_split_kids, _build_module_from_checkpoint,
)


def _pool_masked_mean(tokens: dict, mask: dict, mods: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Masked-mean over present modalities -> (N, d) pooled + (N,) n_present.

    Rows with zero present modalities (should not happen for n>=2) stay 0.
    """
    N = next(iter(tokens.values())).shape[0]
    d = next(iter(tokens.values())).shape[1]
    acc = np.zeros((N, d), dtype=np.float64)
    cnt = np.zeros(N, dtype=np.float64)
    for m in mods:
        if m not in tokens:
            continue
        present = mask[m].astype(bool)
        acc[present] += tokens[m][present].astype(np.float64)
        cnt += present
    n_present = cnt.copy()
    cnt[cnt == 0] = 1.0
    return (acc / cnt[:, None]).astype(np.float32), n_present.astype(np.int16)


def _umap_pooled(pooled: np.ndarray, catalog: np.ndarray, n_present: np.ndarray,
                 out_dir: Path, fold: str, *, max_points: int, seed: int):
    try:
        import umap  # type: ignore
    except ImportError:
        print("[dump] umap-learn not installed — skipping pooled UMAP")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logg = catalog[:, CATALOG_LABELS.index("logg")]
    teff = catalog[:, CATALOG_LABELS.index("teff")]

    rng = np.random.RandomState(seed)
    idx = np.arange(pooled.shape[0])
    if idx.size > max_points:
        idx = rng.permutation(idx)[:max_points]
    X = pooled[idx]
    print(f"[dump] pooled UMAP on {X.shape[0]:,} stars (d={X.shape[1]})...")
    t0 = time.time()
    emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(X)
    print(f"[dump] pooled UMAP done in {time.time() - t0:.1f}s")

    np.savez_compressed(
        out_dir / f"umap_pooled_{fold}.npz",
        emb=emb.astype(np.float32), sample_idx=idx.astype(np.int64),
        logg=logg[idx].astype(np.float32), teff=teff[idx].astype(np.float32),
        n_present=n_present[idx].astype(np.int16),
    )

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2))
    for ax, (vals, label, cmap) in zip(
        axes,
        [(logg[idx], "logg", "viridis"),
         (teff[idx], "teff", "plasma"),
         (n_present[idx].astype(float), "n_modalities", "cividis")],
    ):
        fin = np.isfinite(vals)
        sc = ax.scatter(emb[fin, 0], emb[fin, 1], s=3, alpha=0.5, c=vals[fin], cmap=cmap)
        ax.scatter(emb[~fin, 0], emb[~fin, 1], s=3, alpha=0.15, color="#bbbbbb")
        fig.colorbar(sc, ax=ax, label=label)
        ax.set_title(f"Pooled shared embedding — {label}")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    fig.suptitle(f"Per-star pooled shared UMAP ({fold}, N={X.shape[0]:,})", fontsize=15)
    fig.tight_layout()
    p = out_dir / f"umap_pooled_{fold}.png"
    fig.savefig(p, bbox_inches="tight", dpi=120); plt.close(fig)
    print(f"[dump] saved {p}")


def _umap_cloud(shared: dict, mask: dict, catalog: np.ndarray, mods: list[str],
                out_dir: Path, fold: str, *, max_points: int, seed: int):
    try:
        import umap  # type: ignore
    except ImportError:
        print("[dump] umap-learn not installed — skipping cloud UMAP")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logg = catalog[:, CATALOG_LABELS.index("logg")]
    rows, mod_of, logg_of = [], [], []
    for m in mods:
        if m not in shared:
            continue
        present = mask[m].astype(bool)
        if not present.any():
            continue
        rows.append(shared[m][present])
        mod_of.extend([m] * int(present.sum()))
        logg_of.append(logg[present])
    if not rows:
        print("[dump] no present shared tokens — skipping cloud UMAP")
        return
    X = np.concatenate(rows, axis=0)
    mod_of = np.array(mod_of)
    logg_of = np.concatenate(logg_of, axis=0)

    rng = np.random.RandomState(seed)
    if X.shape[0] > max_points:
        sel = rng.permutation(X.shape[0])[:max_points]
        X, mod_of, logg_of = X[sel], mod_of[sel], logg_of[sel]
    print(f"[dump] cloud UMAP on {X.shape[0]:,} (star,modality) tokens...")
    t0 = time.time()
    emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(X)
    print(f"[dump] cloud UMAP done in {time.time() - t0:.1f}s")

    np.savez_compressed(
        out_dir / f"umap_cloud_{fold}.npz",
        emb=emb.astype(np.float32), modality=mod_of, logg=logg_of.astype(np.float32),
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    uniq = sorted(set(mod_of.tolist()))
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for i, m in enumerate(uniq):
        s = mod_of == m
        axes[0].scatter(emb[s, 0], emb[s, 1], s=3, alpha=0.4,
                        color=palette[i % len(palette)], label=m)
    axes[0].set_title("Shared tokens — by modality")
    leg = axes[0].legend(frameon=False, markerscale=4, loc="best")
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    fin = np.isfinite(logg_of)
    sc = axes[1].scatter(emb[fin, 0], emb[fin, 1], s=3, alpha=0.5, c=logg_of[fin], cmap="viridis")
    axes[1].scatter(emb[~fin, 0], emb[~fin, 1], s=3, alpha=0.2, color="#bbbbbb")
    fig.colorbar(sc, ax=axes[1], label="logg")
    axes[1].set_title("Shared tokens — by logg")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    fig.suptitle(f"Per-(star,modality) shared UMAP ({fold}, N={X.shape[0]:,})", fontsize=15)
    fig.tight_layout()
    p = out_dir / f"umap_cloud_{fold}.png"
    fig.savefig(p, bbox_inches="tight", dpi=120); plt.close(fig)
    print(f"[dump] saved {p}")


def main():
    ap = argparse.ArgumentParser(description="Dump aligned features + UMAP for a run.")
    ap.add_argument("--run-dir", type=Path,
                    default=Path("multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1"))
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--fold", default="all", choices=["all", "test", "val", "train"],
                    help="'all' = the entire n>=2 aligned dataset; else a split.")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <run-dir>/features")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--umap-max-points", type=int, default=80_000)
    ap.add_argument("--umap-seed", type=int, default=42)
    ap.add_argument("--save-per-modality", action="store_true",
                    help="also save per-modality shared+residual tokens (large).")
    ap.add_argument("--no-umap", action="store_true")
    ap.add_argument("--ids", type=Path, default=None,
                    help="text file of anchor ids (one per line): dump only these stars, any fold "
                         "(AstroM3 comparison)")
    ap.add_argument("--no-residual", action="store_true",
                    help="with --save-per-modality: write only the per-survey "
                         "SHARED tokens (geometry readouts; ~4x smaller)")
    args = ap.parse_args()

    run_dir = args.run_dir
    out_dir = args.out_dir or (run_dir / "features")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    mods = cfg.get("modalities")
    print(f"[dump] run={run_dir.name} fold={args.fold} device={device} mods={mods}")

    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"],
        master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"),
        mode="aligned",                     # n>=2 crossmatch = "the multimodal dataset"
        modalities=mods,
        cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
        kinematics_path=cfg.get("kinematics_path"),
    )

    if args.ids is not None:
        want = {int(x) for x in args.ids.read_text().split() if x.strip()}
        idx = [i for i, k in enumerate(dataset.kids) if k in want]
        subset = Subset(dataset, idx)
        print(f"[dump] --ids: {len(idx)} of {len(want)} requested stars are in the aligned set")
    elif args.fold == "all":
        subset = dataset
        print(f"[dump] entire aligned (n>=2) set: {len(dataset)} stars")
    else:
        from util.sky_split import table_sides
        sides = table_sides(dataset.kids, "align")   # leak-free runs: the audited sky side, not the random txt lists
        kids = (load_split_kids(cfg["splits_dir"], args.fold) if sides is None
                else {k for k, s in zip(dataset.kids, sides) if s == args.fold})
        idx = [i for i, k in enumerate(dataset.kids) if k in kids]
        subset = Subset(dataset, idx)
        print(f"[dump] {args.fold} split: {len(idx)} stars")

    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_records, num_workers=args.num_workers,
                        pin_memory=True)

    ckpt = torch.load(str(run_dir / args.checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)
    print(f"[dump] module: {module.num_parameters():,} params")

    t0 = time.time()
    ex = extract_tokens(module, loader, device, include_raw=False)
    print(f"[dump] extracted {len(ex['star_ids']):,} stars in {time.time() - t0:.1f}s")

    shared, residual, mask = ex["shared_tokens"], ex["residual_tokens"], ex["modality_mask"]
    catalog = ex["catalog"]
    star_ids = np.asarray(ex["star_ids"], dtype=np.int64)

    pooled_shared, n_present = _pool_masked_mean(shared, mask, mods)
    pooled_residual, _ = _pool_masked_mean(residual, mask, mods)

    save = dict(
        star_ids=star_ids,
        pooled_shared=pooled_shared,
        pooled_residual=pooled_residual,
        n_present=n_present,
        catalog=catalog.astype(np.float32),
        catalog_labels=np.asarray(CATALOG_LABELS),
        modalities=np.asarray(mods),
        **{f"mask__{m}": mask[m].astype(bool) for m in mods if m in mask},
    )
    if args.save_per_modality:
        for m in shared:  # includes "astrometry" for aux_as_modality runs
            save.setdefault(f"mask__{m}", mask[m].astype(bool))
            if m in shared:
                save[f"shared__{m}"] = shared[m].astype(np.float32)
                if not args.no_residual:
                    save[f"residual__{m}"] = residual[m].astype(np.float32)
    fpath = out_dir / f"features_{args.fold}.npz"
    np.savez_compressed(fpath, **save)
    print(f"[dump] saved features -> {fpath}  "
          f"(pooled_shared {pooled_shared.shape}, pooled_residual {pooled_residual.shape})")

    if not args.no_umap:
        _umap_pooled(pooled_shared, catalog, n_present, out_dir, args.fold,
                     max_points=args.umap_max_points, seed=args.umap_seed)
        _umap_cloud(shared, mask, catalog, mods, out_dir, args.fold,
                    max_points=args.umap_max_points, seed=args.umap_seed)
    print("[dump] done.")


if __name__ == "__main__":
    main()
