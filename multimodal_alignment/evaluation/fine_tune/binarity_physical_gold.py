"""Binarity probes on PHYSICAL classes with clean negatives + gold-single test.

Fixes the contaminated-negative problem of the default binarity probe (where
"survey-observed-but-not-flagged" was wrongly treated as single — see
nss_binarity_dataset.md and FINETUNE.md). Two changes:

  * NEGATIVES are no longer "channel == 0". Training uses **confident_single**
    (scripts/build_confident_single.py: no detection in any channel AND
    photometric non-detection AND spectroscopic non-detection AND RUWE<1.4).
  * TEST negatives are the **gold singles** from the Kepler nss_dataset.csv
    (binarity_class == 0 — a strict, independently-derived single sample:
    flag_Binary_Union==False AND not sync-binary AND RUWE<1.2 AND kmag-consistent).
    The gold singles barely overlap confident_single, so they are a genuinely
    held-out, trustworthy negative.

Task is per **physical class** (strict-union aggregates):
    phys_eclipsing, phys_sb2, phys_astrometric, phys_wide.

Per class:
    positives = phys_class == +1  (from binaries_dataset, any survey)
                → 80/20 train/test split
    train negatives = confident_single subsampled to neg_ratio× n_train_pos
                      (capped at the available pool), gold singles removed
    test  negatives = gold singles (all, minus any used in training)
    probe = transformer (default) on mean_full + gaia_aux + kinematics_aux,
            isotonic calibration + split-conformal sets (same UQ as the
            default binarity probe).

Headline metric: ROC-AUC of held-out phys-positives vs gold-singles — "can
the model separate real binaries from gold-confirmed singles?" — which strips
the undetected-binary contamination out of the negative side.

Artifacts (per --output-tag):
    fine_tune_summary_<tag>.json
    fine_tune_predictions_<tag>/<phys>__gold__uq.npz
The summary schema matches the runner's classification rows so
binarity_overview.py works on it directly.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from multimodal_alignment.dataset import MultimodalRecordDataset, collate_records
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint, extract_tokens,
)
from multimodal_alignment.evaluation.checks.check_concept_recovery import _build_spaces
from multimodal_alignment.evaluation.fine_tune.datasets import (
    load_binarity_merged, load_gaia_aux, load_kinematics_aux, PHYSICAL_TYPE_CHANNELS,
)
from multimodal_alignment.evaluation.fine_tune.probes import (
    make_probe, classification_scores, bootstrap_ci,
    calibrate_probabilities, conformal_binary_sets, conformal_evaluate,
    _bin_calibration,
)

ROOT = Path("/home/ilay.kamai/work/MultiDESA")
CONFIDENT_SINGLES = ROOT / "multimodal_alignment/labeled_datasets/confident_singles.parquet"
GOLD_NSS = Path("/home/ilay.kamai/work/lightPred/tables/nss_dataset.csv")

PHYS_CLASSES = ["eclipsing", "sb1", "sb2", "astrometric", "wide"]
DEFAULT_CONFORMAL_ALPHAS = (0.1, 0.32)


def _load_confident_single_ids() -> set[int]:
    df = pd.read_parquet(CONFIDENT_SINGLES, columns=["gaia_source_id", "confident_single"])
    return set(df.loc[df["confident_single"], "gaia_source_id"].astype("int64"))


def _load_gold_single_ids() -> set[int]:
    g = pd.read_csv(GOLD_NSS, low_memory=False)
    gid = pd.to_numeric(g.loc[g["binarity_class"] == 0, "GaiaDR3"], errors="coerce")
    return set(gid.dropna().astype("int64").unique())


def run(run_dir: Path, checkpoint: str = "best_checkpoint.pt", *,
        batch_size: int = 64, num_workers: int = 4,
        probe_name: str = "transformer",
        neg_ratio: int = 20, test_fraction: float = 0.2, cal_fraction: float = 0.15,
        gaia_aux: bool = False, kinematics_aux: bool = False,
        conformal_alphas: tuple = DEFAULT_CONFORMAL_ALPHAS,
        output_tag: str = "", fallback_root: Optional[str] = None,
        seed: int = 42) -> dict:
    print(f"[binarity_gold] run_dir={run_dir} ckpt={checkpoint} probe={probe_name}")
    cfg = json.load(open(run_dir / "config.json"))

    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"), fallback_root=fallback_root,
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)
    kid_to_pos = {int(k): i for i, k in enumerate(all_kids)}

    cs_ids = _load_confident_single_ids()
    gold_ids = _load_gold_single_ids()
    print(f"[binarity_gold] confident_single={len(cs_ids):,}  gold_single={len(gold_ids):,}")

    # phys positives, aligned to all_kids.
    merged = {e["name"]: np.asarray(e["y"], dtype=np.float64)
              for e in load_binarity_merged(all_kids)}
    pos_ids_by_class: dict[str, set[int]] = {}
    for cl in PHYS_CLASSES:
        y = merged.get(f"phys_{cl}")
        if y is None:
            pos_ids_by_class[cl] = set()
            continue
        pos_ids_by_class[cl] = {int(all_kids[i]) for i in np.flatnonzero(y == 1.0)}
        print(f"[binarity_gold] phys_{cl}: {len(pos_ids_by_class[cl]):,} positives in aligned")

    # Union of stars we need features for: all positives ∪ confident_single ∪ gold.
    aligned_set = set(int(k) for k in all_kids)
    cs_aligned = cs_ids & aligned_set
    gold_aligned = gold_ids & aligned_set
    pos_all = set().union(*pos_ids_by_class.values()) if pos_ids_by_class else set()
    needed = (pos_all | cs_aligned | gold_aligned)
    needed_idx = sorted(kid_to_pos[k] for k in needed)
    print(f"[binarity_gold] extracting features for {len(needed_idx):,} stars "
          f"(pos={len(pos_all):,} cs={len(cs_aligned):,} gold={len(gold_aligned):,})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(run_dir / checkpoint), map_location="cpu", weights_only=False)
    # attach_v1_backbone_shim: no-op where a real DualStreamBackbone exists
    # (astro_perceiver). On the backbone-free encoders (align_vanilla_*,
    # align_naive_vicreg/jepa) latent_backbone is None and this path would
    # AttributeError; the shim exposes the shared/residual heads instead.
    module = _build_module_from_checkpoint(
        ckpt, dataset.modality_dims, device, attach_v1_backbone_shim=True)

    loader = DataLoader(Subset(dataset, needed_idx), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_records,
                        num_workers=num_workers, pin_memory=True)
    t0 = time.time()
    extracted = extract_tokens(module, loader, device)
    print(f"[binarity_gold] tokens extracted in {time.time()-t0:.1f}s")

    star_ids = np.asarray(extracted["star_ids"], dtype=np.int64)
    mods = list(extracted["shared_tokens"].keys())
    spaces = _build_spaces(extracted["shared_tokens"], extracted["residual_tokens"], mods)
    shared_stack = np.stack([extracted["shared_tokens"][m] for m in mods], axis=1)
    mod_mask = np.stack([extracted["modality_mask"][m] for m in mods], axis=1).astype(np.float32)
    denom = mod_mask.sum(axis=1, keepdims=True).clip(min=1.0)
    shared_mean = (shared_stack * mod_mask[:, :, None]).sum(axis=1) / denom
    X = np.concatenate([shared_mean, spaces["residual"]], axis=1)
    d_shared = shared_stack.shape[2]; d_res = extracted["residual_tokens"][mods[0]].shape[1]
    M = len(mods)
    space_meta = [(d_shared, 1), (d_res, M)]

    aux_feat_names: list[str] = []
    if gaia_aux:
        gx = load_gaia_aux(star_ids, cfg["master_path"])
        X = np.concatenate([X, gx["X"].astype(np.float64)], axis=1)
        space_meta.append((gx["X"].shape[1], 1)); aux_feat_names += list(gx["feature_names"])
    if kinematics_aux:
        kx = load_kinematics_aux(star_ids)
        X = np.concatenate([X, kx["X"].astype(np.float64)], axis=1)
        space_meta.append((kx["X"].shape[1], 1)); aux_feat_names += list(kx["feature_names"])
    print(f"[binarity_gold] feature dim={X.shape[1]} space_meta={space_meta}")

    # Membership masks on the extracted order.
    sid_to_row = {int(s): i for i, s in enumerate(star_ids)}
    cs_rows = np.array([sid_to_row[s] for s in cs_aligned if s in sid_to_row], dtype=np.int64)
    gold_rows = np.array([sid_to_row[s] for s in gold_aligned if s in sid_to_row], dtype=np.int64)
    # Gold singles are reserved for test; never train on them.
    cs_train_pool = np.array(sorted(set(cs_rows.tolist()) - set(gold_rows.tolist())),
                             dtype=np.int64)

    rng = np.random.RandomState(seed)
    rows: list[dict] = []
    preds_dir = run_dir / f"fine_tune_predictions{('_'+output_tag) if output_tag else ''}"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for cl in PHYS_CLASSES:
        pos_ids = pos_ids_by_class.get(cl, set())
        pos_rows = np.array([sid_to_row[s] for s in pos_ids if s in sid_to_row], dtype=np.int64)
        if len(pos_rows) < 50 or len(gold_rows) < 20:
            print(f"[binarity_gold] skip phys_{cl}: n_pos={len(pos_rows)} n_gold={len(gold_rows)}")
            continue

        # 80/20 split of positives.
        perm = rng.permutation(len(pos_rows))
        n_te_pos = max(1, int(round(len(pos_rows) * test_fraction)))
        te_pos = pos_rows[perm[:n_te_pos]]
        tr_pos = pos_rows[perm[n_te_pos:]]

        # Train negatives: subsample confident_single to neg_ratio× n_train_pos.
        n_train_neg = min(len(cs_train_pool), neg_ratio * len(tr_pos))
        neg_perm = rng.permutation(len(cs_train_pool))
        tr_neg = cs_train_pool[neg_perm[:n_train_neg]]
        te_neg = gold_rows  # all gold singles → test

        # Calibration carve-out from the TRAIN pool (pos+neg), for conformal/isotonic.
        tr_idx = np.concatenate([tr_pos, tr_neg])
        tr_y = np.concatenate([np.ones(len(tr_pos)), np.zeros(len(tr_neg))]).astype(np.int32)
        cperm = rng.permutation(len(tr_idx))
        n_cal = max(50, int(round(len(tr_idx) * cal_fraction)))
        cal_sel = cperm[:n_cal]; fit_sel = cperm[n_cal:]
        Xfit, yfit = X[tr_idx[fit_sel]], tr_y[fit_sel]
        Xcal, ycal = X[tr_idx[cal_sel]], tr_y[cal_sel]

        te_idx = np.concatenate([te_pos, te_neg])
        te_y = np.concatenate([np.ones(len(te_pos)), np.zeros(len(te_neg))]).astype(np.int32)
        Xte, yte = X[te_idx], te_y

        t0 = time.time()
        probe = make_probe(probe_name, "classification", space_meta=space_meta)
        probe.fit(Xfit, yfit)
        p_te = probe.predict(Xte)
        p_cal = probe.predict(Xcal)

        m = classification_scores(yte, p_te)
        from sklearn.metrics import roc_auc_score
        lo, hi = bootstrap_ci(
            lambda yt, yp: roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else float("nan"),
            yte, p_te)
        m["roc_auc_ci_lo"], m["roc_auc_ci_hi"] = lo, hi

        # Isotonic calibration + conformal sets.
        p_te_cal = calibrate_probabilities(p_cal, ycal, p_te)
        p_cal_cal = calibrate_probabilities(p_cal, ycal, p_cal)
        rel_raw = _bin_calibration(yte, p_te); rel_cal = _bin_calibration(yte, p_te_cal)
        row = {
            "label": f"phys_{cl}", "kind": "classification",
            "source": "binarity_gold", "space": "mean_full", "probe": probe_name,
            "split_mode": "gold", "n_train": int(len(fit_sel)),
            "n_cal": int(len(cal_sel)), "n_test": int(len(te_idx)),
            "n_pos": int(len(te_pos)), "n_neg": int(len(te_neg)),
            **m,
            "ece_raw": rel_raw["ece"], "ece_cal": rel_cal["ece"],
            "brier_raw": float(np.mean((p_te - yte) ** 2)),
            "brier_cal": float(np.mean((p_te_cal - yte) ** 2)),
            "_n_train_pos": int(len(tr_pos)), "_n_train_neg": int(len(tr_neg)),
            "_neg_ratio": float(len(tr_neg) / max(len(tr_pos), 1)),
        }
        for a in conformal_alphas:
            conf = conformal_binary_sets(p_cal_cal, ycal, p_te_cal, alpha=a)
            ev = conformal_evaluate(conf, yte)
            tagc = f"conformal_a{a:.2f}"
            row[f"{tagc}_coverage"] = ev["empirical_coverage"]
            row[f"{tagc}_tau"] = ev["tau"]
            row[f"{tagc}_frac_singleton"] = ev["frac_singleton"]
            row[f"{tagc}_frac_both"] = ev["frac_both"]
            row[f"{tagc}_frac_empty"] = ev["frac_empty"]
        rows.append(row)

        np.savez_compressed(
            preds_dir / f"phys_{cl}__gold__uq.npz",
            p_raw=p_te, p_cal=p_te_cal, y_true=yte,
            reliability_raw_bin_centers=rel_raw["bin_centers"],
            reliability_raw_bin_acc=rel_raw["bin_acc"],
            reliability_raw_bin_conf=rel_raw["bin_conf"],
            reliability_raw_bin_count=rel_raw["bin_count"],
            reliability_cal_bin_centers=rel_cal["bin_centers"],
            reliability_cal_bin_acc=rel_cal["bin_acc"],
            reliability_cal_bin_conf=rel_cal["bin_conf"],
            reliability_cal_bin_count=rel_cal["bin_count"],
        )
        print(f"[binarity_gold] phys_{cl}: ROC={m['roc_auc']:.3f} PR={m['pr_auc']:.3f} "
              f"(n_te_pos={len(te_pos)} n_gold={len(te_neg)} "
              f"train {len(tr_pos)}+{len(tr_neg)}) ECE {rel_raw['ece']:.3f}->{rel_cal['ece']:.3f} "
              f"({time.time()-t0:.1f}s)")

    tag = f"_{output_tag}" if output_tag else ""
    summary = {
        "run_dir": str(run_dir), "checkpoint": checkpoint,
        "feature_spaces": ["mean_full"], "regression_probes": [],
        "classification_probes": [probe_name], "split_modes": ["gold"],
        "selected_only": True, "cal_fraction": cal_fraction,
        "conformal_alphas": list(conformal_alphas),
        "gaia_aux": bool(gaia_aux), "gaia_aux_features": aux_feat_names if gaia_aux else None,
        "kinematics_aux": bool(kinematics_aux),
        "kinematics_aux_features": aux_feat_names if kinematics_aux else None,
        "output_tag": output_tag,
        "binarity_gold_meta": {
            "negatives_train": "confident_single (subsampled)",
            "negatives_test": "gold singles (nss_dataset binarity_class==0)",
            "neg_ratio": int(neg_ratio), "test_fraction": float(test_fraction),
            "n_confident_single_aligned": int(len(cs_aligned)),
            "n_gold_single_aligned": int(len(gold_aligned)),
            "phys_classes": PHYS_CLASSES,
        },
        "rows": rows,
    }
    out_json = run_dir / f"fine_tune_summary{tag}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[binarity_gold] summary → {out_json}")

    # Reuse the overview/ROC/UQ plotters (they key on split_mode=='gold').
    try:
        from multimodal_alignment.evaluation.fine_tune.binarity_overview import (
            build_overview, build_roc_only, build_uq_overview,
        )
        for fn in (build_overview, build_roc_only, build_uq_overview):
            try:
                fn(run_dir, output_tag, "gold")
            except Exception as exc:
                print(f"[binarity_gold] {fn.__name__} failed: {exc}")
    except Exception as exc:
        print(f"[binarity_gold] plotting import failed: {exc}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Binarity physical-class probes with "
                                            "confident-single negatives + gold-single test.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", default="best_checkpoint.pt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--probe", default="transformer", choices=["transformer", "mlp", "logistic"])
    p.add_argument("--neg-ratio", type=int, default=20)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--cal-fraction", type=float, default=0.15)
    p.add_argument("--gaia-aux", action="store_true")
    p.add_argument("--kinematics-aux", action="store_true")
    p.add_argument("--output-tag", default="binarity_phys_gold")
    p.add_argument("--fallback-root", default=None)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run(a.run_dir, a.checkpoint, batch_size=a.batch_size, num_workers=a.num_workers,
        probe_name=a.probe, neg_ratio=a.neg_ratio, test_fraction=a.test_fraction,
        cal_fraction=a.cal_fraction, gaia_aux=a.gaia_aux, kinematics_aux=a.kinematics_aux,
        output_tag=a.output_tag, fallback_root=a.fallback_root, seed=a.seed)


if __name__ == "__main__":
    main()
