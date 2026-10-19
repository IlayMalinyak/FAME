"""Standard-stellar-parameter benchmark: does multimodal fusion beat the single
modality that natively measures each parameter?

The "simple" / unimodal-native labels — rotation period (``log_Prot``),
effective temperature (``teff``), surface gravity (``logg``) and metallicity
(``feh``) — are read straight from the consolidated master crossmatch columns
(the SAME labels the per-modality encoders were trained to reconstruct, see
``dataset.CATALOG_LABELS``). For each target we run the identical
freeze/unfreeze x XGBoost/transformer arm sweep used by the age benchmark, plus
a ``--unimodal`` mode that fits ONE XGBoost per single modality. Every arm
shares ONE seeded athena 80/10/10 split per target so the multimodal arms and
the per-modality unimodals are directly comparable.

The headline question per target: does any multimodal arm (or the ``zi_xgb``
information ceiling) beat the best single modality? Spectroscopy
(LAMOST/APOGEE/GALAH) natively measures Teff/logg/[Fe/H]; light curves
(Kepler/TESS) natively measure Prot — so the unimodal bars set the bar each
fusion arm must clear.

This is the parameter-target twin of ``age_gyro_benchmark.py`` and reuses its
machinery verbatim (RawStore, build_features, fit_xgb, train_predict, the
zi/modality flatteners) — only the label source, the extracted population, and
the (age-specific) metrics differ.

Arms (multimodal, default): ``zi_xgb, frozen_xgb, frozen_tx, unfrozen_tx``.
Unimodal (``--unimodal``): one XGB per modality (+ an aux-only floor), each
seeing ONLY that modality's z_i plus the shared aux condition.

Outputs (``--out-dir``, default ``<run_dir>/param_benchmark_<target>[_unimodal]``):
  * ``param_benchmark_<target>_summary.csv`` / ``.json`` — one row per arm.
  * ``predictions_<target>_<arm>.csv`` — per-star test predictions.
  * ``truth_vs_pred__<arm>.png`` — scatter with calibrated 95% band.

Example (multimodal, all four targets share the raw-token cache):
    for t in log_Prot teff logg feh; do
      python -m multimodal_alignment.evaluation.fine_tune.param_benchmark \\
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \\
        --target $t --gaia-aux --kinematics-aux --dump-predictions
    done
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
from sklearn.model_selection import train_test_split

from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records, MODALITY_NAMES,
)
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint,
)
from multimodal_alignment.evaluation.fine_tune.datasets import (
    load_gaia_aux, load_kinematics_aux, load_master_param,
)
from multimodal_alignment.evaluation.fine_tune.age_regime_split import (
    QUANTILES, cqr_adjust, r2,
)
from multimodal_alignment.evaluation.fine_tune.age_transformer import (
    RawStore, train_predict,
)
from multimodal_alignment.evaluation.fine_tune.age_xgb import (
    build_features, fit_xgb,
)
from multimodal_alignment.evaluation.fine_tune.age_gyro_benchmark import (
    zi_flat, modality_flat,
)

TARGETS = ["log_Prot", "teff", "logg", "feh"]


# --------------------------------------------------------------------------- #
# 1. raw per-modality token extraction (GPU, cached once) over the param-labelled
#    aligned population. Shared by every target: the labelled set is the UNION of
#    stars with any of {log_Prot, teff, logg, feh}, which (teff/logg/feh cover
#    ~all aligned stars) is effectively the whole aligned dataset — so one cache
#    serves all four targets. Mirrors age_gyro_benchmark.extract_raw_gyro.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_raw_param(run_dir: Path, checkpoint: str, cache: Path,
                      labelled_gaia: set[int], batch_size: int, num_workers: int,
                      mode: str = "aligned"):
    """``mode='aligned'`` = stars with >=2 modality caches (the alignment-eval
    population). ``mode='full'`` = every star with >=1 modality — single-modality
    stars included, absent modalities zeroed exactly as in training. The latter
    recovers the many light-curve-only / spectrum-only stars that the >=2 cut
    drops (esp. for sparse light-curve-native Prot)."""
    if cache.exists():
        print(f"[raw] cache hit: {cache}")
        return np.load(cache, allow_pickle=True)
    cfg = json.load(open(run_dir / "config.json"))
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode=mode,
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)
    lab = np.array([int(k) in labelled_gaia for k in all_kids], dtype=bool)
    labelled_idx = np.flatnonzero(lab).tolist()
    print(f"[raw] {len(labelled_idx)} param-labelled aligned stars "
          f"(of {len(all_kids)} aligned; {len(labelled_gaia)} labelled in master)")

    loader = DataLoader(Subset(dataset, labelled_idx), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_records,
                        num_workers=num_workers, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(run_dir / checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)
    module.eval()
    mod_dims = module.config.modality_dims
    mods = [m for m in MODALITY_NAMES if m in mod_dims]

    z_buf = {m: [] for m in mods}
    mask_buf = {m: [] for m in mods}
    aux_buf: list[np.ndarray] = []
    star_ids: list[int] = []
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
    print(f"[raw] extracted {len(star_ids)} stars in {time.time()-t0:.1f}s; mods={mods}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    print(f"[raw] cached -> {cache}")
    return np.load(cache, allow_pickle=True)


# --------------------------------------------------------------------------- #
# 2. generic regression metrics on the held-out test fold. Same shape as
#    age_gyro_benchmark.score_regression minus the age-only (acc@10%, age_gyr)
#    fields — units are K (teff), dex (logg/feh) and dex-log10-day (log_Prot).
# --------------------------------------------------------------------------- #
def score_regression(yt: np.ndarray, yp: np.ndarray, q_cqr: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    err = yp - yt
    cov68 = float(np.mean((yt >= q_cqr[:, 1]) & (yt <= q_cqr[:, 3])))
    cov95 = float(np.mean((yt >= q_cqr[:, 0]) & (yt <= q_cqr[:, 4])))
    rho = float(spearmanr(yt, yp).correlation) if len(yt) > 2 else float("nan")
    return {
        "n_test": int(len(yt)),
        "R2": float(r2(yt, yp)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "spearman": rho,
        "coverage68": cov68,
        "coverage95": cov95,
        "mean_w68": float(np.mean(q_cqr[:, 3] - q_cqr[:, 1])),
        "mean_w95": float(np.mean(q_cqr[:, 4] - q_cqr[:, 0])),
    }


def plot_truth_vs_pred(arm, target, yt, yp, q_cqr, out: Path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    lo = q_cqr[:, 2] - q_cqr[:, 0]
    hi = q_cqr[:, 4] - q_cqr[:, 2]
    ax.errorbar(yt, yp, yerr=np.vstack([lo, hi]), fmt="o", ms=2.5, alpha=0.25,
                elinewidth=0.4, color="#1f77b4", ecolor="#9ecae1")
    lim = [min(yt.min(), yp.min()) - 0.1, max(yt.max(), yp.max()) + 0.1]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel=f"{target} true", ylabel=f"{target} pred",
           title=f"{arm}  R²={r2(yt, yp):.3f}  MAE={np.mean(np.abs(yp-yt)):.3f}")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--target", required=True, choices=TARGETS,
                    help="which consolidated stellar parameter to regress")
    ap.add_argument("--population", choices=["aligned", "full"], default="aligned",
                    help="aligned (default): stars with >=2 modality caches "
                         "(the alignment-eval population). full: every star with "
                         ">=1 modality — single-modality stars included, absent "
                         "modalities zeroed as in training (recovers the many "
                         "light-curve-only / spectrum-only stars the >=2 cut drops).")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="shared raw per-modality token cache (.npz); default "
                         "<run_dir>/param_raw_tokens[_full].npz (reused across targets)")
    ap.add_argument("--arms", default="zi_xgb,frozen_xgb,frozen_tx,unfrozen_tx",
                    help="comma list subset of zi_xgb,frozen_xgb,frozen_tx,unfrozen_tx")
    ap.add_argument("--unimodal", action="store_true",
                    help="UNIMODAL benchmark: ignore --arms and run one XGB per "
                         "single modality (+ an aux-only baseline).")
    ap.add_argument("--seed", type=int, default=42)
    # eval-time aux side-channels (joined to the flat features + transformer aux)
    ap.add_argument("--gaia-aux", dest="gaia_aux", action="store_true")
    ap.add_argument("--kinematics-aux", dest="kinematics_aux", action="store_true")
    # transformer head
    ap.add_argument("--d-model", dest="d_model", type=int, default=256)
    ap.add_argument("--n-heads", dest="n_heads", type=int, default=8)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-head", dest="lr_head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=1024)
    ap.add_argument("--max-epochs", dest="max_epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=12)
    # xgboost
    ap.add_argument("--xgb-max-depth", dest="xgb_max_depth", type=int, default=6)
    ap.add_argument("--xgb-n-estimators", dest="xgb_n_estimators", type=int, default=3000)
    ap.add_argument("--xgb-learning-rate", dest="xgb_learning_rate", type=float, default=0.03)
    ap.add_argument("--xgb-subsample", dest="xgb_subsample", type=float, default=0.8)
    ap.add_argument("--xgb-colsample", dest="xgb_colsample", type=float, default=0.8)
    ap.add_argument("--xgb-min-child-weight", dest="xgb_min_child_weight", type=float, default=5.0)
    ap.add_argument("--xgb-reg-lambda", dest="xgb_reg_lambda", type=float, default=1.0)
    ap.add_argument("--xgb-early-stopping-rounds", dest="xgb_esr", type=int, default=50)
    # extraction + io
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dump-predictions", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = json.load(open(args.run_dir / "config.json"))
    master_path = cfg["master_path"]

    # --- the labelled population to extract on: UNION of all four targets'
    # finite stars (so one shared cache serves every target). We read the master
    # once, gather every gaia_source_id with any param, and extract on that set.
    labelled_gaia: set[int] = set()
    import pyarrow.parquet as pq
    available = set(pq.ParquetFile(master_path).schema.names)
    for tgt in TARGETS:
        from multimodal_alignment.evaluation.fine_tune.datasets import (
            _MASTER_PARAM_COLUMNS,
        )
        cands, do_log10, _ = _MASTER_PARAM_COLUMNS[tgt]
        col = next((c for c in cands if c in available), None)
        if col is None:
            continue
        d = pd.read_parquet(master_path, columns=["gaia_source_id", col])
        d = d[d[col].notna()]
        if do_log10:
            d = d[d[col] > 0]
        labelled_gaia.update(int(s) for s in d["gaia_source_id"].values)
    print(f"[label] {len(labelled_gaia)} stars labelled in >=1 of {TARGETS}")

    _default_cache = ("param_raw_tokens_full.npz" if args.population == "full"
                      else "param_raw_tokens.npz")
    raw_cache = args.raw_cache or (args.run_dir / _default_cache)
    raw = extract_raw_param(args.run_dir, args.checkpoint, raw_cache,
                            labelled_gaia, args.extract_batch_size, args.num_workers,
                            mode=args.population)
    store = RawStore(raw, device); star_ids = store.star_ids

    # --- the regression target for THIS run ----------------------------------
    lab = load_master_param(star_ids, master_path, args.target)
    y = np.asarray(lab["y"], dtype=float)
    target_name = lab["target_name"]
    print(f"[target] {args.target} ({target_name}) from {lab['source']}: "
          f"{int(np.isfinite(y).sum())} finite of {len(star_ids)} extracted")

    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu",
                      weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    print(f"[module] {module.num_parameters():,} params")

    # --- eval-time aux (gaia + kinematics), aligned to the store order --------
    aux_extra = None; aux_names: list[str] = []
    if args.gaia_aux:
        gx = load_gaia_aux(star_ids, master_path)
        aux_extra = gx["X"].astype(np.float32); aux_names += list(gx["feature_names"])
    if args.kinematics_aux:
        kx = load_kinematics_aux(star_ids)
        aux_extra = kx["X"].astype(np.float32) if aux_extra is None else \
            np.concatenate([aux_extra, kx["X"].astype(np.float32)], axis=1)
        aux_names += list(kx["feature_names"])
    if aux_extra is not None:
        print(f"[aux] eval-aux dim={aux_extra.shape[1]} ({len(aux_names)} names)")

    # --- ONE shared athena 80/10/10 split (val=cal), reused by every arm ------
    eligible = np.flatnonzero(np.isfinite(y))
    tr, rest = train_test_split(eligible, test_size=0.2, random_state=args.seed)
    cal, te = train_test_split(rest, test_size=0.5, random_state=args.seed)
    tr = np.asarray(tr); cal = np.asarray(cal); te = np.asarray(te)
    print(f"[split] eligible={len(eligible)} -> train={len(tr)} val/cal={len(cal)} "
          f"test={len(te)} (80/10/10 athena, seed={args.seed})")
    print(f"[split] test {args.target} range [{y[te].min():.3f},{y[te].max():.3f}] "
          f"median {np.median(y[te]):.3f}")

    # plain protocol: no reweighting, no cluster boost
    is_member = np.zeros(len(star_ids), dtype=bool)

    # --- feature matrices (built once, reused by the XGB arms) ---------------
    X_zi = zi_flat(store, aux_extra) if ("zi_xgb" in arms and not args.unimodal) else None
    X_fr = (np.concatenate([build_features(store, module, device), aux_extra], axis=1)
            if "frozen_xgb" in arms and aux_extra is not None and not args.unimodal
            else build_features(store, module, device)
            if "frozen_xgb" in arms and not args.unimodal
            else None)
    if X_zi is not None: print(f"[feat] X_zi {X_zi.shape}")
    if X_fr is not None: print(f"[feat] X_frozen {X_fr.shape}")

    _pop = "_full" if args.population == "full" else ""
    out_dir = args.out_dir or (args.run_dir /
        (f"param_benchmark_{args.target}{_pop}_unimodal" if args.unimodal
         else f"param_benchmark_{args.target}{_pop}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    pred_frames = []
    yt = y[te]

    def run_xgb(arm, X):
        w = np.ones(len(tr), dtype=np.float32)
        yp, q_cqr, info = fit_xgb(
            X, y, tr, cal, te, sample_weight=(w / w.mean()).astype(np.float32),
            max_depth=args.xgb_max_depth, n_estimators=args.xgb_n_estimators,
            learning_rate=args.xgb_learning_rate, subsample=args.xgb_subsample,
            colsample=args.xgb_colsample, min_child_weight=args.xgb_min_child_weight,
            reg_lambda=args.xgb_reg_lambda, early_stopping_rounds=args.xgb_esr,
            val_frac=0.1, seed=args.seed, device=device)
        return yp, q_cqr, {"max_depth": info["max_depth"],
                           "n_estimators_best": info["n_estimators_best"],
                           "device": info["device"]}

    def run_tx(arm, freeze):
        yp, q_cqr, info = train_predict(
            store, module, y, tr, cal, te,
            freeze_backbone=freeze, density_alpha=0.0,
            cluster_weight=1.0, is_member=is_member,
            d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
            ffn=args.ffn, dropout=args.dropout, lr_head=args.lr_head,
            lr_backbone=args.lr_backbone, weight_decay=args.weight_decay,
            batch_size=args.batch_size, max_epochs=args.max_epochs,
            patience=args.patience, val_frac=0.1, seed=args.seed, device=device)
        return yp, q_cqr, {"d_model": args.d_model, "n_layers": args.n_layers,
                           "n_head_params": info["n_head_params"],
                           "n_trainable": info["n_trainable"],
                           "stopped_epoch": info["stopped_epoch"]}

    def run_xgb_uni(arm, m):
        yp, q_cqr, info = run_xgb(arm, modality_flat(store, m, aux_extra))
        pf = 1.0 if m is None else float(store.mask[m].float().mean())
        return yp, q_cqr, dict(info, modality=("aux" if m is None else m),
                               present_frac=round(pf, 4))

    if args.unimodal:
        uni_mods = [None] + list(store.mods)
        arms = ["uni_aux" if m is None else f"uni_{m}" for m in uni_mods]
        arm_fns = {("uni_aux" if m is None else f"uni_{m}"):
                   (lambda mm=m, aa=("uni_aux" if m is None else f"uni_{m}"):
                    run_xgb_uni(aa, mm)) for m in uni_mods}
    else:
        arm_fns = {
            "zi_xgb": lambda: run_xgb("zi_xgb", X_zi),
            "frozen_xgb": lambda: run_xgb("frozen_xgb", X_fr),
            "frozen_tx": lambda: run_tx("frozen_tx", True),
            "unfrozen_tx": lambda: run_tx("unfrozen_tx", False),
        }

    for arm in arms:
        if arm not in arm_fns:
            print(f"[warn] unknown arm {arm!r}, skipping"); continue
        print(f"\n########## arm: {arm} ({args.target}) ##########")
        t = time.time()
        yp, q_cqr, info = arm_fns[arm]()
        m = score_regression(yt, yp, q_cqr)
        row = {"arm": arm, "target": args.target, **m, **info,
               "fit_s": round(time.time() - t, 1)}
        rows.append(row)
        print(f"  [{arm:12}] R²={m['R2']:.3f} MAE={m['MAE']:.4f} "
              f"spearman={m['spearman']:.3f} cov95={m['coverage95']:.3f} "
              f"w95={m['mean_w95']:.3f} ({row['fit_s']}s)")
        plot_truth_vs_pred(arm, args.target, yt, yp, q_cqr,
                           out_dir / f"truth_vs_pred__{arm}.png")
        if args.dump_predictions:
            pf = pd.DataFrame({
                "gaia_source_id": star_ids[te], "arm": arm, "target": args.target,
                "split": "test", "y_true": yt, "y_pred": yp,
                "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
                "q84": q_cqr[:, 3], "q975": q_cqr[:, 4],
                "w95": q_cqr[:, 4] - q_cqr[:, 0],
            })
            pf.to_csv(out_dir / f"predictions_{args.target}_{arm}.csv", index=False)
            pred_frames.append(pf)

    df = pd.DataFrame(rows)
    summ_stem = f"param_benchmark_{args.target}"
    df.to_csv(out_dir / f"{summ_stem}_summary.csv", index=False)
    (out_dir / f"{summ_stem}_summary.json").write_text(
        json.dumps({"run_dir": str(args.run_dir), "checkpoint": args.checkpoint,
                    "target": args.target, "target_name": target_name,
                    "source": lab["source"], "arms": arms, "seed": args.seed,
                    "split": {"train": len(tr), "val": len(cal), "test": len(te)},
                    "gaia_aux": args.gaia_aux, "kinematics_aux": args.kinematics_aux,
                    "rows": rows}, indent=2, default=float))
    if pred_frames:
        allp = pd.concat(pred_frames, ignore_index=True)
        allp.to_csv(out_dir / f"predictions_{args.target}_all.csv", index=False)
        print(f"[dump] {len(allp)} rows -> predictions_{args.target}_all.csv")

    print(f"\n===== {args.target} parameter benchmark summary =====")
    pd.set_option("display.width", 220)
    show = [c for c in ["arm", "R2", "MAE", "RMSE", "bias", "spearman",
                        "coverage95", "mean_w95", "n_test"] if c in df.columns]
    print(df[show].round(4).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")


if __name__ == "__main__":
    main()
