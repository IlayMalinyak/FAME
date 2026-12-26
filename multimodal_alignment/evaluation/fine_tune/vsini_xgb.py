"""vsini (log10 km/s) UNIMODAL baselines + the ``zi_xgb`` readout floor.

The multimodal vsini number comes from the runner fine-tune
(``fine_tune_summary_vsini_mdrop_p50.json``: an MLP probe on ``mean_full``,
trained with joint APOGEE+GALAH dropout, so the same probe also reports the
without-spectra ``R2_drop``). What that number was missing is the bar every
single modality sets on its own — this script supplies it, exactly the way
``activity_xgb.py --unimodal`` does for logR'HK:

  * ``uni_<mod>``  — one XGBoost (5 quantiles + split-CQR) per modality, seeing
                     ONLY that modality's masked raw ``z_i`` + its presence bit
                     + the shared aux condition (encoder aux, gaia astrometry,
                     kinematics). APOGEE/GALAH are the modalities that natively
                     MEASURE vsini, so they set the ceiling; kepler_lc/tess_lc
                     carry the rotation route; gaia is the XP route.
  * ``uni_aux``     — condition-only floor ("Astrometry"): no modality embedding
                     at all, just the astrometric/kinematic condition.
  * ``zi_xgb``      — XGBoost on ALL modalities' raw ``z_i`` + presence bits +
                     aux. Flat readout of everything the frozen encoders emit,
                     bypassing the alignment bottleneck — the dashed reference
                     line in the figure.

🔑 Apples-to-apples with the fine-tune: the population (dataset ``mode=aligned``
restricted to vsini-labelled stars, in dataset order), the eligible set (finite
``log_vsini``) and the 3-way split (``runner._split_full_with_cal`` /
``_split_clean_with_cal``, seed 42, test 0.2, cal 0.15) are the runner's,
verbatim. The test star ids are ASSERTED equal to the runner's dumped
``fine_tune_predictions_vsini_mdrop_p50/vsini__<split>.csv`` (skip with
``--no-verify``), so any R² here is directly comparable to the probe's.

No error weighting / density weighting — the vsini sbatch did not use them.

Outputs (``--out-dir``, default ``<run_dir>/vsini_xgb``):
  ``summary__<split>__<arm>.csv``  — one row per arm (R2, MAE, coverage, ...)
  ``vsini_xgb_summary.csv``        — all arms x splits concatenated
  ``predictions__<split>__<arm>.csv`` with ``--dump-predictions``

    python -m multimodal_alignment.evaluation.fine_tune.vsini_xgb \\
      --run-dir multimodal_alignment/logs/<RUN> \\
      --gaia-aux --kinematics-aux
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

from multimodal_alignment.evaluation.fine_tune.datasets import (
    load_vsini, load_gaia_aux, load_kinematics_aux,
)
from multimodal_alignment.evaluation.fine_tune.age_transformer import RawStore
from multimodal_alignment.evaluation.fine_tune.age_xgb import fit_xgb
from multimodal_alignment.evaluation.fine_tune.age_gyro_benchmark import (
    zi_flat, modality_flat,
)
from multimodal_alignment.evaluation.fine_tune.param_benchmark import (
    extract_raw_param, score_regression,
)
# the tx trainer is SHARED with activity (not re-copied): AgeTransformer head on a
# fresh deepcopy of the backbone, 5-quantile CQR, token-level modality dropout.
# `drop_mod`/`test_drop_mod` accept a list for JOINT dropout.
from multimodal_alignment.evaluation.fine_tune.activity_xgb import train_tx_activity
from multimodal_alignment.evaluation.fine_tune import runner as R
from multimodal_alignment.evaluation.fine_tune import age_transformer as _AT


def _vsini_labelled_ids() -> set[int]:
    """gaia_source_ids with a finite log_vsini label (the extraction subset)."""
    from multimodal_alignment.evaluation.fine_tune.datasets import _VSINI_PATH
    df = pd.read_parquet(_VSINI_PATH, columns=["gaia_source_id", "log_vsini"])
    df = df[df["log_vsini"].notna()]
    return {int(s) for s in df["gaia_source_id"].values}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="raw per-modality z_i cache (.npz); default "
                         "<run_dir>/vsini_raw_tokens.npz")
    ap.add_argument("--splits", default="full",
                    help="comma list of full,clean (default full — the split the "
                         "vsini headline quotes)")
    ap.add_argument("--arms", default="unimodal,zi_xgb",
                    help="comma list: unimodal (expands to uni_aux + one arm per "
                         "modality), zi_xgb, frozen_tx, unfrozen_tx. The tx arms "
                         "are the activity-pipeline match: AgeTransformer head on "
                         "the frozen (frozen_tx) vs end-to-end-trained "
                         "(unfrozen_tx) DualStreamBackbone — see --help notes")
    # ---- transformer arms: the activity_xgb.py pipeline, applied to vsini ------
    # vsini's published multimodal number is a FROZEN mlp/mean_full probe from
    # runner.py, whereas activity/age quote `unfrozen_tx`. Activity's frozen arms
    # (xgb 0.567, frozen_tx 0.679) sit at/below its zi_xgb 0.671 and only
    # unfrozen_tx (0.734) breaks past it — so a frozen-probe tie with zi_xgb says
    # nothing about an information ceiling. These arms close that gap.
    ap.add_argument("--tx-dropout-modalities", default="apogee,galah",
                    help="modalities dropped JOINTLY during tx training (the "
                         "vsini analogue of activity's lamost). Joint because "
                         "both natively measure vsini and the eval removes both; "
                         "dropping one at a time is a train/eval mismatch.")
    ap.add_argument("--tx-modality-dropout-p", type=float, default=0.5,
                    help="train-time joint dropout probability (0 = the vanilla "
                         "control arm, matching the runner's p00 pass)")
    ap.add_argument("--tx-test-dropout-modalities", default="apogee,galah",
                    help="modalities removed at EVAL on the same trained model, "
                         "giving R2_drop (the no-spectra number)")
    ap.add_argument("--tx-test-dropout-p", type=float, default=1.0)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--tx-dropout", type=float, default=0.1)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--gaia-aux", dest="gaia_aux", action="store_true")
    ap.add_argument("--kinematics-aux", dest="kinematics_aux", action="store_true")
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    help="skip the assert that our test rows == the runner's "
                         "dumped vsini test rows")
    ap.add_argument("--pred-tag", default="vsini_mdrop_p50",
                    help="runner --output-tag whose prediction CSVs the split "
                         "verification compares against")
    ap.add_argument("--population", choices=["aligned", "full"], default="aligned",
                    help="must match the runner (aligned = its dataset mode)")
    # xgboost (same defaults as param_benchmark / age_gyro_benchmark)
    ap.add_argument("--xgb-max-depth", type=int, default=6)
    ap.add_argument("--xgb-n-estimators", type=int, default=3000)
    ap.add_argument("--xgb-learning-rate", type=float, default=0.03)
    ap.add_argument("--xgb-subsample", type=float, default=0.8)
    ap.add_argument("--xgb-colsample", type=float, default=0.8)
    ap.add_argument("--xgb-min-child-weight", type=float, default=5.0)
    ap.add_argument("--xgb-reg-lambda", type=float, default=1.0)
    ap.add_argument("--xgb-early-stopping-rounds", dest="xgb_esr", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for the train/cal/test split; default = --seed (the "
                         "published behaviour). Pin to 42 to vary only the head's "
                         "init/val carve across seeds (activity_xgb pins its split at 42).")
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
    ap.add_argument("--extra-ids-npz", type=Path, default=None,
                    help="npz (star_ids) of PREDICT-ONLY stars: extracted alongside the "
                         "labelled set (pass a fresh --raw-cache), removed from train/cal/"
                         "test even when they carry a label, scored by the tx arms with and "
                         "without spectra -> predictions_extra__<split>__<arm>.csv. Changes "
                         "the split, so pair with --no-verify.")
    args = ap.parse_args()
    # Set once, printed, and reflected in the out-dir below so a shared_mean run
    # can never be mistaken for a published 'both' run.
    _AT.TOKEN_MODE = args.token_mode
    print(f"[token-mode] {args.token_mode}"
          + ("" if args.token_mode == "both"
             else "  -- shared stream ONLY (modality-mean, 64 d); "
                  "NOT capacity-matched to 'both'"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = json.load(open(args.run_dir / "config.json"))
    master_path = cfg["master_path"]

    labelled = _vsini_labelled_ids()
    print(f"[label] {len(labelled):,} stars with a finite log_vsini label")
    extra_ids: set[int] = set()
    if args.extra_ids_npz is not None:
        extra_ids = set(int(s) for s in np.load(args.extra_ids_npz, allow_pickle=True)["star_ids"])
        labelled = set(labelled) | extra_ids
        print(f"[extra] {len(extra_ids):,} predict-only ids added to the extraction set")
    raw_cache = args.raw_cache or (args.run_dir / "vsini_raw_tokens.npz")
    raw = extract_raw_param(args.run_dir, args.checkpoint, raw_cache, labelled,
                            args.extract_batch_size, args.num_workers,
                            mode=args.population)
    store = RawStore(raw, device, resident="cpu")
    star_ids = store.star_ids

    lab = load_vsini(star_ids)
    y = np.asarray(lab["y"], dtype=float)
    print(f"[target] log_vsini: {int(np.isfinite(y).sum()):,} finite of "
          f"{len(star_ids):,} extracted (median {np.nanmedian(y):.3f})")

    # eval-time aux side-channels, in the runner's order (gaia then kinematics)
    aux_extra = None
    aux_names: list[str] = []
    if args.gaia_aux:
        gx = load_gaia_aux(star_ids, master_path)
        aux_extra = gx["X"].astype(np.float32)
        aux_names += list(gx["feature_names"])
    if args.kinematics_aux:
        kx = load_kinematics_aux(star_ids)
        aux_extra = (kx["X"].astype(np.float32) if aux_extra is None else
                     np.concatenate([aux_extra, kx["X"].astype(np.float32)], axis=1))
        aux_names += list(kx["feature_names"])
    if aux_extra is not None:
        print(f"[aux] eval-aux dim={aux_extra.shape[1]}: {aux_names}")

    arms_req = [a.strip() for a in args.arms.split(",") if a.strip()]
    mods = list(store.mods)
    arms: list[tuple[str, object]] = []          # (arm_tag, modality|None|"zi"|"tx")
    if "unimodal" in arms_req:
        arms.append(("uni_aux", None))
        arms += [(f"uni_{m}", m) for m in mods]
    arms += [(a, "zi") for a in arms_req if a == "zi_xgb"]
    tx_arms = [a for a in arms_req if a in ("frozen_tx", "unfrozen_tx", "zi_tx")]

    # the tx arms need the alignment module itself (the backbone is what unfreezes)
    module = None
    if set(tx_arms) - {"zi_tx"}:  # zi_tx reads raw z_i, no alignment module
        from multimodal_alignment.evaluation.evaluate_alignment import \
            _build_module_from_checkpoint
        dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
        ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu",
                          weights_only=False)
        # attach_v1_backbone_shim: no-op where a real DualStreamBackbone exists
        # (astro_perceiver). On the backbone-free encoders (align_vanilla_*,
        # align_naive_vicreg/jepa) latent_backbone is None and this path would
        # AttributeError; the shim exposes the shared/residual heads instead.
        module = _build_module_from_checkpoint(
            ckpt, dims, device, attach_v1_backbone_shim=True)
        module.eval()
        print(f"[tx] module loaded for arms {tx_arms} "
              f"(d_shared={module.config.d_shared}, d_res={module.config.d_res})")
    _split_list = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    tx_drop = _split_list(args.tx_dropout_modalities)
    tx_tdrop = _split_list(args.tx_test_dropout_modalities)
    arms += [(a, "tx") for a in tx_arms]

    out_dir = args.out_dir or (args.run_dir / "vsini_xgb")
    if args.token_mode != "both":
        out_dir = out_dir.with_name(out_dir.name + "_sharedmean")
        print(f"[token-mode] out-dir tagged -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    eligible = np.flatnonzero(np.isfinite(y))
    extra_rows = (np.flatnonzero(np.isin(star_ids, np.fromiter(extra_ids, np.int64)))
                  if extra_ids else np.array([], dtype=int))
    if len(extra_rows):  # predict-only: a labelled extra star must never reach train/cal/test
        n_lab = int(np.isfinite(y[extra_rows]).sum())
        eligible = np.setdiff1d(eligible, extra_rows)
        print(f"[extra] {len(extra_rows):,} extra rows extracted ({n_lab:,} carry a pipeline "
              f"label, withheld from training); eligible now {len(eligible):,}")
    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    rows = []
    split_seed = args.seed if args.split_seed is None else args.split_seed

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if split == "full":
            tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, split_seed)
        elif split == "clean":
            tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids,
                                                  0.15, split_seed)
        else:
            raise SystemExit(f"unknown split {split!r}")
        print(f"\n=== {split} split === eligible={len(eligible):,} "
              f"n_tr={len(tr):,} n_cal={len(cal):,} n_te={len(te):,}")
        if args.verify:
            ref = (args.run_dir / f"fine_tune_predictions_{args.pred_tag}"
                   / f"vsini__{split}.csv")
            if not ref.exists():
                raise SystemExit(
                    f"--verify: runner prediction dump not found: {ref} "
                    f"(pass --no-verify to skip, or --pred-tag)")
            ref_ids = set(pd.read_csv(ref, usecols=["gaia_source_id"])
                          ["gaia_source_id"].astype("int64").tolist())
            ours = set(int(s) for s in star_ids[te])
            if ref_ids != ours:
                raise SystemExit(
                    f"--verify FAILED for {split}: test rows differ from the "
                    f"runner ({len(ours)} here vs {len(ref_ids)} there, "
                    f"{len(ours & ref_ids)} shared) — the arms would NOT be "
                    f"comparable. Population/label/split drift.")
            print(f"[verify] {split}: test rows identical to the runner's "
                  f"{ref.name} ({len(ours):,} stars)")

        w = np.ones(len(tr), dtype=np.float32)
        yt = y[te]
        for arm_tag, m in arms:
            t0 = time.time()
            if m == "tx":
                p = args.tx_modality_dropout_p
                tag = f"{arm_tag}_mdrop{int(round(p * 100)):02d}"
                print(f"\n########## arm={tag} ({split}) "
                      f"joint-drop={tx_drop} p={p} ##########")
                te_run = np.concatenate([te, extra_rows]) if len(extra_rows) else te
                yp, q_cqr, info = train_tx_activity(
                    store, module, y, tr, cal, te_run,
                    freeze_backbone=(arm_tag != "unfrozen_tx"), w_tr=w,
                    zi_direct=(arm_tag == "zi_tx"),
                    drop_mod=tx_drop, drop_p=p,
                    d_model=args.d_model, n_heads=args.n_heads,
                    n_layers=args.n_layers, ffn=args.ffn, dropout=args.tx_dropout,
                    lr_head=args.lr_head, lr_backbone=args.lr_backbone,
                    weight_decay=args.weight_decay, batch_size=args.batch_size,
                    max_epochs=args.max_epochs, patience=args.patience,
                    val_frac=0.1, seed=args.seed, device=device,
                    test_drop_mod=tx_tdrop, test_drop_p=args.tx_test_dropout_p)
                n_features = 0
                if len(extra_rows):  # trailing rows are the predict-only stars
                    n = len(te); xq = q_cqr[n:]; yp, q_cqr = yp[:n], q_cqr[:n]
                    xd = {"gaia_source_id": star_ids[extra_rows], "split": split, "arm": tag,
                          "log_vsini_pipeline": y[extra_rows], "log_vsini_pred": xq[:, 2],
                          "q025": xq[:, 0], "q16": xq[:, 1], "q50": xq[:, 2], "q84": xq[:, 3], "q975": xq[:, 4]}
                    if "yp_drop" in info:
                        xd["log_vsini_pred_drop"] = info["yp_drop"][n:]
                        xq_d = info["q_cqr_drop"][n:]; xd["q16_drop"], xd["q84_drop"] = xq_d[:, 1], xq_d[:, 3]
                        info["yp_drop"], info["q_cqr_drop"] = info["yp_drop"][:n], info["q_cqr_drop"][:n]
                    pd.DataFrame(xd).to_csv(out_dir / f"predictions_extra__{split}__{tag}.csv", index=False)
                    print(f"  [extra] wrote {len(extra_rows):,} predict-only rows -> predictions_extra__{split}__{tag}.csv")
                arm_tag = tag
            else:
                X = (zi_flat(store, aux_extra) if m == "zi"
                     else modality_flat(store, m, aux_extra))
                print(f"\n########## arm={arm_tag} ({split}) X={X.shape} ##########")
                yp, q_cqr, info = fit_xgb(
                    X, y, tr, cal, te, sample_weight=w,
                    max_depth=args.xgb_max_depth,
                    n_estimators=args.xgb_n_estimators,
                    learning_rate=args.xgb_learning_rate,
                    subsample=args.xgb_subsample, colsample=args.xgb_colsample,
                    min_child_weight=args.xgb_min_child_weight,
                    reg_lambda=args.xgb_reg_lambda,
                    early_stopping_rounds=args.xgb_esr, val_frac=0.1,
                    seed=args.seed, device=device)
                n_features = int(X.shape[1])
                del X
            res = score_regression(yt, yp, q_cqr)
            if "yp_drop" in info:
                # the no-spectra number, SAME trained model, both spectra removed
                d = score_regression(yt, info["yp_drop"], info["q_cqr_drop"])
                res.update({f"{k}_drop": v for k, v in d.items()
                            if k != "n_test"})
                res["test_dropout_modality"] = info["test_dropout_modality"]
                res["test_dropout_p"] = info["test_dropout_p"]
            if "stopped_epoch" in info:
                res.update(stopped_epoch=info["stopped_epoch"],
                           best_val_pinball=info["best_val_pinball"],
                           frozen=info["frozen"],
                           modality_dropout_p=info["modality_dropout_p"],
                           dropout_modalities=",".join(tx_drop))
            pf = (1.0 if m in (None, "zi", "tx")
                  else float(store.mask[m].float().mean()))
            res.update(arm=arm_tag, split=split,
                       modality=("aux" if m is None else
                                 "all" if m in ("zi", "tx") else m),
                       present_frac=round(pf, 4), n_features=n_features,
                       n_estimators_best=info.get("n_estimators_best", 0),
                       device=info.get("device", device.type),
                       fit_s=round(time.time() - t0, 1))
            pd.DataFrame([res]).to_csv(
                out_dir / f"summary__{split}__{arm_tag}.csv", index=False)
            drop_txt = (f" | R²_drop={res['R2_drop']:.4f} "
                        f"MAE_drop={res['MAE_drop']:.4f}"
                        if "R2_drop" in res else "")
            print(f"  [{arm_tag:22}] R²={res['R2']:.4f} MAE={res['MAE']:.4f} "
                  f"cov95={res['coverage95']:.3f}{drop_txt} ({res['fit_s']}s)")
            if args.dump_predictions:
                dd = {
                    "gaia_source_id": star_ids[te], "split": split, "arm": arm_tag,
                    "log_vsini_true": yt, "log_vsini_pred": yp,
                    "residual": yp - yt,
                    "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
                    "q84": q_cqr[:, 3], "q975": q_cqr[:, 4],
                }
                if "yp_drop" in info:
                    dd["log_vsini_pred_drop"] = info["yp_drop"]
                    dd["residual_drop"] = info["yp_drop"] - yt
                pd.DataFrame(dd).to_csv(
                    out_dir / f"predictions__{split}__{arm_tag}.csv", index=False)
            rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "vsini_xgb_summary.csv", index=False)
    (out_dir / "vsini_xgb_summary.json").write_text(json.dumps(
        {"run_dir": str(args.run_dir), "checkpoint": args.checkpoint,
         "population": args.population, "gaia_aux": args.gaia_aux,
         "kinematics_aux": args.kinematics_aux, "aux_names": aux_names,
         "seed": args.seed, "rows": rows}, indent=2, default=float))
    print("\n===== vsini unimodal / zi readout summary =====")
    show = [c for c in ["arm", "split", "modality", "present_frac", "R2", "MAE",
                        "R2_drop", "MAE_drop",
                        "RMSE", "spearman", "coverage95", "n_test"]
            if c in df.columns]
    pd.set_option("display.width", 200)
    print(df[show].sort_values(["split", "R2"], ascending=[True, False])
          .round(4).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")


if __name__ == "__main__":
    main()
