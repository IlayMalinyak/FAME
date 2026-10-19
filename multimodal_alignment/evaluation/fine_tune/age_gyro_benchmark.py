"""Gyro-only AGE benchmark on the astro_perceiver encoder.

A *benchmark* fine-tune designed to be directly comparable to prior
gyrochronology work (the reference recipe is
``multimodal_alignment/finetune_age_example_athena.py`` ::
``create_train_test_dfs``): predict ``log10(age / Gyr)`` from the gyro-only age
table ``ages_dataset_gyro.csv`` with a **freeze/unfreeze x XGBoost/transformer**
arm sweep, where EVERY arm shares ONE seeded train / val / test split so the
numbers are mutually comparable.

Split (athena protocol, exactly):
  * ``train_test_split(test_size=0.2, random_state=42)``  -> 80% train / 20% rest
  * the 20% rest is halved ``train_test_split(test_size=0.5, random_state=42)``
    -> 10% val / 10% test
  * **val = the CQR calibration set** (athena calibrates the conformal bands on
    the validation fold), **test = the held-out benchmark** scored in the
    summary. Early-stopping uses an internal fold carved from train.

PLAIN protocol (to match prior work): NO young-density upsampling, NO open-
cluster loss boost, NO pre-main-sequence age cut. (The gyro Kepler-field sample
carries no open-cluster members, so the reweighting knobs of ``age_transformer``
would be near-no-ops here anyway.) The reweighting/PMS knobs are still exposed
so a reweighted second pass can be requested, but they default OFF.

Arms (the four requested by the freeze/unfreeze x xgb/transformer matrix):
  * ``zi_xgb``     — XGBoost on the raw per-modality encoder outputs z_i.
  * ``frozen_xgb`` — XGBoost on the FROZEN DualStreamBackbone (bottleneck)
    features (shared + residual per modality).
  * ``frozen_tx``  — transformer head on top of the FROZEN backbone.
  * ``unfrozen_tx``— transformer head + the backbone fine-tuned end-to-end (the
    per-modality encoders stay frozen — their outputs are the cached z_i).

Outputs (``--out-dir``, default ``<run_dir>/age_gyro_benchmark``):
  * ``age_gyro_benchmark_summary.csv`` / ``.json`` — one row per arm, all metrics.
  * ``predictions_age_gyro_<arm>.csv`` — per-star test predictions (one file per
    arm) + a consolidated ``predictions_age_gyro_all.csv`` (every arm stacked).
  * ``truth_vs_pred__<arm>.png`` — log-age scatter with the calibrated 95% band.

    python -m multimodal_alignment.evaluation.fine_tune.age_gyro_benchmark \
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
        --gaia-aux --kinematics-aux --dump-predictions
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
from multimodal_alignment.evaluation.fine_tune import runner as R
from multimodal_alignment.evaluation.fine_tune import flex_dropout as FD
from multimodal_alignment.evaluation.fine_tune.datasets import (
    atomic_savez,
    load_gaia_aux, load_kinematics_aux, load_age,
)
from multimodal_alignment.evaluation.fine_tune.age_regime_split import (
    QUANTILES, cqr_adjust, r2,
)
from multimodal_alignment.evaluation.fine_tune.age_transformer import (
    RawStore, AgeTransformer, train_predict, extract_raw, zi_equiv_config,
    unfrozen_tx_n_trainable,
)
from multimodal_alignment.evaluation.fine_tune.age_xgb import (
    build_features, fit_xgb,
)
from multimodal_alignment.evaluation.fine_tune import age_transformer as _AT

# The gyro-only age table (TARS/Bouma+Angus gyrochronology). Keyed by Kepler ID
# (KID); the alignment master provides the KID -> gaia_source_id bridge.
GYRO_CSV = Path("/home/ilay.kamai/work/lightPred/tables/ages_dataset_gyro.csv")


# --------------------------------------------------------------------------- #
# 0. gyro label table — KID -> gaia_source_id (via master) -> log10(age)
# --------------------------------------------------------------------------- #
def gyro_label_table(master_path: str, gyro_csv: Path = GYRO_CSV) -> pd.DataFrame:
    """Return a per-gaia table [gaia_source_id, KID, log_age, age_gyr, age_error,
    age_ref] for every gyro-aged Kepler star that the master can map to a Gaia
    DR3 source id. The master is the authoritative KID<->gaia bridge (the gyro
    CSV's own ``Gaia``/``dr3_source_id`` columns are sparse/mixed-release)."""
    g = pd.read_csv(gyro_csv, low_memory=False)
    g = g[g["final_age"].notna() & g["age_error"].notna()].copy()
    g["KID"] = pd.to_numeric(g["KID"], errors="coerce")
    g = g[g["KID"].notna()]
    g["KID"] = g["KID"].astype("int64")
    g = g[g["final_age"] > 0]
    g = g.drop_duplicates("KID", keep="first")

    m = pd.read_parquet(master_path, columns=["gaia_source_id", "KID"])
    m = m[m["KID"].notna()].copy()
    m["KID"] = m["KID"].astype("int64")
    m = m.drop_duplicates("KID", keep="first")

    j = g.merge(m, on="KID", how="inner")
    j = j.drop_duplicates("gaia_source_id", keep="first")
    out = pd.DataFrame({
        "gaia_source_id": j["gaia_source_id"].astype("int64").values,
        "KID": j["KID"].astype("int64").values,
        "age_gyr": j["final_age"].astype(float).values,
        "age_error": j["age_error"].astype(float).values,
        "age_ref": j["age_ref"].astype(str).values,
    })
    out["log_age"] = np.log10(out["age_gyr"].values)
    return out


def load_gyro(star_ids: np.ndarray, table: pd.DataFrame) -> dict:
    """Align the gyro labels to ``star_ids`` (gaia_source_id), NaN where absent.
    Mirrors the ``datasets.load_age`` return contract (``y`` = log10 age, plus a
    ``meta`` with per-star ``age_ref`` / ``KID`` / ``age_gyr``)."""
    sids = np.asarray(star_ids, dtype=np.int64)
    s_y = pd.Series(table["log_age"].values, index=table["gaia_source_id"].values)
    s_y = s_y[~s_y.index.duplicated(keep="first")]
    y = pd.Series(sids).map(s_y).to_numpy(dtype=float)

    def _map(col, fill, dtype):
        s = pd.Series(table[col].values, index=table["gaia_source_id"].values)
        s = s[~s.index.duplicated(keep="first")]
        return pd.Series(sids).map(s).fillna(fill).to_numpy(dtype=dtype)

    return {"y": y, "kind": "regression", "target_name": "log_age_Gyr",
            "source": "ages_dataset_gyro",
            "meta": {"age_ref": _map("age_ref", "", object),
                     "KID": _map("KID", -1, "int64"),
                     "age_gyr": _map("age_gyr", np.nan, float),
                     "age_error": _map("age_error", np.nan, float)}}


# --------------------------------------------------------------------------- #
# 1. raw per-modality token extraction (GPU, cached once) — gyro-labelled stars.
#    Mirrors age_transformer.extract_raw but filters by the GYRO label set so the
#    population is gyro-aged-and-aligned (a different set than the TARS cache).
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_raw_gyro(run_dir: Path, checkpoint: str, cache: Path,
                     gyro_gaia: set[int], batch_size: int, num_workers: int,
                     mode: str = "aligned", master_path: str | None = None,
                     cache_dirs: dict | None = None, kinematics_path: str | None = None):
    """``mode``/``master_path`` default to the historical behaviour (the run's
    min2 master in ``aligned`` mode = stars with >=2 modalities). Pass
    ``mode="aligned_min1"`` + the min1 master to admit single-modality stars
    (the no-gyro age set needs it: most WD+MS companions are Gaia-only)."""
    if cache.exists():
        print(f"[raw] cache hit: {cache}")
        return np.load(cache, allow_pickle=True)
    cfg = json.load(open(run_dir / "config.json"))
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"],
        master_path=master_path or cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode=mode,
        modalities=cfg.get("modalities"), cache_dirs=cache_dirs or cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
        kinematics_path=kinematics_path,
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)
    lab = np.array([int(k) in gyro_gaia for k in all_kids], dtype=bool)
    labelled_idx = np.flatnonzero(lab).tolist()
    print(f"[raw] {len(labelled_idx)} gyro-labelled aligned stars "
          f"(of {len(all_kids)} aligned; {len(gyro_gaia)} gyro-aged in master)")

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
    atomic_savez(cache, **out)
    print(f"[raw] cached -> {cache}")
    return np.load(cache, allow_pickle=True)


# --------------------------------------------------------------------------- #
# 2. flat z_i feature matrix (for the zi_xgb arm) — raw per-modality outputs.
# --------------------------------------------------------------------------- #
def zi_flat(store: RawStore, aux_extra: np.ndarray | None) -> np.ndarray:
    """Flatten raw masked z_i + aux into [N, D]. Unlike the binarity gold task,
    here train and test are a single stratified split with identical modality
    statistics, so a per-modality presence bit IS informative and is appended."""
    cols = []
    for m in store.mods:
        mm = store.mask[m].float().numpy()[:, None]
        cols.append(store.z[m].float().numpy() * mm)
    cols.append(np.stack([store.mask[m].float().numpy() for m in store.mods], axis=1))
    cols.append(store.aux.float().numpy())
    if aux_extra is not None:
        cols.append(aux_extra)
    return np.concatenate(cols, axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# 2b. UNIMODAL feature — a single modality's masked z_i + its presence bit +
# encoder aux + optional gaia/kinematics aux (the shared conditioning channel).
# ``m=None`` builds the aux-only baseline (condition with no modality embedding).
# --------------------------------------------------------------------------- #
def modality_flat(store: RawStore, m, aux_extra: np.ndarray | None) -> np.ndarray:
    cols = []
    if m is not None:
        mm = store.mask[m].float().numpy()[:, None]
        cols.append(store.z[m].float().numpy() * mm)
        cols.append(mm)                                  # single presence bit
    cols.append(store.aux.float().numpy())
    if aux_extra is not None:
        cols.append(aux_extra)
    return np.concatenate(cols, axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. regression metrics on the held-out test fold (benchmark-comparable).
# --------------------------------------------------------------------------- #
def to_age_gyr(v: np.ndarray, target_space: str, age_norm: float) -> np.ndarray:
    """Model-space value -> age in Gyr. ``log10`` is our native target;
    ``linear_norm`` is the DESA/prior-work convention ``final_age / age_norm``
    (age_norm = 11 Gyr) -- see --target-space."""
    return (np.asarray(v, dtype=float) * age_norm if target_space == "linear_norm"
            else 10.0 ** np.asarray(v, dtype=float))


def score_regression(yt: np.ndarray, yp: np.ndarray, q_cqr: np.ndarray,
                     age_true_gyr: np.ndarray, target_space: str = "log10",
                     age_norm: float = 11.0) -> dict:
    """All-fold regression metrics. ``yt``/``yp`` are in MODEL space (log10(age/Gyr)
    by default, or age/age_norm when ``target_space='linear_norm'``); ``q_cqr`` is
    the calibrated band; ``age_true_gyr`` = linear truth for the prior-work
    10%-accuracy metric (|age_pred-age_true|/age_true < 0.1).
    🔑 ``MAE_dex`` is ALWAYS reported in dex and ``MAE_age_gyr`` always in Gyr,
    whichever space the model was trained in, so the two are comparable."""
    from scipy.stats import spearmanr
    err = yp - yt
    age_pred_gyr = to_age_gyr(yp, target_space, age_norm)
    if target_space == "linear_norm":
        # metrics that are defined in dex must be computed from the ages
        pos = (age_pred_gyr > 0) & (age_true_gyr > 0)
        err = np.where(pos, np.log10(np.where(pos, age_pred_gyr, 1.0))
                       - np.log10(np.where(pos, age_true_gyr, 1.0)), np.nan)
        err = err[np.isfinite(err)]
    cov68 = float(np.mean((yt >= q_cqr[:, 1]) & (yt <= q_cqr[:, 3])))
    cov95 = float(np.mean((yt >= q_cqr[:, 0]) & (yt <= q_cqr[:, 4])))
    acc10 = float(np.mean(np.abs(age_pred_gyr - age_true_gyr) < 0.1 * age_true_gyr))
    rho = float(spearmanr(yt, yp).correlation) if len(yt) > 2 else float("nan")
    return {
        "n_test": int(len(yt)),
        "R2": float(r2(yt, yp)),
        "MAE_dex": float(np.mean(np.abs(err))),
        "RMSE_dex": float(np.sqrt(np.mean(err ** 2))),
        "bias_dex": float(np.mean(err)),
        "MAE_age_gyr": float(np.mean(np.abs(age_pred_gyr - age_true_gyr))),
        # prior-work (DESA finetune_age.py) reports the mean |err| in NORMALISED
        # age units, i.e. Gyr / age_norm. Emitted so the two can be read directly.
        "MAE_age_norm": float(np.mean(np.abs(age_pred_gyr - age_true_gyr)) / age_norm),
        "target_space": target_space,
        "acc_10pct": acc10,
        "spearman": rho,
        "coverage68": cov68,
        "coverage95": cov95,
        "mean_w68": float(np.mean(q_cqr[:, 3] - q_cqr[:, 1])),
        "mean_w95": float(np.mean(q_cqr[:, 4] - q_cqr[:, 0])),
    }


def plot_truth_vs_pred(arm, yt, yp, q_cqr, out: Path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    # CQR offsets can cross the median -> clip so errorbar never sees negatives
    lo = np.maximum(q_cqr[:, 2] - q_cqr[:, 0], 0.0)
    hi = np.maximum(q_cqr[:, 4] - q_cqr[:, 2], 0.0)
    ax.errorbar(yt, yp, yerr=np.vstack([lo, hi]), fmt="o", ms=2.5, alpha=0.25,
                elinewidth=0.4, color="#1f77b4", ecolor="#9ecae1")
    lim = [min(yt.min(), yp.min()) - 0.1, max(yt.max(), yp.max()) + 0.1]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="log10(age) true", ylabel="log10(age) pred",
           title=f"{arm}  R²={r2(yt, yp):.3f}  MAE={np.mean(np.abs(yp-yt)):.3f} dex")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="raw per-modality token cache (.npz); default <run_dir>/age_raw_tokens_gyro.npz")
    ap.add_argument("--gyro-csv", type=Path, default=GYRO_CSV)
    # ---- prior-work (DESA finetune_age.py) replication switches --------------
    # Defaults reproduce THIS benchmark's historical behaviour exactly; set them
    # to match /home/ilay.kamai/work/DESA/finetune_age.py when the number
    # has to be comparable to that paper.
    ap.add_argument("--target-space", choices=["log10", "linear_norm"],
                    default="log10",
                    help="log10 = our native target, log10(age/Gyr). linear_norm = "
                         "the prior-work convention `final_age / --age-norm` (they "
                         "regress LINEAR age, which weights absolute rather than "
                         "relative error and changes the fit across 0.06-12 Gyr).")
    ap.add_argument("--age-norm", type=float, default=11.0,
                    help="divisor for --target-space linear_norm (prior work: 11 Gyr)")
    ap.add_argument("--require-modalities", default="",
                    help="comma list of modalities that must ALL be present, e.g. "
                         "'lamost,kepler_lc' to reproduce the prior-work population "
                         "(their sample is the LAMOST x Kepler crossmatch inner-"
                         "joined to the gyro ages, not the whole aligned master).")
    ap.add_argument("--arms", default="zi_xgb,frozen_xgb,frozen_tx,unfrozen_tx",
                    help="comma list subset of zi_xgb,frozen_xgb,frozen_tx,"
                         "unfrozen_tx,zi_tx,zi_unfrozen_equiv. The default is "
                         "the PUBLISHED four so existing runs reproduce; the two "
                         "zi_* transformer arms are opt-in.")
    ap.add_argument("--zi-equiv-params", dest="zi_equiv_params", type=int,
                    default=0,
                    help="trainable-param target for the zi_unfrozen_equiv arm. "
                         "0 (default) = measure THIS task's unfrozen_tx count "
                         "exactly; do not hardcode it, age uses a 2-layer head "
                         "and activity a 4-layer one. "
                         "arm answers 'is it the alignment or just the budget?'. "
                         "(n_layers, ffn) are SEARCHED to hit it -- see "
                         "age_transformer.zi_equiv_config.")
    ap.add_argument("--unimodal", action="store_true",
                    help="UNIMODAL benchmark: ignore --arms and run one XGB per "
                         "single modality (+ an aux-only baseline), each seeing ONLY "
                         "that modality's z_i plus the shared aux condition.")
    ap.add_argument("--full-ages", dest="full_ages", action="store_true",
                    help="use the FULL multi-catalog consensus ages "
                         "(datasets.load_age, reliable ages_dataset) over the whole "
                         "age-labelled aligned population, instead of the gyro-only "
                         "Kepler-field subset. Extracts/shares age_raw_tokens.npz.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-mode", dest="split_mode",
                    choices=["athena", "full_cal"], default="athena",
                    help="athena (default): 80/10/10 train/cal/test via nested "
                         "train_test_split. full_cal: the age_transformer 'full' "
                         "split R._split_full_with_cal(eligible, 0.2, 0.15, seed) "
                         "= 20%% test / 15%% cal / 65%% train — use this (with the "
                         "SAME --raw-cache and --min-age-myr) to reproduce the "
                         "EXACT test set of an age_transformer 'full' run.")
    # eval-time aux side-channels (joined to the flat features + transformer aux)
    ap.add_argument("--gaia-aux", dest="gaia_aux", action="store_true")
    ap.add_argument("--kinematics-aux", dest="kinematics_aux", action="store_true")
    # PLAIN protocol by default (benchmark-comparable); knobs exposed for a
    # reweighted second pass but OFF by default.
    ap.add_argument("--density-alpha", type=float, default=0.0,
                    help="young 1/density upsample exponent (0 = plain/off)")
    ap.add_argument("--cluster-weight", type=float, default=1.0,
                    help="open-cluster member loss boost (1.0 = off; gyro set has none)")
    ap.add_argument("--val-weighted", action="store_true",
                    help="early-stop on the density/cluster-WEIGHTED validation "
                         "pinball instead of the plain mean. The unweighted "
                         "criterion is blind to the young tail (<100 Myr is 0.4%% "
                         "of the val fold but ~40%% of open-cluster members), which "
                         "is why the open-cluster result tracks stopped_epoch "
                         "(Spearman 0.90) rather than the encoder. Off by default.")
    ap.add_argument("--min-age-myr", type=float, default=0.0,
                    help="drop stars younger than this (0 = no PMS cut)")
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
                    help="persist each tx arm's fitted head (weights + y-norm "
                         "+ CQR calibration fold) to <out-dir>/head_<arm>/ so "
                         "later evaluations load-and-predict instead of "
                         "retraining (age_transformer.load_fitted_head)")
    FD.add_flex_args(ap)
    args = ap.parse_args()
    # Set once, printed, and reflected in the out-dir below so a shared_mean run
    # can never be mistaken for a published 'both' run.
    _AT.TOKEN_MODE = args.token_mode
    print(f"[token-mode] {args.token_mode}"
          + ("" if args.token_mode == "both"
             else "  -- shared stream ONLY (modality-mean, 64 d); "
                  "NOT capacity-matched to 'both'"))

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = json.load(open(args.run_dir / "config.json"))
    master_path = cfg["master_path"]

    # --- label source + the gaia set to extract on ---------------------------
    if args.full_ages:
        # FULL multi-catalog consensus ages (datasets.load_age, the reliable
        # ages_dataset subset) over the WHOLE age-labelled aligned population —
        # not the gyro-only Kepler-field subset. extract_raw extracts exactly the
        # load_age-finite stars; shares the age_raw_tokens.npz cache w/ age_xgb.
        raw_cache = args.raw_cache or (args.run_dir / "age_raw_tokens.npz")
        raw = extract_raw(args.run_dir, args.checkpoint, raw_cache,
                          args.extract_batch_size, args.num_workers)
        store = RawStore(raw, device); star_ids = store.star_ids
        age = load_age(star_ids)
        y = np.asarray(age["y"], dtype=float)
        age_gyr = 10.0 ** y
        age_ref = np.asarray(age["meta"].get("age_consensus_source",
                                             np.array([""] * len(star_ids))), dtype=object)
        kid = np.full(len(star_ids), -1, dtype=np.int64)  # no KID for the full set
        print(f"[full-ages] {int(np.isfinite(y).sum())} consensus-aged aligned stars "
              f"(source={age['source']})")
    else:
        table = gyro_label_table(master_path, args.gyro_csv)
        print(f"[gyro] {len(table)} gyro-aged stars mapped to gaia (of the CSV); "
              f"age_ref={dict(pd.Series(table['age_ref']).value_counts())}")
        gyro_gaia = set(int(s) for s in table["gaia_source_id"].values)
        raw_cache = args.raw_cache or (args.run_dir / "age_raw_tokens_gyro.npz")
        raw = extract_raw_gyro(args.run_dir, args.checkpoint, raw_cache, gyro_gaia,
                               args.extract_batch_size, args.num_workers)
        store = RawStore(raw, device); star_ids = store.star_ids
        age = load_gyro(star_ids, table)
        y = np.asarray(age["y"], dtype=float)
        age_gyr = np.asarray(age["meta"]["age_gyr"], dtype=float)
        age_ref = np.asarray(age["meta"]["age_ref"], dtype=object)
        kid = np.asarray(age["meta"]["KID"], dtype=np.int64)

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

    # --- population filter: prior-work replication ---------------------------
    # DESA finetune_age.py builds its sample as the LAMOST x Kepler crossmatch
    # INNER-joined to ages_dataset_gyro.csv, so every star has BOTH a LAMOST
    # spectrum and a Kepler light curve. Our aligned master is broader, so a
    # like-for-like number needs --require-modalities lamost,kepler_lc.
    if args.require_modalities:
        want = [m.strip() for m in args.require_modalities.split(",") if m.strip()]
        missing = [m for m in want if m not in store.mods]
        if missing:
            raise SystemExit(f"[population] FATAL: --require-modalities {missing} "
                             f"not among cached modalities {store.mods}")
        pres = np.ones(len(star_ids), dtype=bool)
        for m in want:
            pres &= store.mask[m].numpy().astype(bool)
        n_before = int(np.isfinite(y).sum())
        y = np.where(pres, y, np.nan)
        print(f"[population] --require-modalities {want}: "
              f"{int((pres & np.isfinite(y)).sum())} of {n_before} labelled stars kept")

    # --- ONE shared split (athena protocol), reused by every arm -------------
    pms_z = np.log10(args.min_age_myr / 1e3) if args.min_age_myr > 0 else -np.inf
    eligible = np.flatnonzero(np.isfinite(y) & (y >= pms_z))
    n_drop = int((np.isfinite(y) & (y < pms_z)).sum())

    # --- target space --------------------------------------------------------
    # 🔑 Applied AFTER the min-age cut (which is defined in log space). Prior work
    # regresses LINEAR age/11; we default to log10(age/Gyr). This is not cosmetic:
    # linear-space training weights absolute error, so it down-weights the young
    # stars that dominate a log-space fit.
    if args.target_space == "linear_norm":
        y = age_gyr / args.age_norm
        print(f"[target] linear_norm: y = age_Gyr / {args.age_norm} "
              f"(prior-work convention), range "
              f"{np.nanmin(y[eligible]):.4f}-{np.nanmax(y[eligible]):.4f}")
    else:
        print("[target] log10(age/Gyr) (native)")
    if args.split_mode == "full_cal":
        # EXACT age_transformer 'full' split: 20% test / 15% cal / 65% train,
        # both fractions of the full eligible set (so the test set is identical
        # to an age_transformer --split full run on the SAME cache + min-age cut).
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, args.seed)
        _layout = "65/15/20 (full_cal)"
    else:
        tr, rest = train_test_split(eligible, test_size=0.2, random_state=args.seed)
        cal, te = train_test_split(rest, test_size=0.5, random_state=args.seed)
        _layout = "80/10/10 (athena)"
    tr = np.asarray(tr); cal = np.asarray(cal); te = np.asarray(te)
    print(f"[split] eligible={len(eligible)} (dropped {n_drop} <{args.min_age_myr:.0f}Myr) "
          f"-> train={len(tr)} val/cal={len(cal)} test={len(te)} "
          f"({_layout}, seed={args.seed})")
    _te_gyr = to_age_gyr(y[te], args.target_space, args.age_norm)
    print(f"[split] test age range {_te_gyr.min():.2f}-{_te_gyr.max():.2f} Gyr, "
          f"median {np.median(_te_gyr):.2f}")

    # cluster membership: the gyro Kepler-field set carries none; the full-ages
    # set exposes cluster_id via the load_age meta (required for a non-no-op
    # --cluster-weight).
    if args.full_ages:
        cl = np.asarray(age["meta"].get("cluster_id",
                                        np.array([""] * len(star_ids))), dtype=object)
        is_member = np.array([bool(str(c)) for c in cl], dtype=bool)
        print(f"[clusters] members: pool={int(is_member.sum())} "
              f"train={int(is_member[tr].sum())} cal={int(is_member[cal].sum())} "
              f"test={int(is_member[te].sum())}")
    else:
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

    _stem = "age_full_benchmark" if args.full_ages else "age_gyro_benchmark"
    out_dir = args.out_dir or (args.run_dir /
        (f"{_stem}_unimodal" if args.unimodal else _stem))
    if args.token_mode != "both":
        out_dir = out_dir.with_name(out_dir.name + "_sharedmean")
        print(f"[token-mode] out-dir tagged -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    pred_frames = []
    yt = y[te]; age_true_gyr = age_gyr[te]

    def run_xgb(arm, X):
        w = np.ones(len(tr), dtype=np.float32)
        if args.density_alpha > 0:
            w = R._density_weights(y[tr], args.density_alpha).astype(np.float32)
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

    def run_tx(arm, freeze, zi_direct=False, n_layers=None, ffn=None):
        n_layers = args.n_layers if n_layers is None else n_layers
        ffn = args.ffn if ffn is None else ffn
        ret = train_predict(
            store, module, y, tr, cal, te,
            freeze_backbone=freeze, density_alpha=args.density_alpha,
            cluster_weight=args.cluster_weight, is_member=is_member,
            zi_direct=zi_direct,
            d_model=args.d_model, n_heads=args.n_heads, n_layers=n_layers,
            ffn=ffn, dropout=args.dropout, lr_head=args.lr_head,
            lr_backbone=args.lr_backbone, weight_decay=args.weight_decay,
            batch_size=args.batch_size, max_epochs=args.max_epochs,
            patience=args.patience, val_frac=0.1, seed=args.seed, device=device,
            flex_dropout=FD.from_args(args, store.mods),
            val_weighted=args.val_weighted,
            return_extras=args.save_head)
        if args.save_head:
            yp, q_cqr, info, extras = ret
            from multimodal_alignment.evaluation.fine_tune.age_transformer import (
                save_fitted_head,
            )
            save_fitted_head(
                out_dir / f"head_{arm}", extras,
                mods=store.mods, d_shared=module.config.d_shared,
                d_res=module.config.d_res,
                arch={"d_model": args.d_model, "n_heads": args.n_heads,
                      "n_layers": args.n_layers, "ffn": args.ffn,
                      "dropout": args.dropout, "freeze_backbone": freeze},
                recipe={"arm": arm, "seed": args.seed,
                        "split_mode": args.split_mode,
                        "min_age_myr": args.min_age_myr,
                        "density_alpha": args.density_alpha,
                        "cluster_weight": args.cluster_weight,
                        "flex_dropout": bool(getattr(args, "flex_dropout",
                                                     False)),
                        "checkpoint": args.checkpoint,
                        "gaia_aux": args.gaia_aux,
                        "kinematics_aux": args.kinematics_aux})
        else:
            yp, q_cqr, info = ret
        return yp, q_cqr, {"d_model": args.d_model, "n_layers": n_layers,
                           "ffn": ffn, "zi_direct": bool(zi_direct),
                           "n_head_params": info["n_head_params"],
                           "n_trainable": info["n_trainable"],
                           "n_in_proj_params": info.get("n_in_proj_params", 0),
                           "stopped_epoch": info["stopped_epoch"]}

    def run_xgb_uni(arm, m):
        yp, q_cqr, info = run_xgb(arm, modality_flat(store, m, aux_extra))
        pf = 1.0 if m is None else float(store.mask[m].float().mean())
        return yp, q_cqr, dict(info, modality=("aux" if m is None else m),
                               present_frac=round(pf, 4))

    if args.unimodal:
        # one XGB per single modality (+ aux-only baseline), shared aux condition
        uni_mods = [None] + list(store.mods)
        arms = ["uni_aux" if m is None else f"uni_{m}" for m in uni_mods]
        arm_fns = {("uni_aux" if m is None else f"uni_{m}"):
                   (lambda mm=m, aa=("uni_aux" if m is None else f"uni_{m}"):
                    run_xgb_uni(aa, mm)) for m in uni_mods}
    else:
        # zi_tx / zi_unfrozen_equiv are the missing cells of the ladder: a STRONG
        # head on UNALIGNED input. See ZiTransformer for why they exist and what
        # is (and is not) held fixed against frozen_tx / unfrozen_tx.
        _zd = {m: int(store.z[m].shape[1]) for m in store.mods}
        _tgt = args.zi_equiv_params
        if _tgt <= 0:
            _tgt = unfrozen_tx_n_trainable(
                module, store.mods, d_model=args.d_model, n_heads=args.n_heads,
                n_layers=args.n_layers, ffn=args.ffn)
            print(f"[zi_equiv] target auto = this task's unfrozen_tx trainable "
                  f"count = {_tgt:,}")
        _eq = zi_equiv_config(_zd, store.mods, int(store.aux.shape[1]),
                              _tgt, d_model=args.d_model)
        args.zi_equiv_params = _tgt
        print(f"[zi_equiv] target {_tgt:,} -> n_layers="
              f"{_eq['n_layers']} ffn={_eq['ffn']} = {_eq['n_params']:,} params "
              f"({_eq['rel_err']*100:+.2f}%)")
        arm_fns = {
            "zi_xgb": lambda: run_xgb("zi_xgb", X_zi),
            "frozen_xgb": lambda: run_xgb("frozen_xgb", X_fr),
            "frozen_tx": lambda: run_tx("frozen_tx", True),
            "unfrozen_tx": lambda: run_tx("unfrozen_tx", False),
            "zi_tx": lambda: run_tx("zi_tx", True, zi_direct=True),
            "zi_unfrozen_equiv": lambda: run_tx(
                "zi_unfrozen_equiv", True, zi_direct=True,
                n_layers=_eq["n_layers"], ffn=_eq["ffn"]),
        }

    for arm in arms:
        if arm not in arm_fns:
            print(f"[warn] unknown arm {arm!r}, skipping"); continue
        print(f"\n########## arm: {arm} ##########")
        t = time.time()
        yp, q_cqr, info = arm_fns[arm]()
        m = score_regression(yt, yp, q_cqr, age_true_gyr,
                             target_space=args.target_space, age_norm=args.age_norm)
        row = {"arm": arm, **m, **info, "fit_s": round(time.time() - t, 1)}
        rows.append(row)
        print(f"  [{arm:12}] R²={m['R2']:.3f} MAE={m['MAE_dex']:.3f}dex "
              f"acc@10%={m['acc_10pct']:.3f} cov95={m['coverage95']:.3f} "
              f"w95={m['mean_w95']:.3f} ({row['fit_s']}s)")
        plot_truth_vs_pred(arm, yt, yp, q_cqr, out_dir / f"truth_vs_pred__{arm}.png")
        if args.dump_predictions:
            pf = pd.DataFrame({
                "gaia_source_id": star_ids[te], "KID": kid[te], "arm": arm,
                "split": "test", "age_ref": age_ref[te],
                "y_true": yt, "y_pred": yp,
                "age_true_gyr": age_true_gyr,
                "age_pred_gyr": to_age_gyr(yp, args.target_space, args.age_norm),
                "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
                "q84": q_cqr[:, 3], "q975": q_cqr[:, 4],
                "w95": q_cqr[:, 4] - q_cqr[:, 0],
            })
            pf.to_csv(out_dir / f"predictions_age_gyro_{arm}.csv", index=False)
            pred_frames.append(pf)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "age_gyro_benchmark_summary.csv", index=False)
    (out_dir / "age_gyro_benchmark_summary.json").write_text(
        json.dumps({"run_dir": str(args.run_dir), "checkpoint": args.checkpoint,
                    "arms": arms, "seed": args.seed,
                    "split": {"train": len(tr), "val": len(cal), "test": len(te)},
                    "density_alpha": args.density_alpha,
                    "cluster_weight": args.cluster_weight,
                    "min_age_myr": args.min_age_myr,
                    "gaia_aux": args.gaia_aux, "kinematics_aux": args.kinematics_aux,
                    "rows": rows}, indent=2, default=float))
    if pred_frames:
        allp = pd.concat(pred_frames, ignore_index=True)
        allp.to_csv(out_dir / "predictions_age_gyro_all.csv", index=False)
        print(f"[dump] {len(allp)} rows -> predictions_age_gyro_all.csv")

    print("\n===== gyro age benchmark summary =====")
    pd.set_option("display.width", 220)
    show = [c for c in ["arm", "R2", "MAE_dex", "bias_dex", "acc_10pct",
                        "spearman", "coverage95", "mean_w95", "n_test"]
            if c in df.columns]
    print(df[show].round(4).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")


if __name__ == "__main__":
    main()
