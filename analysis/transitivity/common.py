#!/usr/bin/env python3
"""Shared machinery for the three FAME transitivity experiments.

The common claim is that
FAME's shared space relates modalities TRANSITIVELY -- it carries information
between surveys that were never jointly observed by routing through surveys
that overlap each. Kepler x GALAH is the structural case: ZERO stars in common
(verified here, not quoted -- see build_universe.py), so any relation between
them can only have been assembled through third surveys.

Three things live here because all three experiments need them identically.

1. PATH TRANSLATION. `hostpath()` / `patch_label_dirs()` are kept as hooks
   for translating run-config paths; they are identity functions here.

2. SINGLE-MODALITY TOKENS. Experiments 3 and 4 both need s_i computed with
   only ONE modality present, which is `extract_tokens(ablate_modalities=all
   but M)`. Doing that per (run, modality, star set) is the expensive part of
   both, so it is written once, cached to npz, and keyed on a hash of the
   inputs.

   🚩 THE AUX SIDE-CHANNEL IS NOT A MODALITY AND IS NOT MASKED BY DEFAULT.
   The model is fed a 13-d aux vector (log1p RUWE, log1p AEN, parallax,
   parallax_error, parallax_over_error, pmra, pmdec, G mag + U/V/W/sigma/
   has_kin) for EVERY star regardless of which modality is present, and it
   conditions the SHARED latent specifically (latent_backbone.py:61-64). So a
   "Kepler-only" token is really "Kepler + Gaia astrometry". For a transitivity
   claim that matters: Gaia astrometry is itself a route. Every experiment here
   therefore runs BOTH `aux=real` (how the model actually runs) and
   `aux=zero` (aux replaced by its own z-scored mean, i.e. the neutral star),
   and reports the pair. Do not quote one without the other.

3. THE FROZEN RIDGE PROBE (Section 5.2 protocol). Imported wholesale from
   analysis/probe_lsmooth_learning_curve.py -- exact-LOOCV alpha selection with
   the effective-dof guard -- so these experiments and every published probe
   number in the project come from the same estimator.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "multimodal_alignment" / "evaluation" / "fine_tune"))

MODS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]
OUT_ROOT = REPO / "analysis" / "transitivity" / "out"

# The adopted production encoder: alpha=1, Coifman-Lafon density normalisation,
# uniform VICReg measure, eps = 0.013861 (the count-10 rule). The eps=0.036 arm
# of the same study was measured and REJECTED as over-smoothing, so `_count10eps`
# -- not the bare `_eps_a1_uni` dir -- is the model everything downstream uses.
ADOPTED_RUN = ("align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot"
               "_pat60_s1_alpha1_eps_a1_uni_count10eps")
from util.paths import FAME_OUT  # noqa: E402
LOGS = Path(FAME_OUT) / "multimodal_alignment" / "logs"


def hostpath(p) -> str:
    """Path translation hook (identity)."""
    return str(p)


def patch_label_dirs() -> None:
    """Label-directory translation hook (no-op: datasets.py reads util.paths)."""
    return


def run_dir(name_or_path) -> Path:
    p = Path(str(name_or_path))
    return p if p.is_absolute() or p.exists() else (LOGS / str(name_or_path))


def load_run_cfg(rd) -> dict:
    """A run's config.json with every path translated for this container."""
    rd = run_dir(rd)
    cfg = json.loads((rd / "config.json").read_text())
    for k in ("cache_root", "master_path", "splits_dir", "log_dir",
              "aux_stats_path", "kinematics_path", "abundance_labels_path",
              "prot_labels_path", "smooth_density_path", "fallback_root",
              "exclude_star_ids_path"):
        if cfg.get(k):
            cfg[k] = hostpath(cfg[k])
    if cfg.get("cache_dirs"):
        cfg["cache_dirs"] = {k: hostpath(v) for k, v in cfg["cache_dirs"].items()}
    return cfg


def build_dataset(cfg, modalities=None):
    """The run's own dataset, exactly as the trainer built it."""
    from multimodal_alignment.dataset import MultimodalRecordDataset
    # aux pulls the kinematics table through datasets.py's hardcoded
    # LABELED_DIR, which the run config does not carry; resolve it here so an
    # analysis container can build the same dataset the trainer did.
    kin = cfg.get("kinematics_path") or hostpath(
        f"{_CONTAINER_HOME}/work/MultiDESA/multimodal_alignment/"
        "labeled_datasets/kinematics_dataset.parquet")
    return MultimodalRecordDataset(
        cache_root=cfg["cache_root"],
        master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"),
        mode=cfg.get("mode", "aligned"),
        modalities=modalities or cfg.get("modalities"),
        cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
        kinematics_path=kin,
        abundance_labels_path=cfg.get("abundance_labels_path"),
        prot_labels_path=cfg.get("prot_labels_path"),
        prot_labels_col=cfg.get("prot_labels_col", "adopted_Prot"),
        prot_labels_ci_col=cfg.get("prot_labels_ci_col", "CI80_rel"),
        prot_labels_max_ci=cfg.get("prot_labels_max_ci", 0.4),
    )


def training_star_ids(cfg, dataset) -> dict:
    """Reconstruct EXACTLY which stars a run trained on.

    Needed because "held out" is not the persisted min2 test split for this
    recipe: `subset_spec` draws a fresh stratified subset from the whole
    aligned_min1 universe (1,385,342 stars) and carves its own val fold from
    that draw, so a star in `splits/multimodal_test.txt` may well have been
    trained on. Both draws are seeded (`seed`, `split_seed`) and depend only on
    the dataset, so they replay exactly.

    Returns {'train': set, 'val': set, 'unseen': set} of gaia_source_ids.
    """
    from multimodal_alignment.training.sampling import build_stratified_min1_subset

    ids = np.asarray(dataset.ids, dtype=np.int64)
    spec = cfg.get("subset_spec")
    if spec is None:
        from multimodal_alignment.training.train_alignment import load_split_kids
        tr = load_split_kids(cfg["splits_dir"], "train")
        va = load_split_kids(cfg["splits_dir"], "val")
        return {"train": tr, "val": va, "unseen": set(ids.tolist()) - tr - va}

    excl = _excluded_indices(cfg, dataset)
    sz = spec.get("size")
    if sz in (None, "full", "all") or int(sz) >= len(ids):
        pool = [i for i in range(len(ids)) if i not in excl]
    else:
        pool = build_stratified_min1_subset(
            dataset, size=int(sz), uni_frac=float(spec.get("uni_frac", 0.5)),
            seed=int(spec.get("seed", 42)), exclude=excl or None)
    rng = np.random.RandomState(int(spec.get("split_seed", 1)))
    perm = rng.permutation(len(pool))
    n_val = int(round(len(pool) * float(spec.get("val_frac", 0.03))))
    val = {int(ids[pool[i]]) for i in perm[:n_val]}
    train = {int(ids[pool[i]]) for i in perm[n_val:]}
    return {"train": train, "val": val,
            "unseen": set(ids.tolist()) - train - val}


def _excluded_indices(cfg, dataset) -> set:
    p = cfg.get("exclude_star_ids_path")
    if not p:
        return set()
    want = set(read_star_ids(hostpath(p)).tolist())
    return {i for i, s in enumerate(dataset.ids) if int(s) in want}


def read_star_ids(path) -> np.ndarray:
    """One gaia_source_id per line (.txt) / .npy / .parquet with that column."""
    p = Path(str(path))
    if p.suffix == ".npy":
        return np.load(p).astype(np.int64)
    if p.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(p)["gaia_source_id"].to_numpy(dtype=np.int64)
    return np.array([int(l) for l in p.read_text().split() if l.strip()],
                    dtype=np.int64)


# --------------------------------------------------------------- token export
def extract_modality_tokens(rd, star_ids, keep, *, zero_aux=False,
                            include_raw=False, batch_size=256, num_workers=0,
                            checkpoint="best_checkpoint.pt", cache=True,
                            dataset=None, cfg=None):
    """s_i / r_i for `star_ids` computed with ONLY modality `keep` present.

    `keep=None` keeps every modality (the ordinary forward). Rows whose star
    does not carry `keep` come back with mask False and zero tokens -- callers
    must filter on the returned mask, never on the master's has_* flags.

    🐞 num_workers defaults to 0: the eval path forks into libgomp and
    deadlocks with workers > 0 (see the eval_fork_deadlock note).
    """
    import torch
    from torch.utils.data import DataLoader, Subset
    from multimodal_alignment.dataset import collate_records, CATALOG_LABELS
    from multimodal_alignment.evaluation.evaluate_alignment import (
        extract_tokens, _build_module_from_checkpoint)

    rd = run_dir(rd)
    sids = np.asarray(star_ids, dtype=np.int64)
    key = hashlib.md5(
        f"{rd.name}|{checkpoint}|{keep}|{zero_aux}|{include_raw}|"
        f"{len(sids)}|{hashlib.md5(sids.tobytes()).hexdigest()}".encode()
    ).hexdigest()[:12]
    cpath = OUT_ROOT / "tokens" / f"{rd.name}__{keep or 'all'}__" \
                                  f"{'zeroaux' if zero_aux else 'aux'}__{key}.npz"
    if cache and cpath.exists():
        z = np.load(cpath, allow_pickle=True)
        return {k: z[k] for k in z.files}

    cfg = cfg or load_run_cfg(rd)
    dataset = dataset if dataset is not None else build_dataset(cfg)
    mods = cfg.get("modalities") or MODS
    if keep is not None and keep not in mods:
        raise SystemExit(f"[fatal] {rd.name} has no {keep} stream (mods={mods})")

    id_to_idx = {int(s): i for i, s in enumerate(dataset.ids)}
    missing = [int(s) for s in sids if int(s) not in id_to_idx]
    if missing:
        raise SystemExit(f"[fatal] {len(missing)} requested stars are not in "
                         f"{rd.name}'s dataset universe (e.g. {missing[:3]})")
    idx = [id_to_idx[int(s)] for s in sids]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(Subset(dataset, idx), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_records,
                        num_workers=num_workers, pin_memory=True)
    ckpt = torch.load(str(rd / checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)

    ablate = None if keep is None else set(m for m in mods if m != keep)
    ex = extract_tokens(module, loader, device, include_raw=include_raw,
                        ablate_modalities=ablate, zero_aux=zero_aux)

    got = np.asarray(ex["star_ids"], dtype=np.int64)
    if not np.array_equal(got, sids):
        raise SystemExit("[fatal] extract_tokens reordered the stars; "
                         "shuffle must stay False")
    out = {"star_ids": got,
           "catalog": ex["catalog"].astype(np.float32),
           "catalog_labels": np.asarray(CATALOG_LABELS)}
    for m in (mods if keep is None else [keep]):
        if m in ex["shared_tokens"]:
            out[f"shared__{m}"] = ex["shared_tokens"][m].astype(np.float32)
            out[f"residual__{m}"] = ex["residual_tokens"][m].astype(np.float32)
            out[f"mask__{m}"] = ex["modality_mask"][m].astype(bool)
            if include_raw:
                out[f"raw__{m}"] = ex["raw_features"][m].astype(np.float32)
    if cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cpath, **out)
        print(f"[tokens] cached -> {cpath.name}")
    return out


# ----------------------------------------------------------------- the probe
def make_fold(ok, seed=0, test_frac=0.25, min_test=200):
    """One fixed (test, pool) split of the rows flagged in `ok`.

    Split out so two VIEWS of the same stars -- e.g. the aligned tokens and the
    pre-alignment z_i -- can be probed on byte-identical folds and subsamples.
    Their difference is then a paired one; letting each view derive its own fold
    from its own finite pattern would silently compare them on different stars.
    """
    idx = np.flatnonzero(ok)
    rng = np.random.RandomState(seed)
    perm = idx.copy()
    rng.shuffle(perm)
    n_te = max(min_test, int(round(test_frac * len(perm))))
    return perm[:n_te], perm[n_te:]


def probe_repeats(X, y, *, n_train=None, repeats=5, seed=0, test_frac=0.25,
                  min_test=200, binary=False, device="cuda", pool_frac=0.8,
                  fold=None):
    """Section 5.2 frozen ridge: one fixed test fold, `repeats` training draws.

    Returns dict(mean, sd, n_train, n_test, n_pool, scores).

    `n_train=None` (the default) draws `pool_frac` of the training pool per
    repeat, so the arms are compared at one near-maximal label budget rather
    than at an arbitrary point of a sweep. It is deliberately NOT the whole
    pool: five repeats on the identical training set are five identical fits,
    and the reported sd would be exactly zero -- a spurious "±0.0000" on every
    row. At 80% the sd is a real subsample error bar, and every arm sees the
    same draws (the RNG depends only on `seed` and the repeat index).
    """
    from probe_lsmooth_learning_curve import ALPHAS, ridge_loocv
    try:
        from ridge_gpu import make_ridge
        ridge = make_ridge(device)
    except Exception:
        ridge = ridge_loocv

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if fold is not None:
        te, pool = fold
        bad = ~ok
        if bad.any():
            te = te[ok[te]]
            pool = pool[ok[pool]]
    idx = np.flatnonzero(ok)
    if binary:
        pos, neg = int((y[idx] == 1).sum()), int((y[idx] == 0).sum())
        if min(pos, neg) < 50:
            return dict(mean=np.nan, sd=np.nan, n_train=0, n_test=0,
                        n_pool=0, scores=[], note=f"{pos}pos/{neg}neg")
    if len(idx) < 2 * min_test:
        return dict(mean=np.nan, sd=np.nan, n_train=0, n_test=0, n_pool=0,
                    scores=[], note=f"only {len(idx)} usable")

    if fold is None:
        te, pool = make_fold(ok, seed=seed, test_frac=test_frac,
                             min_test=min_test)
    n_tr = (max(int(round(pool_frac * len(pool))), 1) if n_train is None
            else min(int(n_train), len(pool)))

    scores = []
    for rep in range(repeats):
        r = np.random.RandomState(seed * 1000 + rep)
        sub = (pool if n_tr >= len(pool)
               else r.choice(pool, size=n_tr, replace=False))
        p = ridge(X[sub], y[sub], X[te], ALPHAS)
        scores.append(_auc(y[te], p) if binary else _r2(y[te], p))
    return dict(mean=float(np.mean(scores)),
                sd=float(np.std(scores, ddof=1)) if repeats > 1 else 0.0,
                n_train=int(n_tr), n_test=int(len(te)), n_pool=int(len(pool)),
                scores=[float(s) for s in scores])


def _r2(y, p):
    ss = float(((y - p) ** 2).sum())
    tt = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss / tt if tt > 0 else 0.0


def _auc(y, p):
    o = np.argsort(p)
    r = np.empty(len(p), float)
    r[o] = np.arange(1, len(p) + 1)
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    return float("nan") if n1 == 0 or n0 == 0 else \
        float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
