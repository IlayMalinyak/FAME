"""Offline density precompute for the density-normalised (Coifman-Lafon
alpha=1) smoothness prior — Task 1 of the alpha=1 study.

    PYTHONPATH=. python -m multimodal_alignment.scripts.precompute_smooth_density \
        --config multimodal_alignment/logs/<run>/config.json \
        --out multimodal_alignment/labeled_datasets/smooth_density_<tag>.npz

What it does (all under the TRAINING SAMPLER's measure, not the raw catalogue):

1. Rebuilds the exact training population of the given run: the same
   `MultimodalRecordDataset`, the same `build_stratified_min1_subset`
   (size/uni_frac/seed), the same `split_seed` train/val carve and the same
   `MixedModalitySampler`. The sampler draws WITH replacement from two pools, so
   every train star has an exact per-epoch expected visit count
   E_i = n_multi * w_multi[i]  (multimodal)  or  n_uni * w_uni[i]  (unimodal);
   the sampling measure is w_i = E_i / sum(E).
2. Reference sample = every train star with finite (teff, logg), carrying its
   exact measure weight (no Monte-Carlo draw needed; the weighted set IS the
   expectation of a draw). Coordinates c = the min-max normalised (teff, logg)
   the loss sees (dataset.normalize_label / LABEL_BOUNDS), i.e. c in [0,1]^2.
3. eps: median (measure-weighted, unweighted also reported) distance to the 8th
   nearest neighbour in the reference set. Two sanity checks are logged:
     (a) eps <= EPS_MAX (0.05 = quarter-wavelength of mode 4 on L=1); if
         violated eps is shrunk to EPS_MAX and the override recorded.
     (b) expected in-batch neighbour count within 3*eps for a batch of B_ok
         valid stars: n_a = (B_ok - 1) * P_measure(ball(c_a, 3 eps)); the
         weighted distribution over stars is logged and the weighted median is
         compared to the >= 10 target. If the literal 8-NN eps fails (b) —
         which it must: an 8-NN radius in a ~270k-point reference is ~sqrt(270k/
         B) ~ 30x smaller than an 8-NN radius inside a 256-star batch — the
         script also reports eps_batch8nn (the measure-weighted median 8-NN
         distance INSIDE replayed 256-star batches, i.e. the exact batch-scale
         analogue of the k=8 graph being replaced) and eps_count10 (the radius
         at which the weighted-median expected count reaches 10). The adopted
         eps is chosen by --eps-rule and every candidate is written to the
         artifact so the choice is auditable.
4. q_a for every star of the dataset with finite c:
       q_a = sum_j w_ref[j] * exp(-|c_a - c_ref_j|^2 / (2 eps^2)),  |.| <= 3 eps
   computed by a KD-tree range query over the reference set (chunked; never a
   dense 200k^2). Stars without finite c get q = NaN (the loss excludes them
   from the graph exactly as before; the VICReg importance weight falls back
   to 1.0 for them — counted and logged by the loader).
5. Post-processing: q /= weighted_mean(q) over the train stars under the
   measure; floor at the measure-weighted 0.5th percentile.
6. Writes an .npz {star_ids, q, eps, ...} plus a JSON sidecar with every
   sanity number, percentile table and per-population medians. q is a fixed
   input — the loader (`multimodal_alignment.alignment.density`) never sets
   requires_grad.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from multimodal_alignment.dataset import (
    MODALITY_NAMES, MultimodalRecordDataset, _resolve_catalog_col,
    normalize_label)
from util.paths import load_yaml
from util.sky_split import align_split, ENV as SKY_ENV
from multimodal_alignment.training.sampling import (
    MixedModalitySampler, build_stratified_min1_subset)
from multimodal_alignment.training.train_alignment import load_exclude_star_ids

EPS_MAX = 0.05
KNN = 8
TARGET_NBR = 10.0


def wquantile(x: np.ndarray, w: np.ndarray, qs) -> np.ndarray:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return np.interp(np.atleast_1d(qs), cw, x[o])


def wmedian(x, w):
    return float(wquantile(x, w, 0.5)[0])


def build_dataset(cfg: dict) -> MultimodalRecordDataset:
    return MultimodalRecordDataset(
        cache_root=cfg["cache_root"],
        master_path=cfg["master_path"],
        anchor=cfg["anchor"],
        mode=cfg.get("mode", "aligned"),
        modalities=cfg.get("modalities"),
        cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
        kinematics_path=cfg.get("kinematics_path"),
        abundance_labels_path=cfg.get("abundance_labels_path"),
        prot_labels_path=cfg.get("prot_labels_path"),
        prot_labels_col=cfg.get("prot_labels_col", "adopted_Prot"),
        prot_labels_ci_col=cfg.get("prot_labels_ci_col", "CI80_rel"),
        prot_labels_max_ci=cfg.get("prot_labels_max_ci", 0.4),
    )


def sampler_measure(dataset, cfg: dict):
    """Exact per-star expected visits/epoch under the run's MixedModalitySampler.

    Mirrors train_alignment.train() lines 647-685 (subset + split + sampler)
    byte-for-byte in the parts that define the measure. Returns
    (train_indices, val_indices, measure) with measure indexed like
    train_indices and summing to 1.
    """
    spec = cfg["subset_spec"]
    sz = spec.get("size")
    # The training population is the pool MINUS exclude_star_ids_path, applied
    # BEFORE the draw (train_alignment.py:677-724). The measure must be built on
    # the same population: with `size: full` the old code used range(len(ids)),
    # which silently put the excluded (val/test) stars into the density q that
    # the alpha=1 prior consumes. No-op when the key is absent.
    exclude_idx: set[int] = set()
    if cfg.get("exclude_star_ids_path"):
        want = load_exclude_star_ids(cfg["exclude_star_ids_path"])
        exclude_idx = {i for i, sid in enumerate(dataset.ids) if int(sid) in want}
        if not exclude_idx:
            raise SystemExit(
                "[fatal] exclude_star_ids_path matched ZERO dataset rows; a "
                "silent no-op here would build q on the excluded stars too.")
        print(f"[density] exclude {cfg['exclude_star_ids_path']}: {len(want):,} "
              f"ids -> {len(exclude_idx):,} of {len(dataset.ids):,} rows dropped "
              f"from the measure population")
    if sz in (None, "full", "all") or int(sz) >= len(dataset.ids):
        all_subset = [i for i in range(len(dataset.ids)) if i not in exclude_idx]
    else:
        all_subset = build_stratified_min1_subset(
            dataset, size=int(sz), uni_frac=float(spec.get("uni_frac", 0.5)),
            seed=int(spec.get("seed", 42)), exclude=exclude_idx or None)
    _sky = align_split(dataset.ids, all_subset)
    if _sky is not None:
        # leak-free retrain: sides come from the audited table, split_seed / val_frac are ignored
        train_indices, val_indices = _sky
    else:
        rng = np.random.RandomState(int(spec.get("split_seed", 1)))
        perm = rng.permutation(len(all_subset))
        n_val = int(round(len(all_subset) * float(spec.get("val_frac", 0.03))))
        val_indices = [all_subset[i] for i in perm[:n_val]]
        train_indices = [all_subset[i] for i in perm[n_val:]]
    sampler = MixedModalitySampler(dataset, train_indices,
                                   uni_frac=spec.get("sampler_uni_frac", spec.get("uni_frac", 0.5)),
                                   num_samples=None, seed=int(cfg["seed"]))
    uni_frac = sampler.uni_frac
    N = sampler.num_samples
    has_uni = sampler.uni_pos.size > 0
    has_multi = sampler.multi_pos.size > 0
    n_uni = int(round(N * uni_frac)) if has_uni else 0
    n_multi = N - n_uni
    if not has_multi:
        n_uni, n_multi = N, 0
    if not has_uni:
        n_uni, n_multi = 0, N
    expected = np.zeros(len(train_indices), np.float64)
    if n_multi > 0:
        expected[sampler.multi_pos] = n_multi * sampler.w_multi.numpy()
    if n_uni > 0:
        expected[sampler.uni_pos] = n_uni * sampler.w_uni.numpy()
    assert abs(expected.sum() - N) < 1e-6 * N, (expected.sum(), N)
    measure = expected / expected.sum()
    # per-modality unimodal pool sizes: the balanced uni draw gives each
    # single-modality class 1/n_mods of the uni budget regardless of pool size
    from multimodal_alignment.training.sampling import star_modalities
    star_ids = [dataset.ids[i] for i in train_indices]
    mods_list = star_modalities(dataset, star_ids)
    uni_sizes = {}
    for p_ in sampler.uni_pos:
        m = mods_list[p_][0]
        uni_sizes[m] = uni_sizes.get(m, 0) + 1
    top = np.argsort(measure)[::-1][:5]
    ess = float(1.0 / np.sum(measure ** 2))
    print(f"[density] unimodal pool sizes: {uni_sizes}")
    print(f"[density] measure ESS = {ess:,.0f} of {len(measure):,}; top-5 "
          f"expected visits/epoch: {np.round(expected[top], 1).tolist()} "
          f"(modalities {[mods_list[t] for t in top]})")
    info = dict(n_subset=len(all_subset), n_train=len(train_indices),
                uni_pool_sizes=uni_sizes, measure_ess=ess,
                max_expected_visits=float(expected.max()),
                n_val=len(val_indices), n_multi_pool=int(sampler.multi_pos.size),
                n_uni_pool=int(sampler.uni_pos.size), n_uni_draws=n_uni,
                n_multi_draws=n_multi, uni_frac=uni_frac)
    return train_indices, val_indices, measure, info


def coordinates(dataset, labels=("teff", "logg")) -> np.ndarray:
    """Normalised (teff, logg) for every dataset id, NaN where missing —
    the same values collate_records() puts in the catalog tensor."""
    df = dataset._catalog_df
    cols = []
    for lab in labels:
        col = _resolve_catalog_col(df.columns, lab)
        if col is None:
            raise SystemExit(f"label {lab!r} not resolvable in the catalog frame")
        cols.append(col)
    sub = df[cols].reindex(np.asarray(dataset.ids, dtype=np.int64))
    c = np.full((len(dataset.ids), len(labels)), np.nan, np.float64)
    for j, (lab, col) in enumerate(zip(labels, cols)):
        v = pd.to_numeric(sub[col], errors="coerce").to_numpy(np.float64)
        c[:, j] = normalize_label(v, lab)
    return c


def knn_dist(tree: cKDTree, pts: np.ndarray, k: int, chunk=50_000) -> np.ndarray:
    out = np.empty(len(pts), np.float64)
    for i0 in range(0, len(pts), chunk):
        d, _ = tree.query(pts[i0:i0 + chunk], k=k + 1)  # +1: self
        out[i0:i0 + chunk] = d[:, -1]
    return out


class GridKDE:
    """Measure-weighted 2-D histogram of the reference set on a fine grid
    (cell h << eps) convolved by FFT with a kernel truncated at 3*eps.
    q(c) = sum_j w_j k(c - c_j) is then read off by bilinear interpolation.
    Equivalent to the KD-tree range sum up to the h-binning of c_j (h/eps <=
    0.025 for every eps used here), and it never materialises pairs — the
    exact KD-tree sum at eps~0.03 would need ~1e10 pairs for 300k stars.
    An exact dense check on a random star subset is run by the caller."""

    def __init__(self, c_ref: np.ndarray, w_ref: np.ndarray, h: float = 5e-4,
                 pad: float = 0.2):
        self.h = h
        self.lo = c_ref.min(0) - pad
        self.hi = c_ref.max(0) + pad
        self.n = np.ceil((self.hi - self.lo) / h).astype(int) + 1
        ij = np.floor((c_ref - self.lo) / h).astype(int)
        self.H = np.zeros(self.n, np.float64)
        np.add.at(self.H, (ij[:, 0], ij[:, 1]), w_ref)

    def _conv(self, kern: np.ndarray) -> np.ndarray:
        from scipy.signal import fftconvolve
        return fftconvolve(self.H, kern, mode="same")

    def _kernel(self, eps: float, kind: str) -> np.ndarray:
        r = int(np.ceil(3.0 * eps / self.h))
        ax = np.arange(-r, r + 1) * self.h
        D2 = ax[:, None] ** 2 + ax[None, :] ** 2
        inside = D2 <= (3.0 * eps) ** 2
        if kind == "gauss":
            return np.exp(-D2 / (2.0 * eps * eps)) * inside
        return inside.astype(np.float64)

    def field(self, eps: float, kind: str = "gauss") -> np.ndarray:
        return self._conv(self._kernel(eps, kind))

    def at(self, F: np.ndarray, pts: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates
        coords = ((pts - self.lo) / self.h).T
        return map_coordinates(F, coords, order=1, mode="nearest")


def gaussian_density(kde: GridKDE, pts: np.ndarray, eps: float) -> np.ndarray:
    """q(pts) = sum_j w_ref[j] exp(-d^2 / 2eps^2), truncated at 3 eps."""
    return kde.at(kde.field(eps, "gauss"), pts)


def expected_batch_neighbours(kde: GridKDE, pts: np.ndarray, eps: float,
                              b_ok: float) -> np.ndarray:
    """(B_ok-1) * P_measure(ball(c_a, 3 eps)) per star."""
    return (b_ok - 1) * kde.at(kde.field(eps, "disk"), pts)


def exact_gaussian_density(c_ref, w_ref, pts, eps, chunk=100):
    """Dense reference sum (no truncation) for a SMALL set of pts — the
    self-check for the grid estimator."""
    out = np.empty(len(pts))
    for i0 in range(0, len(pts), chunk):
        d2 = ((pts[i0:i0 + chunk][:, None, :] - c_ref[None, :, :]) ** 2).sum(-1)
        out[i0:i0 + chunk] = (w_ref[None, :] * np.exp(-d2 / (2 * eps * eps))).sum(1)
    return out


def replay_batch_knn(c_train, measure, ok, batch_size, n_batches, k, rng):
    """Measure-weighted median k-th-NN distance INSIDE replayed batches: draw
    batch_size stars with replacement under the measure, keep the valid ones,
    and take each star's k-th NN distance among the batch (the quantity the
    current kNN graph actually uses)."""
    d_all, b_ok = [], []
    idx_ok = np.where(ok)[0]
    p = measure.copy()
    for _ in range(n_batches):
        pick = rng.choice(len(c_train), size=batch_size, replace=True, p=p)
        pick = pick[ok[pick]]
        b_ok.append(len(pick))
        if len(pick) <= k:
            continue
        P = c_train[pick]
        d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        d_all.append(np.sort(d, axis=1)[:, k - 1])
    d_all = np.concatenate(d_all)
    return float(np.median(d_all)), float(np.mean(b_ok)), d_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="the run's config.json (flat dict) or a training yaml")
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--eps-max", type=float, default=EPS_MAX)
    ap.add_argument("--eps-rule", default="count10",
                    choices=["ref8nn", "batch8nn", "count10"],
                    help="which candidate becomes the adopted eps (all are "
                         "written to the artifact). Default count10 = smallest "
                         "eps whose weighted-median expected in-batch neighbour "
                         "count reaches 10, floored at the literal ref-8NN eps.")
    ap.add_argument("--eps", type=float, default=None,
                    help="adopt exactly this eps instead of --eps-rule (the "
                         "candidates are still computed and written). For "
                         "bandwidth-sensitivity arms, e.g. eps0/2 and 2*eps0.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="training batch size (default: config batch_size)")
    ap.add_argument("--replay-batches", type=int, default=400)
    ap.add_argument("--check-n", type=int, default=2000,
                    help="stars for the exact-vs-tree self-check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cfg_path = Path(args.config)
    if cfg_path.suffix == ".json":
        cfg = json.load(open(cfg_path))
    else:
        fc = load_yaml(cfg_path)
        cfg = dict(fc.get("training", {}))
    B = int(args.batch_size or cfg["batch_size"])
    print(f"[density] config={cfg_path}  exp={cfg.get('exp_name')}  B={B}")

    dataset = build_dataset(cfg)
    print(f"[density] dataset: {len(dataset.ids):,} ids  ({time.time()-t0:.0f}s)")
    train_idx, val_idx, measure, sinfo = sampler_measure(dataset, cfg)
    print(f"[density] sampler: {sinfo}")

    ids_all = np.asarray(dataset.ids, dtype=np.int64)
    c_all = coordinates(dataset)
    finite_all = np.isfinite(c_all).all(1)
    train_idx = np.asarray(train_idx, np.int64)
    val_idx = np.asarray(val_idx, np.int64)
    c_train = c_all[train_idx]
    ok_train = finite_all[train_idx]
    print(f"[density] finite (teff,logg): dataset {finite_all.mean():.4%}, "
          f"train {ok_train.mean():.4%}, val {finite_all[val_idx].mean():.4%}")
    # measure-weighted validity = expected fraction of a batch that is `ok`
    ok_frac_w = float((measure * ok_train).sum())
    b_ok = B * ok_frac_w
    print(f"[density] measure-weighted valid fraction {ok_frac_w:.4f} -> "
          f"B_ok = {b_ok:.1f} of {B}")

    # ---- reference set: every valid train star with its exact weight --------
    c_ref = c_train[ok_train]
    w_ref = measure[ok_train]
    w_ref = w_ref / w_ref.sum()
    print(f"[density] reference set: {len(c_ref):,} stars (weighted; "
          f"ESS = {1.0/np.sum(w_ref**2):,.0f})")
    tree = cKDTree(c_ref)
    kde = GridKDE(c_ref, w_ref)
    print(f"[density] grid KDE: cell {kde.h}, grid {tuple(kde.n)}, "
          f"lo {np.round(kde.lo,3).tolist()} hi {np.round(kde.hi,3).tolist()}")

    # ---- eps candidates ----------------------------------------------------
    d8 = knn_dist(tree, c_ref, KNN)
    eps_ref8nn_w = wmedian(d8, w_ref)
    eps_ref8nn_u = float(np.median(d8))
    print(f"[eps] ref 8-NN distance: weighted median {eps_ref8nn_w:.5f}, "
          f"unweighted median {eps_ref8nn_u:.5f}  (n={len(c_ref):,})")
    rng = np.random.default_rng(args.seed)
    eps_batch8nn, b_ok_replay, d8_batch = replay_batch_knn(
        c_train, measure, ok_train, B, args.replay_batches, KNN, rng)
    print(f"[eps] replayed {args.replay_batches} batches of {B}: mean valid "
          f"{b_ok_replay:.1f}; in-batch 8-NN median {eps_batch8nn:.5f} "
          f"(p10/p90 {np.percentile(d8_batch,10):.4f}/{np.percentile(d8_batch,90):.4f})")

    # weighted-mean density p_bar in the coarse sense of the spec check:
    # B*pi*(3eps)^2*p_bar with p_bar = measure-weighted mean of a KDE at eps.
    def count_stats(eps):
        n = expected_batch_neighbours(kde, c_ref, eps, b_ok)
        return dict(eps=float(eps), wmedian=wmedian(n, w_ref),
                    wmean=float((w_ref * n).sum()),
                    frac_lt1=float((w_ref * (n < 1.0)).sum()),
                    frac_lt10=float((w_ref * (n < 10.0)).sum()),
                    p10=float(wquantile(n, w_ref, 0.10)[0]),
                    p90=float(wquantile(n, w_ref, 0.90)[0]))

    cand = {}
    cand["ref8nn"] = count_stats(eps_ref8nn_w)
    cand["batch8nn"] = count_stats(eps_batch8nn)
    # eps_count10: bisection on the weighted-median expected count
    lo, hi = eps_ref8nn_w, args.eps_max
    if count_stats(hi)["wmedian"] < TARGET_NBR:
        eps_c10 = hi
    else:
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            if count_stats(mid)["wmedian"] >= TARGET_NBR:
                hi = mid
            else:
                lo = mid
        eps_c10 = hi
    cand["count10"] = count_stats(eps_c10)
    for k, v in cand.items():
        print(f"[eps] candidate {k:9s} eps={v['eps']:.5f}  expected in-batch "
              f"nbrs (3eps): wmedian {v['wmedian']:.2f} wmean {v['wmean']:.2f} "
              f"p10 {v['p10']:.2f} p90 {v['p90']:.2f}  P(n<1)={v['frac_lt1']:.3f} "
              f"P(n<10)={v['frac_lt10']:.3f}")

    eps = cand[args.eps_rule]["eps"] if args.eps is None else args.eps
    override = None
    if eps > args.eps_max:
        override = f"eps {eps:.5f} > EPS_MAX {args.eps_max} -> shrunk to EPS_MAX"
        eps = args.eps_max
        print(f"[eps] OVERRIDE: {override}")
    if args.eps is not None:
        override = (override or "") + f" | fixed --eps {args.eps!r}; rule ignored"
    elif args.eps_rule != "ref8nn":
        override = (override or "") + (
            f" | adopted rule '{args.eps_rule}' instead of the literal "
            f"reference-8NN eps ({eps_ref8nn_w:.5f}), because the literal value "
            f"gives a weighted-median expected in-batch count of "
            f"{cand['ref8nn']['wmedian']:.2f} < {TARGET_NBR:.0f}")
    eps_rule = args.eps_rule if args.eps is None else "fixed"
    print(f"[eps] ADOPTED eps = {eps:.5f}  (rule={eps_rule})")
    stats_adopted = count_stats(eps)
    print(f"[eps] adopted: expected in-batch nbrs wmedian {stats_adopted['wmedian']:.2f}"
          f"  P(n<1)={stats_adopted['frac_lt1']:.3f}")

    # ---- q for every star with finite c -----------------------------------
    tgt = np.where(finite_all)[0]
    print(f"[q] computing q for {len(tgt):,} stars at eps={eps:.5f} "
          f"(radius {3*eps:.4f})", flush=True)
    q_raw = np.full(len(ids_all), np.nan, np.float64)
    q_raw[tgt] = gaussian_density(kde, c_all[tgt], eps)

    # exact self-check on a random subset (dense, no truncation, no grid)
    chk = rng.choice(tgt, size=min(args.check_n, len(tgt)), replace=False)
    q_exact = exact_gaussian_density(c_ref, w_ref, c_all[chk], eps)
    rel = np.abs(q_raw[chk] - q_exact) / np.maximum(q_exact, 1e-300)
    print(f"[q] grid-vs-exact self-check on {len(chk)} stars: max rel err "
          f"{rel.max():.2e}, median {np.median(rel):.2e}, p99 "
          f"{np.percentile(rel,99):.2e} (3-eps truncation alone: exp(-4.5)"
          f"={np.exp(-4.5):.4f} of peak; grid cell/eps = {kde.h/eps:.3f})")

    # ---- post-processing --------------------------------------------------
    q_train = q_raw[train_idx]
    m_ok = ok_train & np.isfinite(q_train)
    wmean_q = float((measure[m_ok] * q_train[m_ok]).sum() / measure[m_ok].sum())
    q = q_raw / wmean_q
    floor = float(wquantile(q[train_idx][m_ok], measure[m_ok], 0.005)[0])
    n_floored = int(np.nansum(q < floor))
    q = np.where(np.isfinite(q), np.maximum(q, floor), np.nan)
    print(f"[q] normalised by weighted mean {wmean_q:.4e}; floor (weighted "
          f"p0.5) = {floor:.4f}; floored {n_floored:,} stars")
    qt = q[train_idx][m_ok]
    pct = [0.5, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5]
    pw = wquantile(qt, measure[m_ok], np.array(pct) / 100)
    pu = np.percentile(qt, pct)
    print("[q] percentiles (train, weighted | unweighted):")
    for p_, a, b in zip(pct, pw, pu):
        print(f"      p{p_:<5} {a:8.4f} | {b:8.4f}")
    inv_w = np.minimum(1.0 / qt, 20.0)
    print(f"[q] 1/q clamp(20) hits {float((measure[m_ok]*(1/qt>20)).sum()):.4f} "
          f"of the measure; ESS of 1/q weights in a 240-star batch ~ "
          f"{b_ok * (inv_w*measure[m_ok]).sum()**2 / (inv_w**2*measure[m_ok]).sum():.1f}")

    # per-population medians (denormalised teff / logg cuts)
    teff = c_train[:, 0] * 4500 + 3000
    logg = c_train[:, 1] * 5.0
    pops = {
        "MS dwarfs (4500-6500K, logg>4.2)": (teff > 4500) & (teff < 6500) & (logg > 4.2),
        "subgiants (logg 3.5-4.2)": (logg > 3.5) & (logg <= 4.2),
        "giants (logg<3.0)": logg < 3.0,
        "hot >6500K": teff > 6500,
        "cool <4000K": teff < 4000,
    }
    pop_tab = {}
    for name, mk in pops.items():
        mk = mk & m_ok
        if mk.sum() < 50:
            continue
        pop_tab[name] = dict(n=int(mk.sum()), w=float(measure[mk].sum()),
                             q_wmedian=wmedian(q[train_idx][mk], measure[mk]),
                             nbr_wmedian=wmedian(
                                 expected_batch_neighbours(
                                     kde, c_train[mk], eps, b_ok),
                                 measure[mk]))
        print(f"[q] {name:36s} n={pop_tab[name]['n']:7,d} measure={pop_tab[name]['w']:.3f} "
              f"q_med={pop_tab[name]['q_wmedian']:.3f} nbr_med={pop_tab[name]['nbr_wmedian']:.1f}")

    # ---- write ------------------------------------------------------------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hist, edges = np.histogram(np.log10(qt), bins=60, weights=measure[m_ok])
    np.savez(out, star_ids=ids_all, q=q.astype(np.float32), eps=np.float32(eps),
             q_raw=q_raw.astype(np.float32), c=c_all.astype(np.float32),
             is_train=np.isin(np.arange(len(ids_all)), train_idx),
             is_val=np.isin(np.arange(len(ids_all)), val_idx),
             measure_train_idx=train_idx, measure=measure.astype(np.float64),
             hist_log10q=hist, hist_edges=edges)
    meta = dict(
        config=str(cfg_path), exp_name=cfg.get("exp_name"), batch_size=B,
        b_ok=b_ok, ok_frac_weighted=ok_frac_w, sampler=sinfo,
        n_reference=int(len(c_ref)), ess_reference=float(1.0 / np.sum(w_ref ** 2)),
        eps=float(eps), eps_rule=eps_rule, eps_max=args.eps_max,
        eps_override=override, eps_ref8nn_weighted=eps_ref8nn_w,
        eps_ref8nn_unweighted=eps_ref8nn_u, eps_batch8nn=eps_batch8nn,
        eps_count10=float(eps_c10), candidates=cand, adopted_stats=stats_adopted,
        replay_batches=args.replay_batches, replay_mean_valid=b_ok_replay,
        q_weighted_mean_raw=wmean_q, q_floor=floor, n_floored=n_floored,
        q_percentiles=dict(zip([str(p) for p in pct], pw.tolist())),
        q_percentiles_unweighted=dict(zip([str(p) for p in pct], pu.tolist())),
        n_finite=int(finite_all.sum()), n_total=int(len(ids_all)),
        frac_finite_train=float(ok_train.mean()),
        truncation_check=dict(n=int(len(chk)), max_rel=float(rel.max()),
                              median_rel=float(np.median(rel))),
        populations=pop_tab, label_bounds=dict(teff=[3000, 7500], logg=[0, 5]),
        elapsed_s=time.time() - t0,
    )
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    print(f"[density] wrote {out} + {out.with_suffix('.json')}  "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
