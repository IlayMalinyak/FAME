"""Graph tables for the LABEL-FREE smoothness controls of FAME.

FAME's L_smooth (smooth_graph = eps_alpha1) is an alpha=1 Coifman-Lafon
Dirichlet energy whose edges live in z-scored PHYSICAL label space (teff,
logg). This script writes the fixed per-star coordinates for two controls that
keep everything about the term (node set, kernel, 3-eps truncation, alpha=1
division by the sampler-measure density q, global sum(K) normalisation,
lambda, measure) and change ONLY what an edge means:

  --kind perm  "permuted-coordinate null"
      FAME's own (teff, logg) coordinates, PERMUTED across stars once with a
      fixed seed (train stars among train stars, val among val; stars with
      missing labels stay missing, so the node set is identical). eps = FAME's
      eps; q is RECOMPUTED on the permuted cloud with the same estimator
      (GridKDE under the sampler measure, same normalisation/floor), so alpha=1
      stays exact. The coordinate marginal, eps and density correction match
      FAME; only the physical identity of a star's neighbours is destroyed.

  --kind zi    "input-manifold graph" (Belkin, Niyogi & Sindhwani 2006 data
      graph; Coifman & Lafon 2006 alpha=1 normalisation)
      One BLOCK per input modality m. The coordinate of a star in block m is
      the frozen unimodal encoder token z_i^m -- exactly the vector the
      dataset feeds FAME (dataset._caches[m].get(id)) -- reduced by PCA fitted
      on the training draw. Two stars are joined through every modality they
      BOTH have (a Kepler-only and a LAMOST-only star share no input space, so
      no edge; zero-filling would connect stars by survey coverage instead =
      the presence shortcut). Per block: eps_m by FAME's count rule, q_m =
      sampler-measure KDE of block m at eps_m, normalised to weighted mean 1 so
      blocks are commensurate in the summed kernel.
      eps_m: FAME's eps was "count10" (measure-weighted median expected
      in-batch neighbour count inside 3 eps = 10). Here each block's eps is
      the count-t rule inside that block, and ONE global t is solved so that
      the measure-weighted median of the summed expected count over all
      blocks a star has equals FAME's 10 -> matched neighbourhood size.

  --kind warp  "monotone-warp graph"
      FAME's own (teff, logg) graph rebuilt on c' = g(c), per coordinate
      g(x) = m + s sinh(kappa (x - m)/s)/kappa (m, s = train-measure median
      and std). Neighbours stay close in c but the alpha=1 operator is
      Laplace-Beltrami in c', so its eigenbasis is sinusoidal in c', chirped
      in c. eps re-solved by count10 in c' (gated: kappa=0 must give FAME's
      eps), q recomputed in c' at that eps.

All kinds first rebuild the EXACT training draw of the run (same
MultimodalRecordDataset, build_stratified_min1_subset, split, sampler) through
precompute_smooth_density's helpers, and can hard-verify it against the
published 300k draw (--expect-draw) so the controls provably see FAME's stars.

    PYTHONPATH=. python -m multimodal_alignment.scripts.precompute_graph_tables \
        --config configs/alignment/fame.yaml --kind perm \
        --out $FAME_OUT/multimodal_alignment/labeled_datasets/smoothctl_graph_perm_leakfree_tgtpred_full.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from multimodal_alignment.dataset import MODALITY_NAMES, normalize_label
from multimodal_alignment.scripts.precompute_smooth_density import (
    GridKDE, build_dataset, coordinates, expected_batch_neighbours,
    gaussian_density, sampler_measure, wmedian, wquantile)
from util.paths import load_yaml

TARGET_NBR = 10.0


def load_cfg(path: Path) -> tuple[dict, dict]:
    fc = load_yaml(path)
    return dict(fc.get("training", {})), dict(fc.get("alignment", {}))


def verify_draw(dataset, train_idx, val_idx, expect_path: str) -> dict:
    """Hard check against the published draw (align_subset_alpha1.npz:
    pool_ids / train_ids / val_ids, element by element)."""
    ids = np.asarray(dataset.ids, np.int64)
    ref = np.load(expect_path)
    chk = dict(pool_equal=bool(len(ids) == len(ref["pool_ids"])
                               and np.array_equal(ids, ref["pool_ids"])),
               train_equal=bool(np.array_equal(ids[train_idx], ref["train_ids"])),
               val_equal=bool(np.array_equal(ids[val_idx], ref["val_ids"])))
    print(f"[verify] {chk}")
    if not all(chk.values()):
        raise SystemExit(
            "[fatal] training draw differs from the published one. The master "
            "parquet / caches on this machine are not the ones FAME trained on.")
    return dict(draw_verified=True, **chk)


def postprocess_q(q_raw_train, measure, m_ok):
    """FAME's q post-processing: divide by the measure-weighted mean over the
    train members, floor at the measure-weighted 0.5th percentile."""
    wmean = float((measure[m_ok] * q_raw_train[m_ok]).sum() / measure[m_ok].sum())
    floor = float(wquantile(q_raw_train[m_ok] / wmean, measure[m_ok], 0.005)[0])
    return wmean, floor


# --------------------------------------------------------------------------
# perm
# --------------------------------------------------------------------------

def build_perm(dataset, train_idx, val_idx, measure, eps, seed):
    c_all = coordinates(dataset)
    rng = np.random.default_rng(seed)
    c_tr = c_all[train_idx].copy()
    c_va = c_all[val_idx].copy()
    for c in (c_tr, c_va):
        ok = np.isfinite(c).all(1)
        pos = np.where(ok)[0]
        c[pos] = c[rng.permutation(pos)]
    ok_tr = np.isfinite(c_tr).all(1)
    w_ref = measure[ok_tr] / measure[ok_tr].sum()
    kde = GridKDE(c_tr[ok_tr], w_ref)
    c_draw = np.concatenate([c_tr, c_va])
    fin = np.isfinite(c_draw).all(1)
    q_raw = np.full(len(c_draw), np.nan)
    q_raw[fin] = gaussian_density(kde, c_draw[fin], eps)
    q_raw_tr = q_raw[:len(train_idx)]
    wmean, floor = postprocess_q(q_raw_tr, measure, ok_tr)
    q = np.where(np.isfinite(q_raw), np.maximum(q_raw / wmean, floor), np.nan)
    qt = q[:len(train_idx)][ok_tr]
    clamp = float((measure[ok_tr] * (1 / qt > 20)).sum() / measure[ok_tr].sum())
    info = dict(eps=eps, seed=seed, q_wmean_raw=wmean, q_floor=floor,
                inv_q_clamp20_measure_frac=clamp,
                frac_coords_moved=float(np.mean(np.any(
                    c_all[train_idx][ok_tr] != c_tr[ok_tr], axis=1))))
    print(f"[perm] eps={eps:.6f} q floor {floor:.4f}; 1/q clamp(20) binds on "
          f"{clamp:.3%} of the measure; {info['frac_coords_moved']:.2%} of "
          "train stars got another star's coordinates")
    return {"perm": (c_draw.astype(np.float32), q.astype(np.float32), eps)}, info


# --------------------------------------------------------------------------
# warp
# --------------------------------------------------------------------------

U_TAIL = 3.0


def warp(c, centre, scale, kappa):
    """Per-coordinate monotone warp c' = m + s h(u), u = (c - m)/s:
    h(u) = sinh(kappa u)/kappa for |u| <= U_TAIL, continued linearly (C^1)
    with slope cosh(kappa U_TAIL) beyond, so tail stars (giants, Teff
    extremes) cannot blow the coordinate up exponentially. kappa = 0 is the
    identity. Local stretch dc'/dc = cosh(kappa min(|u|, U_TAIL))."""
    if kappa == 0:
        return c.copy()
    u = (c - centre) / scale
    uc = np.clip(u, -U_TAIL, U_TAIL)
    h = np.sinh(kappa * uc) / kappa + np.cosh(kappa * U_TAIL) * (u - uc)
    return centre + scale * h


def eps_count10(c_ref, w_ref, b_ok, lo=1e-4, hi=0.2, n_iter=40, h=5e-4):
    """FAME's count10 rule (precompute_smooth_density): the eps whose
    measure-weighted median expected in-batch neighbour count inside 3 eps
    is TARGET_NBR, by bisection, with the same GridKDE estimator."""
    kde = GridKDE(c_ref, w_ref, h=h)
    med = lambda e: wmedian(expected_batch_neighbours(kde, c_ref, e, b_ok), w_ref)
    if med(hi) < TARGET_NBR:
        raise SystemExit(f"[fatal] count10 bracket: median count {med(hi):.2f} "
                         f"< {TARGET_NBR} at eps={hi}")
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        if med(mid) >= TARGET_NBR:
            hi = mid
        else:
            lo = mid
    return float(hi), float(med(hi)), kde


def build_warp(dataset, train_idx, val_idx, measure, b_ok, kappa, fame_eps):
    """FAME's own (teff, logg) graph rebuilt in warped coordinates c' = g(c).
    Same node set, kernel, truncation, alpha=1 and normalisation; eps
    re-solved by count10 IN c'; q recomputed in c' at that eps with FAME's
    estimator (so alpha=1 is exact in c'). The VICReg measure is untouched
    (still FAME's q in c, from smooth_density_path).

    Gate: the same code path at kappa = 0 must reproduce FAME's eps (0.5%),
    i.e. any eps change is the warp, not the re-implementation of the rule."""
    c_all = coordinates(dataset)
    c_tr, c_va = c_all[train_idx], c_all[val_idx]
    ok_tr = np.isfinite(c_tr).all(1)
    w_ref = measure[ok_tr] / measure[ok_tr].sum()
    # centre/scale = UNWEIGHTED median / std of the ok train stars. The sampler
    # measure is far too concentrated for this (ESS 144 of 291k: its weighted
    # std is tiny and puts most stars at |u| >> 1, which asks for a
    # multi-TiB KDE grid).
    centre = np.median(c_tr[ok_tr], axis=0)
    scale = c_tr[ok_tr].std(axis=0)

    eps0, med0, _ = eps_count10(c_tr[ok_tr], w_ref, b_ok)
    rel = abs(eps0 - fame_eps) / fame_eps
    print(f"[warp] identity check (kappa=0): count10 eps {eps0:.6f} vs FAME "
          f"{fame_eps:.6f} (rel {rel:.2e}), median count {med0:.2f}")
    if rel > 5e-3:
        raise SystemExit("[fatal] kappa=0 does not reproduce FAME's eps; the "
                         "count10 rule here differs from the paper's")

    w_tr, w_va = warp(c_tr, centre, scale, kappa), warp(c_va, centre, scale, kappa)
    ext = np.nanmax(w_tr[ok_tr], 0) - np.nanmin(w_tr[ok_tr], 0)
    print(f"[warp] centre {np.round(centre, 4).tolist()} scale {np.round(scale, 4).tolist()}; "
          f"warped extent {np.round(ext, 3).tolist()} (normalised units)", flush=True)
    # GridKDE cell (pad 0.2 per side): FAME's 5e-4 unless the warped extent
    # (a few very hot outliers far out on the linear tail) would need > 2.5e8
    # cells; then the smallest cell that fits. Gate: cell <= 0.1 eps'.
    h = max(5e-4, float(np.sqrt(np.prod(ext + 0.4) / 2.5e8)))
    print(f"[warp] KDE cell {h:.2e} -> {np.prod((ext + 0.4) / h):.2e} cells", flush=True)
    eps, med, kde = eps_count10(w_tr[ok_tr], w_ref, b_ok, h=h)
    if h > 0.1 * eps:
        raise SystemExit(f"[fatal] KDE cell {h:.2e} > 0.1 eps' ({eps:.4f})")
    c_draw = np.concatenate([w_tr, w_va])
    fin = np.isfinite(c_draw).all(1)
    q_raw = np.full(len(c_draw), np.nan)
    q_raw[fin] = gaussian_density(kde, c_draw[fin], eps)
    wmean, floor = postprocess_q(q_raw[:len(train_idx)], measure, ok_tr)
    q = np.where(np.isfinite(q_raw), np.maximum(q_raw / wmean, floor), np.nan)
    qt = q[:len(train_idx)][ok_tr]
    clamp = float((measure[ok_tr] * (1 / qt > 20)).sum() / measure[ok_tr].sum())

    # how strongly the warp chirps the modes over the paper's Figure-1 window
    # (teff 4200-6800 K) and over the train-measure 5-95% range of each axis
    lo_hi = {"teff_fig1": normalize_label(np.array([4200.0, 6800.0]), "teff")}
    for j, lab in enumerate(("teff", "logg")):
        lo_hi[f"{lab}_p05_p95"] = wquantile(c_tr[ok_tr, j], w_ref, [0.05, 0.95])
    stretch = {}
    for k, (a, b) in lo_hi.items():
        j = 0 if k.startswith("teff") else 1
        x = np.linspace(a, b, 201)
        s = np.cosh(kappa * np.clip((x - centre[j]) / scale[j], -U_TAIL, U_TAIL))
        stretch[k] = dict(range=[float(a), float(b)], stretch_min=float(s.min()),
                          stretch_max=float(s.max()),
                          ratio=float(s.max() / s.min()))
    info = dict(kappa=kappa, u_tail=U_TAIL, kde_cell=h, warped_extent=ext.tolist(), centre=centre.tolist(), scale=scale.tolist(),
                eps_identity=eps0, eps_fame=fame_eps, eps_warped=eps,
                count_wmedian_warped=med, q_wmean_raw=wmean, q_floor=floor,
                inv_q_clamp20_measure_frac=clamp, stretch=stretch)
    print(f"[warp] kappa={kappa} centre {np.round(centre, 4).tolist()} scale "
          f"{np.round(scale, 4).tolist()} -> eps' {eps:.6f} (count {med:.2f}); "
          f"q floor {floor:.4f}; 1/q>20 on {clamp:.3%} of the measure")
    for k, v in stretch.items():
        print(f"[warp] dc'/dc over {k}: {v['stretch_min']:.2f} .. "
              f"{v['stretch_max']:.2f} (ratio {v['ratio']:.2f})")
    return {"warp": (c_draw.astype(np.float32), q.astype(np.float32), eps)}, info


# --------------------------------------------------------------------------
# zi
# --------------------------------------------------------------------------

def gather_tokens(dataset, draw_ids, mod, n_check=200, seed=0):
    """The exact token the dataset feeds FAME for each draw star having `mod`
    (== dataset._caches[mod].get(id)), read with sorted batched memmap access
    instead of one random read per star; spot-checked against get()."""
    cache = dataset._caches.get(mod)
    if cache is None:
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
    if getattr(cache, "_fallback_features", None) is not None:
        raise SystemExit(f"[fatal] {mod} cache has a fallback layer; gather "
                         "would not match get()")
    a2i = cache._anchor_to_idx
    rows, src = [], []
    for i, sid in enumerate(draw_ids):
        j = a2i.get(int(sid))
        if j is not None:
            rows.append(i)
            src.append(int(j))
    if not rows:
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
    rows = np.asarray(rows, np.int64)
    src = np.asarray(src, np.int64)
    # contiguous slab reads (sequential I/O) instead of per-row page faults:
    # a few % of a 40 GB memmap on NFS is far faster read as slabs.
    order = np.argsort(src)
    ss = src[order]
    X = np.empty((len(src), cache.dim), np.float32)
    slab = max(1, (256 << 20) // (cache.dim * cache.features.dtype.itemsize))
    k = 0
    while k < len(ss):
        a = ss[k]
        kb = np.searchsorted(ss, a + slab, side="left")
        block = np.asarray(cache.features[a:ss[kb - 1] + 1])
        X[order[k:kb]] = block[ss[k:kb] - a].astype(np.float32)
        k = kb
    rng = np.random.default_rng(seed)
    for k in rng.choice(len(rows), size=min(n_check, len(rows)), replace=False):
        ref = cache.get(int(draw_ids[rows[k]]))
        assert np.array_equal(np.asarray(ref, np.float32), X[k]), (mod, k)
    return rows, X


def pca_fit(X, d, dev):
    Xt = torch.from_numpy(X).to(dev)
    mu = Xt.mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(Xt - mu, q=min(d + 8, X.shape[1]), center=False,
                                niter=6)
    tot = float(((Xt - mu) ** 2).sum())
    evr = (S[:d] ** 2) / tot
    return mu.cpu(), V[:, :d].cpu(), evr.cpu().numpy()


def pca_apply(X, mu, V, dev, chunk=65536):
    out = []
    Vd, mud = V.to(dev), mu.to(dev)
    for i in range(0, len(X), chunk):
        out.append(((torch.from_numpy(X[i:i + chunk]).to(dev) - mud) @ Vd).cpu())
    return torch.cat(out).numpy()


def sqdist_chunks(A, B, dev, chunk=2048):
    """yields (i0, D2 [chunk, len(B)]) on device, exact fp32 pairwise sq dist."""
    Bt = torch.from_numpy(B).to(dev)
    bn = (Bt * Bt).sum(1)
    for i in range(0, len(A), chunk):
        At = torch.from_numpy(A[i:i + chunk]).to(dev)
        D2 = ((At * At).sum(1)[:, None] + bn[None, :] - 2.0 * At @ Bt.T).clamp_min(0)
        yield i, D2


def ball_mass_curves(Q, R, w_R, radii, dev):
    """P_w(|q - r| < radius) for each query q and each radius: [nQ, nR]."""
    r2 = torch.as_tensor(radii, device=dev, dtype=torch.float32) ** 2
    wR = torch.as_tensor(w_R, device=dev, dtype=torch.float32)
    out = np.empty((len(Q), len(radii)), np.float64)
    for i, D2 in sqdist_chunks(Q, R, dev, chunk=512):
        # mass inside each radius: sum_j w_j [D2_ij < r^2]
        m = torch.stack([(wR[None, :] * (D2 < rr)).sum(1) for rr in r2], 1)
        out[i:i + len(D2)] = m.cpu().numpy()
    return out


def kde_at(P, R, w_R, eps, dev):
    wR = torch.as_tensor(w_R, device=dev, dtype=torch.float32)
    out = np.empty(len(P), np.float64)
    for i, D2 in sqdist_chunks(P, R, dev):
        K = torch.exp(-D2 / (2 * eps * eps)) * (D2 < (3 * eps) ** 2)
        out[i:i + len(D2)] = (K * wR[None, :]).sum(1).double().cpu().numpy()
    return out


def singer_slope(X, w, dev, n=6000, seed=0):
    """Coifman-Singer log-log slope of S(e) = sum_ab w_a w_b exp(-D^2/2e^2) on
    a measure-weighted subsample; with this kernel convention max slope = d."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(X), size=min(n, len(X)), replace=False,
                      p=w / w.sum())
    Xs = torch.from_numpy(X[pick]).to(dev)
    D2 = torch.cdist(Xs, Xs).pow(2)
    med = float(D2.sqrt().median())
    es = np.exp(np.linspace(np.log(med * 1e-3), np.log(med * 3), 80))
    S = np.array([float(torch.exp(-D2 / (2 * e * e)).mean()) for e in es])
    sl = np.gradient(np.log(S), np.log(es))
    return es, sl


def build_zi(dataset, cfg, train_idx, val_idx, measure, b_ok, n_pca, dev, seed):
    ids = np.asarray(dataset.ids, np.int64)
    draw_ids = np.concatenate([ids[train_idx], ids[val_idx]])
    n_tr = len(train_idx)
    c_all = coordinates(dataset)
    ok_tr = np.isfinite(c_all[train_idx]).all(1)        # FAME's node set
    w_tr = np.where(ok_tr, measure, 0.0)
    w_tr = w_tr / w_tr.sum()
    rng = np.random.default_rng(seed)

    blocks, info = {}, {"blocks": {}}
    coords = {}
    for mod in MODALITY_NAMES:
        t0 = time.time()
        rows, X = gather_tokens(dataset, draw_ids, mod)
        if len(rows) == 0:
            continue
        tr_rows = rows[rows < n_tr]
        mu, V, evr = pca_fit(X[rows < n_tr], n_pca, dev)
        Z = pca_apply(X, mu, V, dev)
        # one global scale per block: median NN-free scale = rms radius
        scale = float(np.sqrt((Z[rows < n_tr] ** 2).sum(1).mean()))
        Z = (Z / scale).astype(np.float32)
        coords[mod] = (rows, Z)
        info["blocks"][mod] = dict(n_draw=int(len(rows)), n_train=int(len(tr_rows)),
                                   dim_in=int(X.shape[1]), n_pca=n_pca,
                                   pca_evr_sum=float(evr.sum()),
                                   pca_evr=[float(v) for v in evr], scale=scale)
        print(f"[zi] {mod:9s} {len(rows):7,} draw stars ({len(tr_rows):,} train), "
              f"{X.shape[1]}-d -> PCA{n_pca} EVR {evr.sum():.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        del X

    # ---- expected in-batch neighbour count per block as a function of eps ----
    # Queries: 8,000 ok train stars drawn uniformly; their measure weight is the
    # weight of the weighted median (FAME's count statistic is a measure-
    # weighted median over ok train stars).
    qpos = rng.choice(np.where(ok_tr)[0], size=min(8000, int(ok_tr.sum())),
                      replace=False)
    qw = w_tr[qpos] / w_tr[qpos].sum()
    mods = list(coords)
    radii_grid = {}
    count_curves = {}            # mod -> [nQ, nR] expected count (NaN if q not in mod)
    for mod in mods:
        rows, Z = coords[mod]
        in_tr = rows < n_tr
        R = Z[in_tr]
        w_R = w_tr[rows[in_tr]]
        pos_of = {int(r): k for k, r in enumerate(rows)}
        has = np.array([int(p) in pos_of for p in qpos])
        Qz = np.stack([Z[pos_of[int(p)]] for p in qpos[has]]) if has.any() else None
        med = float(np.median(np.sqrt(((R[:2000, None] - R[None, :2000]) ** 2).sum(-1))))
        radii = np.exp(np.linspace(np.log(med * 1e-3), np.log(med * 2), 120))
        radii_grid[mod] = radii
        cc = np.full((len(qpos), len(radii)), np.nan)
        if Qz is not None:
            # count inside 3 eps = (B_ok - 1) * P_measure(ball radius 3 eps);
            # the measure is over ALL ok train stars, non-members contribute 0
            cc[has] = (b_ok - 1) * ball_mass_curves(Qz, R, w_R, radii, dev)
        count_curves[mod] = cc

    def eps_for(mod, t):
        """count-t rule inside block mod: eps whose weighted median count over
        block members (among queries) is t."""
        cc = count_curves[mod]
        has = np.isfinite(cc[:, 0])
        med = np.array([wquantile(cc[has, j], qw[has], 0.5)[0]
                        for j in range(cc.shape[1])])
        r = np.interp(t, med, radii_grid[mod])        # med is monotone in r
        return r / 3.0

    def total_median(t):
        tot = np.zeros(len(qpos))
        for mod in mods:
            e = eps_for(mod, t)
            cc = count_curves[mod]
            j = np.searchsorted(radii_grid[mod], 3 * e)
            j = min(max(j, 1), len(radii_grid[mod]) - 1)
            r0, r1 = radii_grid[mod][j - 1], radii_grid[mod][j]
            a = (3 * e - r0) / (r1 - r0)
            v = (1 - a) * cc[:, j - 1] + a * cc[:, j]
            tot += np.nan_to_num(v, nan=0.0)
        return float(wquantile(tot, qw, 0.5)[0]), tot

    lo, hi = 0.05, TARGET_NBR
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if total_median(mid)[0] < TARGET_NBR:
            lo = mid
        else:
            hi = mid
    t_star = 0.5 * (lo + hi)
    tm, tot = total_median(t_star)
    info.update(t_per_block=t_star, total_count_wmedian=tm,
                total_count_wmean=float((qw * tot).sum()),
                frac_zero_expected=float((qw * (tot < 1)).sum()))
    print(f"[zi] per-block count rule t={t_star:.3f} -> summed expected in-batch "
          f"neighbours: weighted median {tm:.2f} (FAME count10 = 10), weighted "
          f"mean {(qw*tot).sum():.2f}, P(n<1) {info['frac_zero_expected']:.3f}")

    # ---- per-block eps, q, Coifman-Singer check -------------------------------
    for mod in mods:
        rows, Z = coords[mod]
        eps = float(eps_for(mod, t_star))
        in_tr = rows < n_tr
        R, w_R = Z[in_tr], w_tr[rows[in_tr]]
        q_raw = kde_at(Z, R, w_R, eps, dev)
        m_ok = ok_tr[rows[in_tr]]
        wmean, floor = postprocess_q(q_raw[in_tr], w_tr[rows[in_tr]], m_ok)
        q = np.maximum(q_raw / wmean, floor)
        es, sl = singer_slope(R[m_ok], w_R[m_ok], dev)
        dmax = float(sl.max())
        win = es[sl >= 0.9 * dmax]
        at = float(np.interp(np.log(eps), np.log(es), sl) / dmax)
        qt = q[in_tr][m_ok]
        clamp = float((w_R[m_ok] * (1 / qt > 20)).sum() / w_R[m_ok].sum())
        info["blocks"][mod].update(
            eps=eps, q_wmean_raw=wmean, q_floor=floor,
            singer_dhat=dmax, singer_window=[float(win.min()), float(win.max())],
            singer_frac_of_max_at_eps=at, inv_q_clamp20_frac=clamp)
        print(f"[zi] {mod:9s} eps={eps:.4f}  Coifman-Singer d_hat={dmax:.2f}, "
              f"90% window [{win.min():.4f}, {win.max():.4f}], eps at "
              f"{at:.0%} of max; q floor {floor:.3f}; 1/q>20 on {clamp:.2%}",
              flush=True)
        c_full = np.full((len(draw_ids), Z.shape[1]), np.nan, np.float32)
        q_full = np.full(len(draw_ids), np.nan, np.float32)
        c_full[rows] = Z
        q_full[rows] = q.astype(np.float32)
        blocks[mod] = (c_full, q_full, eps)
    return blocks, info


# --------------------------------------------------------------------------
# how physical is the graph? (replayed batches, model-free)
# --------------------------------------------------------------------------

def physicality(dataset, train_idx, measure, blocks, phys_eps, n_batches, B, seed):
    """Replay real batches under the sampler measure, build FAME's physical
    alpha=0 kernel and the control's kernel on the SAME ok nodes, and report
    (i) cosine similarity of the two edge-weight matrices and (ii) the
    edge-weighted mean |delta teff| and |delta logg| (in K / dex) of each graph
    against a random-pair baseline. Model-free: depends only on the graph."""
    c_all = coordinates(dataset)
    c_tr = c_all[train_idx]
    ok = np.isfinite(c_tr).all(1)
    rng = np.random.default_rng(seed)
    p = measure / measure.sum()
    cos, dT_c, dG_c, dT_p, dG_p, dT_r, dG_r = [], [], [], [], [], [], []
    for _ in range(n_batches):
        pick = rng.choice(len(c_tr), size=B, replace=True, p=p)
        pick = pick[ok[pick]]
        c = c_tr[pick]
        D2 = ((c[:, None] - c[None]) ** 2).sum(-1)
        Kp = np.exp(-D2 / (2 * phys_eps ** 2)) * (D2 < (3 * phys_eps) ** 2)
        np.fill_diagonal(Kp, 0)
        Kc = np.zeros_like(Kp)
        for _b, (cb, qb, eb) in blocks.items():
            x = cb[pick]
            has = np.isfinite(x).all(1)
            x0 = np.where(has[:, None], x, 0)
            d2 = ((x0[:, None] - x0[None]) ** 2).sum(-1)
            kb = np.exp(-d2 / (2 * eb * eb)) * (d2 < (3 * eb) ** 2)
            kb *= has[:, None] & has[None, :]
            np.fill_diagonal(kb, 0)
            Kc += kb
        nrm = np.linalg.norm(Kp) * np.linalg.norm(Kc)
        if nrm > 0:
            cos.append(float((Kp * Kc).sum() / nrm))
        dT = np.abs(c[:, None, 0] - c[None, :, 0]) * 4500.0     # K
        dG = np.abs(c[:, None, 1] - c[None, :, 1]) * 5.0        # dex
        for K, lT, lG in ((Kc, dT_c, dG_c), (Kp, dT_p, dG_p)):
            if K.sum() > 0:
                lT.append(float((K * dT).sum() / K.sum()))
                lG.append(float((K * dG).sum() / K.sum()))
        off = ~np.eye(len(c), dtype=bool)
        dT_r.append(float(dT[off].mean()))
        dG_r.append(float(dG[off].mean()))
    out = dict(n_batches=n_batches,
               cos_control_vs_fame_kernel=float(np.mean(cos)) if cos else None,
               edge_dteff_K=dict(control=float(np.mean(dT_c)), fame=float(np.mean(dT_p)),
                                 random_pairs=float(np.mean(dT_r))),
               edge_dlogg_dex=dict(control=float(np.mean(dG_c)), fame=float(np.mean(dG_p)),
                                   random_pairs=float(np.mean(dG_r))))
    print(f"[physicality] kernel cosine control-vs-FAME {out['cos_control_vs_fame_kernel']:.3f}; "
          f"edge-weighted |dTeff| control {out['edge_dteff_K']['control']:.0f} K / FAME "
          f"{out['edge_dteff_K']['fame']:.0f} K / random {out['edge_dteff_K']['random_pairs']:.0f} K; "
          f"|dlogg| {out['edge_dlogg_dex']['control']:.3f} / {out['edge_dlogg_dex']['fame']:.3f} / "
          f"{out['edge_dlogg_dex']['random_pairs']:.3f} dex")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="arm yaml (training+alignment)")
    ap.add_argument("--kind", required=True, choices=["perm", "zi", "warp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-draw", default="",
                    help="align_subset_alpha1.npz (published pool/train/val ids); hard-fail on mismatch")
    ap.add_argument("--n-pca", type=int, default=16)
    ap.add_argument("--kappa", type=float, default=1.0,
                    help="warp strength (kind warp), in units of the train-measure std")
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--physicality-batches", type=int, default=200)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"[fatal] {out} exists; refusing to overwrite a frozen artifact")
    t0 = time.time()
    cfg, acfg = load_cfg(Path(args.config))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    train_idx, val_idx, measure, sinfo = sampler_measure(dataset, cfg)
    train_idx = np.asarray(train_idx, np.int64)
    val_idx = np.asarray(val_idx, np.int64)
    meta = dict(kind=args.kind, config=str(args.config), sampler=sinfo,
                seed=args.seed)
    if args.expect_draw:
        meta.update(verify_draw(dataset, train_idx, val_idx, args.expect_draw))
    ids = np.asarray(dataset.ids, np.int64)
    draw_ids = np.concatenate([ids[train_idx], ids[val_idx]])
    c_all = coordinates(dataset)
    ok_frac_w = float((measure * np.isfinite(c_all[train_idx]).all(1)).sum())
    B = int(cfg["batch_size"])
    b_ok = B * ok_frac_w
    phys_eps = float(acfg["smooth_eps"])

    if args.kind == "perm":
        blocks, info = build_perm(dataset, train_idx, val_idx, measure, phys_eps,
                                  args.seed)
    elif args.kind == "warp":
        blocks, info = build_warp(dataset, train_idx, val_idx, measure, b_ok,
                                  args.kappa, phys_eps)
        meta["kappa"] = args.kappa
    else:
        blocks, info = build_zi(dataset, cfg, train_idx, val_idx, measure, b_ok,
                                args.n_pca, dev, args.seed)
    meta["build"] = info
    meta["physicality"] = physicality(
        dataset, train_idx, measure,
        {b: (c[:len(train_idx)], q[:len(train_idx)], e)
         for b, (c, q, e) in blocks.items()},
        phys_eps, args.physicality_batches, B, args.seed)
    meta["elapsed_s"] = time.time() - t0

    arrays = dict(kind=np.array(args.kind), blocks=np.array(list(blocks)),
                  star_ids=draw_ids)
    for b, (c, q, e) in blocks.items():
        arrays[f"c_{b}"] = c
        arrays[f"q_{b}"] = q
        arrays[f"eps_{b}"] = np.array(e, np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
