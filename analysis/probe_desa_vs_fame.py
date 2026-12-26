#!/usr/bin/env python3
"""DESA vs FAME on our labels, frozen-ridge, paired on identical stars.

VIEWS (7)
---------
    desa_proj       (262) `embedding_projections` = (lc_emb + spec_emb) @ eigenvectors
                    -- the COMBINED aligned DESA embedding (nn/train.py:915).
                    🚩 DESA's documentation calls the main product `final_features_*.npy`;
                    that file does not exist in this code path and the string
                    appears nowhere in src/ or util/. This is the real one.
    desa_proj_lc    (262) `embedding_projections_1` -- the LC arm ALONE.
    desa_proj_spec  (262) `embedding_projections_2` -- the spectra arm ALONE.
                    🔑 With FAME's uni arms they give a MODALITY-ISOLATED comparison
                    between two alignment models, which is the only way to see
                    whether DESA's combined arm is carried by one modality.
    desa_embs       (524) `concat(spec_emb, lc_emb)` -- the DualFormer's OUTPUT,
                    taken straight. 🛑 NOT "pre-alignment": `dual_attention.py:682`
                    returns emb1/emb2 after every cross-attention layer and the
                    final LayerNorm, and the DUALITY LOSS OPERATES ON THEM. An
                    earlier version of this file called them pre-alignment and
                    built a false "their alignment is a wash" finding on it.
                    `desa_proj` is the SAME aligned space
                    read out more lossily -- summed, then eigen-projected to half
                    the width -- which is why embs >= proj on 12/18 rows. That is
                    a fact about the READOUT. **`embs` is the arm to quote.**
    fame_keplam     FAME restricted to kepler_lc + lamost = DESA's INPUT-MATCHED arm.
    fame_keplam_pca FAME-keplam sliced to DESA's 262 dims. Answers the standing
                    caveat that desa_proj (262) is narrower than fame_keplam
                    (512) and that desa_embs (524) scores better -- i.e. whether
                    part of DESA's deficit is eigenspace COMPRESSION rather than
                    representation. PCA is unsupervised and fit on the sample,
                    so it leaks no label.
    fame_full       FAME with all six modalities.

SPLITS
------
    clean  stars DESA never trained on (its val-only + never-seen) -- the result
    all    every DESA-usable star -- an in-sample UPPER BOUND for DESA

🔑 WHY THIS VENUE AND NOT THE GYRO BENCHMARK. On the Kepler-field gyro split an
XGB on just (Prot, colour) beats every model, because `angus23` ages ARE a
function of those two inputs. On THIS sample the
same control scores R2 = -0.005 while FAME's latent scores 0.540 -- so the
labels are not recoverable from the inputs and the venue is interpretable.

✅ SUPERVISION IS SYMMETRIC -- teff/logg/feh/logprot ARE fair.
DESA was supervised on Teff/logg/Prot/FeH/Rstar/RUWE during pretraining, and so
were FAME's modality encoders (Teff/logg/[Fe/H] on the spectra side, Prot on the
Kepler side). Both models arrive at the frozen probe having seen those labels, so
these targets are a like-for-like comparison, not a DESA home game. An earlier
version of this file said the opposite and restricted the comparison to
age/activity; that restriction is LIFTED and cost us 9 of 12 targets.
⚠️ Still NOT quality claims, for a different reason: `RUWE` is in FAME's 13-d
gaia aux, so it measures input preservation on our side.
Report it, mark it.

TARGETS come from `build_targets` in probe_lsmooth_learning_curve -- the SAME
definitions the AION comparison uses, so the two studies are numerically
comparable target by target.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

MODS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]
ALPHAS = np.logspace(-4, 6, 41)
N_GRID = [200, 500, 1000, 2000, 4000]


def ridge_cv(Xtr, ytr, Xte, alphas=ALPHAS):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    Uty = U.T @ (ytr - ym)
    best, bp = np.inf, None
    for a in alphas:
        d = s / (s ** 2 + a)
        hat = (U * (s * d)).sum(1)
        resid = (ytr - ym) - U @ (s * d * Uty)
        err = np.mean((resid / np.clip(1 - hat, 1e-6, None)) ** 2)
        if err < best:
            best, bp = err, Vt.T @ (d * Uty)
    return Xte @ bp + ym


def r2(p, t):
    return 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)


def auc(p, t):
    """Rank AUC. The binarity channels are 1.4-3.8% positive on this sample, so
    R2 on a 0/1 label would be dominated by the majority class."""
    o = np.argsort(p)
    rank = np.empty(len(p), float)
    rank[o] = np.arange(1, len(p) + 1)
    npos, nneg = (t == 1).sum(), (t == 0).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    return (rank[t == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desa-dir", required=True)
    ap.add_argument("--fame", required=True)
    ap.add_argument("--keys", required=True, help="desa_meta_keys.csv (gaia/KID/obsid)")
    ap.add_argument("--split", required=True, help="desa_split.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--desa-split", default="train",
                    help="which DESA output split to read; 'train' holds ALL our "
                         "stars in ONE file under ONE eigenbasis. The eigenvectors "
                         "are written per split, so stitching val+test would mix "
                         "two different bases.")
    ap.add_argument("--targets", default="age,activity,logprot,vsini,binarity")
    ap.add_argument("--catalog-targets", default="teff,logg,feh,RUWE",
                    help="catalog controls; supervision is symmetric so these "
                         "are fair (see module docstring). RUWE is in FAME's "
                         "gaia aux -- input preservation, mark it.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, "multimodal_alignment/evaluation/fine_tune")
    import datasets as D

    sp = args.desa_split
    pred = pd.read_csv(glob.glob(f"{args.desa_dir}/preds_*_{sp}.csv")[0])

    def _proj(tag):
        """`embedding_projections{,_1,_2}_*`. The unsuffixed file is the COMBINED
        arm, `_1` the LC arm, `_2` the spectra arm (nn/train.py:910-918)."""
        g = glob.glob(f"{args.desa_dir}/embedding_projections{tag}_*_{sp}.npy")
        if not tag:                      # exclude the _1/_2 siblings
            g = [f for f in g if "_1_" not in f and "_2_" not in f]
        if not g:
            raise SystemExit(f"[fatal] no embedding_projections{tag}_*_{sp}.npy")
        return np.load(g[0])

    proj, proj_lc, proj_spec = _proj(""), _proj("_1"), _proj("_2")
    embs = np.load(glob.glob(f"{args.desa_dir}/embs_*_{sp}.npy")[0])
    assert len(pred) == len(proj) == len(embs) == len(proj_lc) == len(proj_spec), \
        "DESA rows misaligned"
    # zero-filled rows = the loader silently substituted a missing LC/spectrum
    dead = (~np.isfinite(proj).all(1)) | (np.abs(proj).max(1) == 0)
    print(f"[desa] {len(pred)} rows | proj{proj.shape} embs{embs.shape} | "
          f"{dead.sum()} zero/non-finite rows dropped", flush=True)

    keys = pd.read_csv(args.keys).dropna(subset=["KID"])
    keys["KID"] = keys["KID"].astype("int64")
    k2g = dict(zip(keys.KID, keys.gaia_source_id.astype("int64")))
    pred["gaia"] = pred.kid.astype("int64").map(k2g)

    F = np.load(args.fame, allow_pickle=True)
    fsid = F["star_ids"].astype("int64")
    fpos = {int(s): i for i, s in enumerate(fsid)}

    z = np.load(args.split)
    clean_ids = set(z["gaia_source_id"][(z["desa_val"] & ~z["desa_train"])
                                        | z["desa_unseen"]].astype("int64").tolist())

    ok = (~dead) & pred.gaia.notna().to_numpy() & pred.gaia.map(
        lambda g: int(g) in fpos if g == g else False).to_numpy()
    pred = pred[ok].reset_index(drop=True)
    proj, embs, proj_lc, proj_spec = proj[ok], embs[ok], proj_lc[ok], proj_spec[ok]
    gid = pred.gaia.astype("int64").to_numpy()
    fidx = np.array([fpos[int(g)] for g in gid])
    is_clean = np.array([int(g) in clean_ids for g in gid])
    print(f"[join] {len(gid)} stars matched to FAME features | "
          f"clean (DESA-unseen) {is_clean.sum()}", flush=True)

    keplam = np.concatenate(
        [F[f"{p}__{m}"][fidx] for p in ("shared", "residual")
         for m in ("kepler_lc", "lamost")], 1)
    views = {
        "desa_proj": proj,
        "desa_proj_lc": proj_lc,
        "desa_proj_spec": proj_spec,
        "desa_embs": embs,
        "fame_keplam": keplam,
        "fame_full": np.concatenate(
            # FAME_ASTROMETRY=1 adds the astrometry token (runs with aux_always_present); unset = old six-survey view
            [F[f"{p}__{m}"][fidx] for p in ("shared", "residual") for m in MODS + ["astrometry"] * bool(os.environ.get("FAME_ASTROMETRY"))], 1),
        # 🔑 FAME's SINGLE-modality arms, the direct partners of desa_proj_lc /
        # desa_proj_spec. Without these the modality-isolated section compares
        # DESA only against itself; with them it is a real head-to-head:
        # fame_kepler vs desa_proj_lc (same light curve), fame_lamost vs
        # desa_proj_spec (same spectrum).
        "fame_kepler": np.concatenate(
            [F[f"{p}__kepler_lc"][fidx] for p in ("shared", "residual")], 1),
        "fame_lamost": np.concatenate(
            [F[f"{p}__lamost"][fidx] for p in ("shared", "residual")], 1),
    }
    # Dimension-matched FAME arm. Unsupervised, fit on this sample only, so no
    # label leaks; it exists purely to separate "DESA's space is narrower" from
    # "DESA's space is worse".
    if keplam.shape[1] > proj.shape[1]:
        from sklearn.decomposition import PCA
        fin = np.isfinite(keplam).all(1)
        p = PCA(n_components=proj.shape[1], random_state=0).fit(keplam[fin])
        out = np.full((len(keplam), proj.shape[1]), np.nan)
        out[fin] = p.transform(keplam[fin])
        views["fame_keplam_pca"] = out
        print(f"[pca ] fame_keplam {keplam.shape[1]} -> {proj.shape[1]} dims, "
              f"explained variance {p.explained_variance_ratio_.sum():.3f}")
    for k, v in views.items():
        print(f"  {k:15s} dim={v.shape[1]}")

    # 🔑 SAME target definitions as the AION comparison -- build_targets is keyed
    # on the full features file, so index its arrays with `fidx` to land on our
    # DESA-matched stars.
    sys.path.insert(0, "analysis")
    from probe_lsmooth_learning_curve import build_targets
    want = [t.strip() for t in args.targets.split(",") if t.strip()]
    cat = tuple(t.strip() for t in args.catalog_targets.split(",") if t.strip())
    targets = {k: dict(v, y=np.asarray(v["y"], float)[fidx])
               for k, v in build_targets(F, want, catalog=cat).items()}
    print(f"[tgts] {list(targets)}", flush=True)

    from ridge_gpu import make_ridge          # 28 h on our 8 pinned cores -> min
    ridge = make_ridge(args.device)
    print(f"[ridge] device={args.device}", flush=True)

    rows = []
    rng = np.random.RandomState(args.seed)
    for tname, tinfo in targets.items():
        y = tinfo["y"]
        binary = tinfo["kind"] == "binary"
        metric = auc if binary else r2
        for split_name, smask in (("clean", is_clean), ("all", np.ones(len(gid), bool))):
            base = smask & np.isfinite(y)
            for V in views.values():        # a view with NaNs would score NaN
                base &= np.isfinite(V).all(1)
            if binary:
                pos, neg = int((y[base] == 1).sum()), int((y[base] == 0).sum())
                if min(pos, neg) < 50:
                    print(f"[skip] {tname}/{split_name}: {pos} pos / {neg} neg",
                          flush=True)
                    continue
            if base.sum() < 300:
                print(f"[skip] {tname}/{split_name}: {base.sum()} stars", flush=True)
                continue
            idx = np.flatnonzero(base)
            n_te = max(100, int(0.25 * len(idx)))
            for n_tr in N_GRID:
                if n_tr > len(idx) - n_te:
                    continue
                for rep in range(args.repeats):
                    perm = rng.permutation(idx)
                    te, tr = perm[:n_te], perm[n_te:n_te + n_tr]
                    sc = {k: metric(ridge(V[tr].astype(np.float64), y[tr],
                                          V[te].astype(np.float64), ALPHAS), y[te])
                          for k, V in views.items()}
                    rows.append(dict(target=tname, kind=tinfo["kind"],
                                     split=split_name, n_stars=len(idx),
                                     n_train=n_tr, rep=rep, **sc))
            d = pd.DataFrame(rows)
            d = d[(d.target == tname) & (d.split == split_name)]
            if d.empty:
                continue
            d = d[d.n_train == d.n_train.max()]
            msg = "  ".join(f"{k} {d[k].mean():.3f}" for k in views)
            print(f"{tname:20s} {split_name:5s} {'AUC' if binary else 'R2 '} "
                  f"n={len(idx):5d} ntr={int(d.n_train.max()):5d} | {msg}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\n[out] {args.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
