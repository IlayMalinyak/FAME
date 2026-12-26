#!/usr/bin/env python3
"""Table 1 (FAME vs AION-1) replay of analysis/probe_aion_vs_fame.py, fitting
only the cells the table reports, ONE VIEW IN MEMORY AT A TIME (memory is
capped at 64 GB; holding all six block-pooled AION views as in the probe is
~22 GB float32 and was OOM-killed).

Byte-identical protocol, reproduced from probe_aion_vs_fame.py:
  * views: FAME `fame_gaia` (shared+residual gaia) and `fame_full` (6x(64+192)),
    plus the six BLOCK-pooled AION embeddings of `aion_vs_fame_blk_full`
    (mmblk/gaiablk x base/large/xlarge);                        [:165-236]
  * intersection = has_aion (AND over AION files) & [~exclude] & finite label
    & finite in every view;                                     [:167-224, 287-291]
  * targets from build_targets(F, age,activity,vsini,logprot + catalog
    teff,logg,feh,plx,RUWE) in that dict order; binarity dropped (it comes
    last, so no earlier draw moves);                            [:251-253]
  * ONE rng0 = RandomState(seed) shuffles every target's index list in order
    (the shuffle is replayed for non-table targets too);        [:282-306]
  * n_te = max(200, round(0.25 n)); subsample for (n_tr, rep) =
    RandomState(seed*1000+rep).choice(pool, n_tr, replace=False) -- independent
    of target and of other n_tr, so fitting only the largest n_tr is exact;
                                                                [:305-315]
  * ridge = probe_lsmooth_learning_curve.ridge_loocv (== ridge_gpu 'cpu'),
    ALPHAS = logspace(-4,6,41); R^2 = 1-SSres/SStot.            [:84, 92-96, 256]
Embeddings are stored float32 on disk and cast to float64 per subsample, as the
probe's astype(np.float64) does (exact).
Usage: aion_table1.py --out X.csv [--exclude ids.npy] [--targets t1,t2] [--views v1,v2]
"""
import argparse, gc, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathfix  # noqa
M = pathfix.M
os.chdir(M)
for p in (M, f"{M}/analysis", f"{M}/multimodal_alignment/evaluation/fine_tune"):
    sys.path.insert(0, p)
import datasets as D  # noqa
pathfix.patch_module(D)
from probe_lsmooth_learning_curve import ALPHAS, CATALOG_TARGETS, MODS, build_targets, ridge_loocv  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--exclude", default="")
ap.add_argument("--targets", default="activity,logprot,vsini,feh,age,teff,logg")
ap.add_argument("--views", default="")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--alpha-floor", type=float, default=None)
ap.add_argument("--ntr", default="max", help="'max' or comma list of n_train to fit")
ap.add_argument("--device", default="cpu")
# Options below are off by default; the defaults reproduce the main external table.
ap.add_argument("--fame", default="", help="FAME features npz (<run>/features_permod/features_test.npz)")
ap.add_argument("--aion-dir", default="", help="folder of the six block-pooled AION files re-keyed to --fame "
                "(analysis/reindex_emb_to_dump.py); default: the published aion_inputs")
ap.add_argument("--fame-astrometry", action="store_true", help="fame_full also reads the astrometry "
                "token (7th modality of the aux_as_modality runs); zeros where the token is absent")
ap.add_argument("--fame-sub", nargs="*", default=[], help="name=mod1+mod2: FAME view from the shared+residual "
                "tokens of these modalities only (input-matched rows against a baseline), e.g. fame_gaia_astro=gaia+astrometry")
ap.add_argument("--probe", choices=["ridge", "mlp", "mlpgrid"], default="ridge")
ap.add_argument("--restrict", default="", help="npz of per-target star ids (key = target): only these stars are "
                "labelled for that target, train and test. Targets without a key are skipped. Folds differ from Table 1.")
ap.add_argument("--pca", type=int, default=0, help="project every view to this many principal components, fitted on "
                "the training subsample of each fit; views narrower than this are left as they are")
ap.add_argument("--extra-view", nargs="*", default=[], help="name=path.npz of another model's embedding (keys star_ids, "
                "aion_emb, has_aion; FAME star order). Probed on the Table 1 star set; a Table 1 star it lacks is an error.")
ap.add_argument("--add-labels", action="store_true", help="also fit every view with the catalogue "
                "(Teff, log g, [Fe/H]) columns (<view>+lab, <view>+lab_unpen) and a labels_only arm; ridge only")
ap.add_argument("--ls-subset", action="store_true",
                help="also score each fit on the test stars that have Legacy Survey data (<view>__ls)")
ap.add_argument("--concat", nargs="*", default=[], help="name=v1+v2+...: ridge on the column-stacked views; adds "
                "<name> (plain) and <name>_bs (each block weighted 1/sqrt(width) after standardising)")
ap.add_argument("--eigh", action="store_true", help="GPU ridge via eigh of the Gram side instead of SVD (same fit)")
ap.add_argument("--test-ids", default="", help="npz of per-target star ids: test on exactly these (Table 1 universe, "
                "labelled), train at the Table 1 budget on that target's other stars")
ap.add_argument("--save-preds", default="", help="npz of test predictions per target|rep|view, plus target|te, target|y")
a = ap.parse_args()
alphas = ALPHAS if a.alpha_floor is None else ALPHAS[ALPHAS >= a.alpha_floor]
if a.device != "cpu":      # the probe itself ran with ridge_gpu on cuda
    from ridge_gpu import ridge_loocv_torch, ridge_loocv_torch_eigh
    if a.eigh:      # same fit as the SVD path (max |dpred| 1e-13 in tests), ~20x faster on wide designs
        ridge_loocv_torch = ridge_loocv_torch_eigh
    ridge_loocv = lambda Xtr, ytr, Xte, al, _d=a.device: ridge_loocv_torch(Xtr, ytr, Xte, al, _d)  # noqa: E731
else:
    ridge_loocv_torch = None


# Grid of 8 settings (hidden width, lr, weight decay), chosen by us. The first is the untuned default.
MLP_GRID = [(h, lr, wd) for h in (256, 1024) for lr in (1e-3, 3e-4) for wd in (1e-2, 1e-1)]


def mlp_grid_probe(Xtr, ytr, Xte, seed, dev):
    """Per fit, pick the grid setting with the lowest validation loss on the 15 % carve of the
    training subsample (test stars never seen). Returns (pred, index of the chosen setting)."""
    fits = [mlp_probe(Xtr, ytr, Xte, seed, dev, h, lr, wd, True) for h, lr, wd in MLP_GRID]
    k = int(np.argmin([v for _, v in fits]))
    return fits[k][0], k


from review_label_cols import mlp_probe  # noqa: E402  (moved there unchanged, shared with b3_attnpool_probe.py)


def pca_fit_project(Xtr, Xte, k, dev):
    """Top-k principal components of the training subsample (float64 eigh of the covariance)."""
    import torch
    A = torch.as_tensor(Xtr, dtype=torch.float64, device=dev)
    mu = A.mean(0)
    A = A - mu
    _, vec = torch.linalg.eigh(A.T @ A)
    W = vec[:, -k:]
    B = torch.as_tensor(Xte, dtype=torch.float64, device=dev) - mu
    return (A @ W).cpu().numpy(), (B @ W).cpu().numpy()


N_GRID = [200, 500, 1000, 2000, 5000, 10000, 20000]
LOGS = f"{pathfix.FAME_OUT}/multimodal_alignment/logs"
FAME = f"{LOGS}/fame/features_permod/features_test.npz"
AION = [("aion_mmblk_base", "aion_base_mm_blk_emb"), ("aion_gaiablk_base", "aion_base_blk_emb"),
        ("aion_mmblk_large", "aion_large_mm_blk_emb"), ("aion_gaiablk_large", "aion_large_blk_emb"),
        ("aion_mmblk_xlarge", "aion_xlarge_mm_blk_emb"), ("aion_gaiablk_xlarge", "aion_xlarge_blk_emb")]
# Gaia blocks only (gaia_xp, gaia_scalar = the first 2 of 5 blocks) of the joint and of the
# Gaia-only pass: does adding Legacy Survey inputs change what the Gaia tokens carry?
GAIA_SLICE = {f"{n}_gaiablocks": n for n, _ in AION}
# SEPARATE passes. Gaia blocks from the Gaia-only pass + the non-Gaia blocks from a pass
# without Gaia tokens (cluster/external_appendix.sbatch lsonly). Stars with no non-Gaia input get zeros
# there, exactly as an absent block does in the joint pass.
SEP = {f"aion_sepblk_{s_}": s_ for s_ in ("base", "large", "xlarge")}
AION_DIR = a.aion_dir or f"{LOGS}/aion_inputs"
t0 = time.time()
F = np.load(a.fame or FAME, allow_pickle=True)
fids = F["star_ids"].astype("int64")
fame = {"fame_gaia": np.concatenate([F[c] for c in ("shared__gaia", "residual__gaia")], axis=1),
        "fame_full": np.concatenate([F[f"{p}__{m}"] for m in list(MODS) + ["astrometry"] * a.fame_astrometry for p in ("shared", "residual")], axis=1)}

for kv in a.fame_sub:
    k_, ms_ = kv.split("=", 1)
    fame[k_] = np.concatenate([F[f"{p}__{m}"] for m in ms_.split("+") for p in ("shared", "residual")], axis=1)

# ---- pass 1: has_aion and the finite-in-every-view mask, one file at a time
has_aion = np.ones(len(fids), bool)
finite_all = np.ones(len(fids), bool)
for name, f in AION:
    A = np.load(f"{AION_DIR}/{f}.npz")
    assert np.array_equal(A["star_ids"].astype("int64"), fids), name
    has_aion &= A["has_aion"].astype(bool)
    E = A["aion_emb"]; finite_all &= np.isfinite(E).all(axis=1); del E, A; gc.collect()
    print(f"[pass1] {name} done", flush=True)
for k, v in fame.items():
    finite_all &= np.isfinite(v).all(axis=1)
print(f"[load] has_aion {has_aion.sum()}  finite_all {finite_all.sum()}", flush=True)
if a.exclude:
    drop = np.isin(fids, np.load(a.exclude).astype("int64"))
    print(f"[arm ] EXCLUDING {int(drop.sum())} ({int((drop & has_aion).sum())} embeddable) -> {int((has_aion & ~drop).sum())} remain", flush=True)
    has_aion &= ~drop

# ---- folds and draws (exact replay of the probe's stream)
want = ["age", "activity", "vsini", "logprot"]
targets = build_targets(F, want, catalog=CATALOG_TARGETS)
print("[tgts]", list(targets), flush=True)
table_t = a.targets.split(",")
rng0 = np.random.RandomState(a.seed)
plan = []
restrict = np.load(a.restrict) if a.restrict else None
test_ids = np.load(a.test_ids) if a.test_ids else None
for tname, tinfo in targets.items():
    y = np.asarray(tinfo["y"], float)
    if restrict is not None:
        if tname not in restrict.files:
            continue
        y = np.where(np.isin(fids, restrict[tname].astype("int64")), y, np.nan)
    idx = np.flatnonzero(has_aion & np.isfinite(y) & finite_all)
    if len(idx) < 400:
        print(f"[skip] {tname}: {len(idx)}"); continue
    perm = idx.copy(); rng0.shuffle(perm)
    n_te = max(200, int(round(0.25 * len(perm))))
    te, pool = perm[:n_te], perm[n_te:]
    if tname not in table_t:
        print(f"[replay] {tname}: shuffled n={len(idx)} (not fitted)", flush=True); continue
    grid = [n for n in N_GRID if n <= len(pool)]
    if test_ids is not None:   # test = the given stars; train at the Table 1 budget on the rest of the target's stars
        budget, u = max(grid), np.isin(fids[perm], test_ids[tname].astype("int64"))
        te, pool = perm[u], perm[~u]
        grid = [budget if budget <= len(pool) else max(n for n in N_GRID if n <= len(pool))]
        print(f"[test-ids] {tname}: Table 1 budget {budget}, test {len(te)}, train pool {len(pool)}", flush=True)
        if len(te) < 2:
            print(f"[skip] {tname}: {len(te)} test stars"); continue
    ntrs = [max(grid)] if a.ntr == "max" else [int(x) for x in a.ntr.split(",") if int(x) in grid]
    print(f"### {tname} n={len(idx)} pool={len(pool)} test={len(te)} fit n_tr={ntrs}", flush=True)
    for n_tr in ntrs:
        for rep in range(5):
            sub = np.random.RandomState(a.seed * 1000 + rep).choice(pool, size=n_tr, replace=False)
            plan.append(dict(target=tname, n_train=n_tr, n_pool=len(pool), n_test=len(te), rep=rep, y=y, sub=sub, te=te))

# ---- pass 2: fit, one view at a time
rows = [{k: v for k, v in p.items() if k not in ("y", "sub", "te")} for p in plan]
views = [n for n, _ in AION] + list(fame) + list(GAIA_SLICE)
if a.views:
    views += [v for v in SEP if v in a.views.split(",")]
EXTRA = dict(kv.split("=", 1) for kv in a.extra_view)
views += list(EXTRA)
CONCAT = {k: v.split("+") for k, v in (kv.split("=", 1) for kv in a.concat)}
views += [n + sfx for n in CONCAT for sfx in ("", "_bs")]
has_ls = np.load(f"{AION_DIR}/aion_large_mm_blk_emb.npz")["has_ls"].astype(bool) if a.ls_subset else None
if a.views:
    views = [v for v in views if v in a.views.split(",")]
def load_view(vname):
    if vname in fame:
        V = fame[vname]
    elif vname in EXTRA:
        Z_ = np.load(EXTRA[vname])
        assert np.array_equal(Z_["star_ids"].astype("int64"), fids), vname
        V = Z_["aion_emb"]
        used = np.unique(np.concatenate([np.concatenate([p["sub"], p["te"]]) for p in plan]))
        miss = used[~np.isfinite(V[used]).all(1)]
        # A handful of stars may be outside the other model's input domain (SpecCLIP: 550 nm flux <= 0). Keeping the
        # Table 1 folds matters more than those stars, so they get the mean embedding (neutral after the probe's
        # standardisation). More than 0.1 % missing is treated as a broken input, not a domain edge.
        assert len(miss) <= 1e-3 * len(used), f"{vname}: {len(miss)} of {len(used)} Table 1 stars have no embedding"
        if len(miss):
            V = V.copy()
            V[miss] = np.nanmean(V[used], 0)
            print(f"[extra] {vname}: {len(miss)} of {len(used)} probe stars had no embedding -> mean-filled", flush=True)
        del Z_
    elif vname in SEP:
        V = np.load(f"{AION_DIR}/aion_{SEP[vname]}_blk_emb.npz")["aion_emb"].copy()
        # the pass without Gaia tokens is read from the same folder
        S_ = np.load(f"{AION_DIR}/aion_{SEP[vname]}_lsonly_blk_emb.npz")
        assert np.array_equal(S_["star_ids"].astype("int64"), fids), vname
        d2 = 2 * (V.shape[1] // 5)
        assert not np.nan_to_num(V[:, d2:]).any() and not np.nan_to_num(S_["aion_emb"][:, :d2]).any(), "block layout"  # unembedded rows are NaN
        V[:, d2:] = np.nan_to_num(S_["aion_emb"][:, d2:])
        del S_
    elif vname in GAIA_SLICE:
        V = np.load(f"{AION_DIR}/{dict(AION)[GAIA_SLICE[vname]]}.npz")["aion_emb"]
        V = np.ascontiguousarray(V[:, :2 * (V.shape[1] // 5)])
    else:
        V = np.load(f"{AION_DIR}/{dict(AION)[vname]}.npz")["aion_emb"]
    return V


def view_matrix(vname):
    """A view, or for a --concat name the column-stacked parts; also the per-column ridge weight (None = plain)."""
    base = vname[:-3] if vname.endswith("_bs") else vname
    if base not in CONCAT:
        return load_view(vname), None
    parts = [load_view(v) for v in CONCAT[base]]
    w = [x.shape[1] for x in parts]
    print(f"[concat] {vname} = {'+'.join(CONCAT[base])} widths {w}", flush=True)
    # block-scaled arm: each standardised block weighted 1/sqrt(width) so a wide block does not dominate one penalty
    scale = np.concatenate([np.full(k, 1 / np.sqrt(k)) for k in w]) if vname.endswith("_bs") else None
    return np.hstack([np.asarray(x, np.float32) for x in parts]), scale


PREDS = {}
# resume: preempted jobs requeue; scores already in --out are reused per (row, view).
# The folds and draws are functions of --seed only, so a resumed table equals an uninterrupted one. Not with --save-preds.
KEY = ("target", "n_train", "n_pool", "n_test", "rep")
if os.path.exists(a.out) and not a.save_preds:
    old = pd.read_csv(a.out).to_dict("records")
    if len(old) == len(rows) and all(o[k] == r[k] for o, r in zip(old, rows) for k in KEY):
        for o, r in zip(old, rows):
            r.update({k: v for k, v in o.items() if k not in KEY and pd.notna(v)})
        print(f"[resume] {a.out}: views done {[v for v in views if all(v in r for r in rows)]}", flush=True)
    else:
        print(f"[resume] {a.out} does not match this plan, ignored", flush=True)
for vname in views:
    if all(vname in r for r in rows):
        continue
    V, col_scale = view_matrix(vname)
    for p, r in zip(plan, rows):
        if vname in r:
            continue
        yte = p["y"][p["te"]]
        Xtr, Xte = V[p["sub"]], V[p["te"]]
        if a.pca and V.shape[1] > a.pca:
            Xtr, Xte = pca_fit_project(Xtr, Xte, min(a.pca, len(p["sub"])), a.device)
        if a.probe == "mlpgrid":
            pred, r[vname + "__cfg"] = mlp_grid_probe(Xtr, p["y"][p["sub"]], Xte, a.seed * 1000 + r["rep"], a.device)
        elif a.probe == "mlp":
            pred = mlp_probe(Xtr, p["y"][p["sub"]], Xte, a.seed * 1000 + r["rep"], a.device)
        else:
            if col_scale is None:
                pred = ridge_loocv(Xtr.astype(np.float64), p["y"][p["sub"]], Xte.astype(np.float64), alphas)
            else:
                assert a.device != "cpu" and a.probe == "ridge" and not a.pca, "block-scaled concat: GPU ridge only"
                pred = ridge_loocv_torch(Xtr, p["y"][p["sub"]], Xte, alphas, a.device, col_scale)
        if a.save_preds:
            PREDS[f"{r['target']}|{r['rep']}|{vname}"] = np.asarray(pred, np.float32)
            PREDS[f"{r['target']}|te"], PREDS[f"{r['target']}|y"] = p["te"], yte
        r[vname] = 1.0 - float(((yte - pred) ** 2).sum()) / float(((yte - yte.mean()) ** 2).sum())
        if a.add_labels:
            import review_label_cols as RL
            Ltr, Lte = RL.label_columns(F["catalog"], F["catalog_labels"], p["sub"], p["te"])
            ytr_ = p["y"][p["sub"]]
            sd_ = a.seed * 1000 + r["rep"]
            r2_ = lambda q: 1.0 - float(((yte - q) ** 2).sum()) / float(((yte - yte.mean()) ** 2).sum())  # noqa: E731
            if a.probe == "mlp":          # the MLP can use the labels non-linearly
                r[vname + "+lab"] = r2_(mlp_probe(np.hstack([Xtr, Ltr]), ytr_, np.hstack([Xte, Lte]), sd_, a.device))
                if "labels_only" not in r:
                    r["labels_only"] = r2_(mlp_probe(Ltr, ytr_, Lte, sd_, a.device))
            else:
                w = RL.with_labels(ridge_loocv, Xtr, ytr_, Xte, Ltr, Lte, alphas)
                r[vname + "+lab"], r[vname + "+lab_unpen"] = r2_(w["concat"]), r2_(w["unpen"])
                Ptr, Pte = RL.poly3(Ltr), RL.poly3(Lte)
                w = RL.with_labels(ridge_loocv, Xtr, ytr_, Xte, Ptr, Pte, alphas)
                r[vname + "+poly3"], r[vname + "+poly3_unpen"] = r2_(w["concat"]), r2_(w["unpen"])
                if "_mlpcol" not in p:    # one label-only MLP per fit, shared by every view
                    p["_mlpcol"] = (mlp_probe(Ltr, ytr_, Ltr, sd_, a.device)[:, None], mlp_probe(Ltr, ytr_, Lte, sd_, a.device)[:, None])
                    r["labels_only"], r["labels_only_poly3"] = r2_(RL.labels_only(Ltr, ytr_, Lte)), r2_(RL.labels_only(Ptr, ytr_, Pte))
                    r["labels_only_mlp"] = r2_(p["_mlpcol"][1][:, 0])
                w = RL.with_labels(ridge_loocv, Xtr, ytr_, Xte, p["_mlpcol"][0], p["_mlpcol"][1], alphas)
                r[vname + "+mlpcol"], r[vname + "+mlpcol_unpen"] = r2_(w["concat"]), r2_(w["unpen"])
        if has_ls is not None:
            m = has_ls[p["te"]]
            r["n_test_ls"] = int(m.sum())
            r[vname + "__ls"] = 1.0 - float(((yte[m] - pred[m]) ** 2).sum()) / float(((yte[m] - yte[m].mean()) ** 2).sum()) if m.sum() >= 50 else float("nan")
        print(f"  {vname} {r['target']} n={r['n_train']} rep={r['rep']} R2={r[vname]:.4f} [{time.time()-t0:.0f}s]", flush=True)
        pd.DataFrame(rows).to_csv(a.out + '.tmp', index=False); os.replace(a.out + '.tmp', a.out)   # a kill mid-write must not cost the table
    if vname not in fame:
        del V; gc.collect()
if a.save_preds:
    np.savez(a.save_preds, **PREDS)
print("[done]", a.out, f"{time.time()-t0:.0f}s")
