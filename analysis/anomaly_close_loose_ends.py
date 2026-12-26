"""Close the three open questions from the anomaly screen.

1. s-process: is the no-LAMOST probe AUC (0.712) genuine cross-modal chemical
   detection, or a brightness/S-N shortcut? -> controls now matched on G-mag and
   parallax as well as modality signature and (Teff, logg, [Fe/H]).
2. GCAS (gamma Cas / Be, n=200): strongest density hit (0.856). Does it survive
   brightness matching, and which modality carries it? -> per-modality ablation.
3. Li-rich giants at scale: GALAH DR4 `a_li` gives 399 Li-rich giants in min2
   (vs 156 from Martell) with a 12,847-star Li-NORMAL control pool from the SAME
   survey — no survey-selection confound. (Gao+2019's 10,535 is IOP-preview-only
   and not on VizieR; this supersedes it.)
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from astropy.table import Table
from sklearn.covariance import LedoitWolf, EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from scipy.spatial import cKDTree
from util.paths import FAME_DATA

SEED, N_CTRL = 0, 5
MASTER = Path(FAME_DATA, "multimodal/multimodal_df_min2.parquet")
RAWC = Path("multimodal_alignment/labeled_datasets/raw_catalogs/anomaly")
MATCH = ["teff", "logg", "feh", "phot_g_mean_mag", "parallax"]   # + signature
# --match-kinematics appends these. v_alpha/v_delta are TANGENTIAL VELOCITIES
# (km/s), not proper motions: mu is distance-dependent, so matching on mu would
# re-match distance rather than kinematics. radial_velocity is 95.6% complete
# (pm is 99.4%), so requiring it costs ~4% of the pool.
KINEMATICS = ["v_alpha", "v_delta", "radial_velocity"]
ACTIVE_MATCH = list(MATCH)      # rebound in main() when --match-kinematics is on


def add_kinematics(m):
    """v_T components in km/s from (pmra, pmdec, parallax). 4.74047 = AU/yr in km/s."""
    plx = m["parallax"].to_numpy(float)
    # a non-positive or tiny parallax makes v_T explode; NaN it so the finite
    # mask in match() drops the star rather than letting an outlier set the scale.
    plx = np.where(plx > 0.1, plx, np.nan)
    m["v_alpha"] = 4.74047 * m["pmra"].to_numpy(float) / plx
    m["v_delta"] = 4.74047 * m["pmdec"].to_numpy(float) / plx
    return m


def match(m, tgt, pool=None):
    """N_CTRL nearest controls per target on MATCH, within the same signature."""
    MODS = ["has_kepler", "has_tess", "has_lamost", "has_apogee", "has_galah"]
    sig = np.zeros(len(m), np.int64)
    for i, c in enumerate(MODS):
        sig |= m[c].to_numpy().astype(np.int64) << i
    P = m[ACTIVE_MATCH].to_numpy(float); ok = np.isfinite(P).all(1)
    Z = (P - np.nanmean(P[ok], 0)) / np.nanstd(P[ok], 0)
    # gaia_source_id is pandas nullable Int64, so .isin() returns the nullable
    # `boolean` dtype and .to_numpy() yields OBJECT, not bool. That silently
    # poisons `is_t & ok` and blows up at `sig[...]` with 'arrays used as
    # indices must be of integer (or boolean) type'. Force bool.
    is_t = m.gaia_source_id.isin(tgt).to_numpy(dtype=bool)
    elig = ok & ~is_t & (m.gaia_source_id.isin(pool).to_numpy(dtype=bool)
                         if pool is not None else True)
    out = []
    for s in np.unique(sig[is_t & ok]):
        ti = np.where((sig == s) & is_t & ok)[0]; ci = np.where((sig == s) & elig)[0]
        if not len(ti) or len(ci) < N_CTRL: continue
        _, nn = cKDTree(Z[ci]).query(Z[ti], k=min(N_CTRL, len(ci)))
        out.append(ci[np.atleast_2d(nn).ravel()])
    return set(m.gaia_source_id.to_numpy()[np.unique(np.concatenate(out))]) if out else set()


def signature(m):
    MODS = ["has_kepler", "has_tess", "has_lamost", "has_apogee", "has_galah"]
    sig = np.zeros(len(m), np.int64)
    for i, c in enumerate(MODS):
        sig |= m[c].to_numpy().astype(np.int64) << i
    return sig


def null_draw(m, tgt, forbidden, rng):
    """A fake population matching `tgt` in SIZE and MODALITY-SIGNATURE HISTOGRAM.

    A uniform field draw would not be comparable: match() groups by signature, so
    a null with a different signature mix is a different experiment. Drawing the
    same per-signature counts isolates 'is this population peculiar' from 'is a
    sample of this size and survey coverage peculiar'.
    """
    sig = signature(m)
    P = m[ACTIVE_MATCH].to_numpy(float); ok = np.isfinite(P).all(1)
    gid = m.gaia_source_id.to_numpy()
    is_t = m.gaia_source_id.isin(tgt).to_numpy(dtype=bool)
    elig = ok & ~m.gaia_source_id.isin(forbidden).to_numpy(dtype=bool)
    out = []
    for s_, cnt in zip(*np.unique(sig[is_t & ok], return_counts=True)):
        ci = np.where((sig == s_) & elig)[0]
        if len(ci) < cnt:               # cannot honour this stratum; take all
            out.append(ci); continue
        out.append(rng.choice(ci, size=cnt, replace=False))
    return set(gid[np.concatenate(out)].astype("int64")) if out else set()


def pool_tok(store, mask, mods, n):
    d = next(iter(store.values())).shape[1]
    acc = np.zeros((n, d)); cnt = np.zeros(n)
    for mm in mods:
        if mm not in store: continue
        p = mask[mm].astype(bool); acc[p] += np.asarray(store[mm], np.float64)[p]; cnt += p
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)


def spaces(ex, mods, n):
    S = pool_tok(ex["shared_tokens"], ex["modality_mask"], mods, n)
    R = pool_tok(ex["residual_tokens"], ex["modality_mask"], mods, n)
    Z = np.concatenate([np.asarray(ex["raw_features"][mm], np.float32)
                        for mm in mods if mm in ex["raw_features"]], 1)
    if os.environ.get("ANOM_CONCAT"):
        # concat per-survey tokens (zeros where absent, the ladder rule) instead of the mean, which blurs a
        # single-survey residual; plus one space per survey, NaN where the survey is absent (rows dropped at scoring).
        tok = lambda st, mm, fill: np.where(np.asarray(ex["modality_mask"].get(mm, np.ones(n)), bool)[:, None],
                                            np.asarray(st[mm], np.float32), fill)
        cat = lambda st: np.concatenate([tok(st, mm, 0.0) for mm in st] or [np.zeros((n, 0), np.float32)], 1)
        S, R = cat(ex["shared_tokens"]), cat(ex["residual_tokens"])
        per = {f"{t}:{mm}": tok(st, mm, np.nan) for t, st in (("sh", ex["shared_tokens"]), ("res", ex["residual_tokens"])) for mm in st}
        print(f"[close] ANOM_CONCAT: shared {S.shape[1]}-d, residual {R.shape[1]}-d, slots {list(ex['shared_tokens'])}")
        return {"raw": Z, "shared": S, "residual": R, "sh+res": np.concatenate([S, R], 1), **per}
    return {"raw": Z, "shared": S, "residual": R, "sh+res": np.concatenate([S, R], 1)}


def score(X, y, rng):
    c = np.where(y == 0)[0]; t = np.where(y == 1)[0]
    perm = rng.permutation(c); fit, held = perm[:len(perm)//2], perm[len(perm)//2:]
    k = int(min(24, len(fit) - 2, X.shape[1]))
    p = PCA(n_components=k, random_state=SEED).fit(X[fit])
    yy = np.r_[np.zeros(len(held)), np.ones(len(t))]
    out = {}
    for tag, est in (("", LedoitWolf()), ("emp_", EmpiricalCovariance())):
        e = est.fit(p.transform(X[fit]))
        out[tag] = roc_auc_score(yy, np.r_[e.mahalanobis(p.transform(X[held])),
                                           e.mahalanobis(p.transform(X[t]))])
    dens = out[""]; dens_emp = out["emp_"]
    Xs = StandardScaler().fit_transform(
        PCA(n_components=int(min(64, X.shape[1], len(y) - 2)), random_state=SEED).fit_transform(X))
    pr = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xs, y):
        pr[te] = LogisticRegression(max_iter=1500, class_weight="balanced").fit(
            Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
    return dens, dens_emp, roc_auc_score(y, pr)


def geom(X, y):
    p = PCA(n_components=min(64, X.shape[1], int((y == 0).sum()) - 2),
            whiten=True, random_state=SEED).fit(X[y == 0])
    W = p.transform(X); w = LDA().fit(W, y).coef_[0]; w /= np.linalg.norm(w); q = W @ w
    d = (q[y == 1].mean() - q[y == 0].mean()) / np.sqrt(0.5*(q[y == 1].var()+q[y == 0].var()))
    return d, 100*np.linalg.norm(W[y == 1].mean(0)-W[y == 0].mean(0))/np.linalg.norm(W[y == 0], axis=1).mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--match-kinematics", action="store_true",
                    help="also match controls on (v_alpha, v_delta, radial_velocity)")
    ap.add_argument("--null-draws", type=int, default=0,
                    help="fake populations per real one, size- and signature-matched")
    ap.add_argument("--out", default="loose_ends.parquet",
                    help="filename under <run-dir>/anomaly/ (never overwritten)")
    a = ap.parse_args(); RUN = Path(a.run_dir); rng = np.random.default_rng(SEED)
    global ACTIVE_MATCH
    if a.match_kinematics:
        ACTIVE_MATCH = MATCH + KINEMATICS
    OUT = RUN / "anomaly" / a.out
    if OUT.exists():
        sys.exit(f"[close] FATAL: refusing to overwrite {OUT}")
    print(f"[close] match on: {ACTIVE_MATCH}")
    print(f"[close] null draws: {a.null_draws}   out: {OUT}")
    from multimodal_alignment.dataset import MultimodalRecordDataset, collate_records
    from multimodal_alignment.evaluation.evaluate_alignment import (
        extract_tokens, _build_module_from_checkpoint)

    m = pd.read_parquet(MASTER, columns=["gaia_source_id", "TIC"] + MATCH +
                        ["pmra", "pmdec", "radial_velocity",
                         "has_kepler", "has_tess", "has_lamost", "has_apogee", "has_galah"]
                        ).drop_duplicates("gaia_source_id")
    m = add_kinematics(m)
    POPS = {}
    # 1. s-process
    t = Table.read(RAWC/"norfolk_2019_lamost_sprocess.fits").to_pandas()
    POPS["s-process"] = (set(pd.to_numeric(t["GaiaDR2"], errors="coerce").dropna().astype("int64")), None)
    # 2. GCAS
    v = pd.read_parquet(f"{FAME_DATA}/tess/catalogs/variable_stars/varstar_labels.parquet",
                        columns=["TIC", "vclass"])
    lut = m.dropna(subset=["TIC"]).drop_duplicates("TIC").set_index(
        pd.to_numeric(m.dropna(subset=["TIC"]).drop_duplicates("TIC").TIC, errors="coerce"))["gaia_source_id"]
    v["gid"] = pd.to_numeric(v.TIC, errors="coerce").map(lut)
    POPS["GCAS"] = (set(v.loc[v.vclass == "GCAS", "gid"].dropna().astype("int64")), None)
    for vc in ("ECL", "DSCT", "RRLyr", "ROT"):
        POPS[vc] = (set(v.loc[v.vclass == vc, "gid"].dropna().astype("int64")), None)
    # 3. Li-rich, same-survey control pool
    li = pd.read_parquet("multimodal_alignment/labeled_datasets/galah_dr4_lithium_giants.parquet")
    POPS["Li-rich(GALAH)"] = (set(li.loc[li.a_li >= 1.5, "gaia_source_id"].astype("int64")),
                              set(li.loc[li.a_li < 1.0, "gaia_source_id"].astype("int64")))

    sel = {}
    for k, (tg, pool) in POPS.items():
        tg = tg & set(m.gaia_source_id.astype("int64"))
        ct = match(m, tg, pool)
        sel[k] = (tg, ct); print(f"[close] {k:16s} targets={len(tg):5d} controls={len(ct):6d}")

    # Empirical null: fake populations put through the IDENTICAL matching and
    # scoring path. They give a measured floor per (n, signature mix) instead of
    # the analytic 100/sqrt(n), and they test the matching itself -- if matching
    # manufactured structure, these would score above chance too.
    real_targets = set().union(*[t for t, _ in sel.values()])
    nrng = np.random.default_rng(SEED + 1)
    for j in range(a.null_draws):
        for k in list(POPS):
            tg = null_draw(m, sel[k][0], real_targets, nrng)
            ct = match(m, tg, None)
            if not tg or not ct: continue
            nm = f"NULL[{k}]#{j}"
            sel[nm] = (tg, ct)
            print(f"[close] {nm:24s} targets={len(tg):5d} controls={len(ct):6d}")
    need = set().union(*[a_ | b_ for a_, b_ in sel.values()])
    print(f"[close] stars to encode: {len(need):,}")

    cfg = json.load(open(RUN/"config.json"))
    ds = MultimodalRecordDataset(cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor="gaia_source_id", mode="aligned", modalities=cfg.get("modalities"),
        cache_dirs=cfg.get("cache_dirs"), aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"))
    pos = {int(k): i for i, k in enumerate(np.asarray(ds.kids, dtype=np.int64))}
    loader = DataLoader(Subset(ds, sorted(pos[k] for k in need if k in pos)), batch_size=256,
                        shuffle=False, collate_fn=collate_records, num_workers=6)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = _build_module_from_checkpoint(torch.load(str(RUN/"best_checkpoint.pt"),
        map_location="cpu", weights_only=False), ds.modality_dims, dev)
    MODS = list(mod.config.modality_dims)

    rows = []
    for cond, abl in [("full", None), ("-lamost", {"lamost"}), ("-tess_lc", {"tess_lc"}),
                      ("-galah", {"galah"}), ("-gaia", {"gaia"})]:
        ex = extract_tokens(mod, loader, dev, include_raw=True, ablate_modalities=abl)
        ids = np.asarray(ex["star_ids"], np.int64); n = len(ids); SP = spaces(ex, MODS, n)
        for k, (tg, ct) in sel.items():
            if k.startswith("NULL[") and cond != "full":
                continue        # an ablation of a fake population answers nothing
            keep = np.isin(ids, list(tg | ct)); y = np.isin(ids[keep], list(tg)).astype(int)
            if y.sum() < 20 or (1-y).sum() < 50: continue
            r = {"pop": k, "cond": cond, "n_t": int(y.sum()), "n_c": int((1-y).sum())}
            for nm, X in SP.items():
                if X.shape[1] == 0: continue   # vanilla runs have no residual (d_res 0)
                X, yk = X[keep], y; ok = np.isfinite(X).all(1)
                if not ok.all():                       # per-survey space: only stars that have the survey
                    X, yk = X[ok], y[ok]; r[f"n_t_{nm}"] = int(yk.sum())
                    if yk.sum() < 20 or (1-yk).sum() < 50: continue
                d_, de_, p_ = score(X, yk, np.random.default_rng(SEED))
                r[f"dens_{nm}"], r[f"densemp_{nm}"], r[f"probe_{nm}"] = d_, de_, p_
                # shift/d measured IN THE SAME SPACE as the AUC it is meant to
                # predict — otherwise the screen's predictor and its target live
                # in different geometries.
                cd_, sh_ = geom(X, yk)
                r[f"cohen_d_{nm}"], r[f"shift_{nm}"] = cd_, sh_
            r["cohen_d"], r["shift_pct"] = r["cohen_d_sh+res"], r["shift_sh+res"]
            rows.append(r)
        print(f"[close] condition {cond} done")
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    pd.set_option("display.width", 250)
    df["n_over_p"] = (df.n_c / 2 / 24).round(1)   # controls per Mahalanobis dimension
    f = df[df.cond == "full"]
    print("\n=== shift% and density AUC IN THE SAME SPACE (cond=full) ===")
    for nm in [c[5:] for c in f if c.startswith("dens_")]:
        print(f"\n  --- {nm} ---")
        print(f[~f["pop"].str.startswith("NULL[")][
            ["pop", f"n_t_{nm}" if f"n_t_{nm}" in f else "n_t", f"shift_{nm}", f"cohen_d_{nm}", f"dens_{nm}",
             f"probe_{nm}"]].round(3).to_string(index=False))
    nul = f[f["pop"].str.startswith("NULL[")]
    if len(nul):
        print("\n=== EMPIRICAL NULL (fake populations, same n and signature mix) ===")
        g = nul.assign(base=nul["pop"].str.extract(r"NULL\[(.*)\]", expand=False))
        for nm in ("residual", "sh+res"):
            agg = g.groupby("base").agg(
                k=("pop", "size"), n_t=("n_t", "first"),
                shift=(f"shift_{nm}", "mean"), shift_max=(f"shift_{nm}", "max"),
                dens=(f"dens_{nm}", "mean"), dens_max=(f"dens_{nm}", "max"),
                probe=(f"probe_{nm}", "mean"), probe_max=(f"probe_{nm}", "max"))
            print(f"\n  --- {nm} ---")
            print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
