#!/usr/bin/env python3
"""Audit of cache_splits/sky_v1: can any TEST star be a TRAIN/VAL star anywhere? Reads only the written tables.

1 ids       Gaia ids (each survey's own crossmatch) with a TEST row in survey X and a TRAIN/VAL row in survey Y; 6x6, must be 0.
            Master rows / master Gaia ids mixing TEST with TRAIN/VAL; must be 0.
2 position  distance from every TEST row of every survey to the nearest TRAIN/VAL row of ANY survey; min must be > 60 arcsec.
            Uses coordinates only, so it also covers rows with no Gaia id and wrong crossmatches.
3 coverage  ids of today's encoder tables and of the master that have no side (they would be used for nothing).
4 sha256    files match manifest.json.
Exit code 1 if any check fails.
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
import healpy as hp
from scipy.spatial import cKDTree

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
from util.paths import FAME_DATA, FAME_OUT  # noqa: E402
W = FAME_DATA
D = f"{FAME_OUT}/cache_splits/sky_v1"
SURV = ["gaia", "lamost", "apogee", "galah", "kepler", "tess"]
TV = ["train", "val"]
fail = []


def check(name, n, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {n}", flush=True)
    if not ok:
        fail.append(name)


man = json.load(open(f"{D}/manifest.json"))
C = {n: pd.read_parquet(f"{D}/{n}.parquet") for n in SURV}
A = pd.read_parquet(f"{D}/align_stars.parquet")
for n in SURV + ["align_stars"]:
    check(f"sha256 {n}", "matches manifest", hashlib.sha256(open(f"{D}/{n}.parquet", "rb").read()).hexdigest() == man["files"][n]["sha256"])

if "--loaded" in sys.argv:
    # what the training jobs really loaded (written by util/sky_split.py): every survey and the alignment must have a
    # dump (a job that fell back to the legacy split writes none), and no loaded id may sit on another side in the table.
    import glob
    print("\n== loaded ids ==")
    tv_g, te_g = set(), set()
    for n in SURV + ["align"]:
        fs = sorted(glob.glob(f"{D}/loaded/{n}_*.parquet"))
        check(f"{n}: loaded-id dumps", len(fs), len(fs) > 0)
        t = (A.dropna(subset=["gaia_source_id"]).drop_duplicates("gaia_source_id").assign(id=lambda x: x.gaia_source_id.astype("int64"), gid=lambda x: x.gaia_source_id)
             if n == "align" else C[n])
        t = t.assign(id=t.id.astype(str)).set_index("id")
        for f in fs:
            L = pd.read_parquet(f); L["id"] = L.id.astype(str)
            bad = int((t.side.reindex(L.id).to_numpy() != L.side.to_numpy()).sum())
            check(f"{os.path.basename(f)}: {L.side.value_counts().to_dict()}, ids not on that side in the table", bad, bad == 0)
            g = t.gid.reindex(L.id).to_numpy()
            tv_g |= set(pd.Series(g[L.side.isin(TV).to_numpy()]).dropna().astype("int64"))
            te_g |= set(pd.Series(g[(L.side == "test").to_numpy()]).dropna().astype("int64"))
    check("Gaia ids loaded as TRAIN/VAL by one job and as TEST by another", len(tv_g & te_g), not (tv_g & te_g))
    print("\nAUDIT", "FAILED: " + "; ".join(fail) if fail else "PASSED: loaded ids agree with the tables")
    sys.exit(1 if fail else 0)

print("\n== counts (unique native ids) ==")
T = pd.DataFrame({n: C[n].side.value_counts() for n in SURV}).T.fillna(0).astype(int)
T["total"] = T.sum(axis=1); T["test_frac"] = (T.test / T.total).round(4); T["lost_frac"] = ((T.get("buffer", 0) + T.get("conflict", 0)) / T.total).round(4)
print(T.to_string(), flush=True)
T.to_csv(f"{D}/counts.csv")

print("\n== 1. ids ==")
for n in SURV:
    check(f"{n}: one side per native id", int(C[n].id.duplicated().sum()), not C[n].id.duplicated().any())
X = pd.DataFrame(0, index=[f"TEST in {n}" for n in SURV], columns=[f"TRAIN/VAL in {n}" for n in SURV])
for a in SURV:
    ta = set(C[a].gid[C[a].side == "test"].dropna().astype("int64"))
    for b in SURV:
        X.loc[f"TEST in {a}", f"TRAIN/VAL in {b}"] = len(ta & set(C[b].gid[C[b].side.isin(TV)].dropna().astype("int64")))
print(X.to_string(), flush=True)
check("Gaia ids TEST in one survey and TRAIN/VAL in another", int(X.values.sum()), X.values.sum() == 0)
row_t, row_tv = (A[SURV] == "test").any(axis=1), A[SURV].isin(TV).any(axis=1)
check("master rows with a TEST modality and a TRAIN/VAL modality", int((row_t & row_tv).sum()), not (row_t & row_tv).any())
gt, gtv = set(A.gaia_source_id[row_t].dropna().astype("int64")), set(A.gaia_source_id[row_tv].dropna().astype("int64"))
check("master Gaia ids with a TEST row and a TRAIN/VAL row", len(gt & gtv), not (gt & gtv))
st = set(A.gaia_source_id[A.side == "test"].dropna().astype("int64"))
anytv = set(pd.concat([C[n].gid[C[n].side.isin(TV)] for n in SURV]).dropna().astype("int64")) | gtv
check("alignment TEST Gaia ids that are TRAIN/VAL in any encoder or master row", len(st & anytv), not (st & anytv))
check("alignment TRAIN/VAL rows with any TEST modality", int((A.side.isin(TV) & row_t).sum()), not (A.side.isin(TV) & row_t).any())

print("\n== 2. position ==")
vec = lambda d: hp.ang2vec(d.ra.values, d.dec.values, lonlat=True)      # noqa: E731
tree = cKDTree(np.concatenate([vec(C[n][C[n].side.isin(TV)]) for n in SURV]))
print(f"tree: {tree.n} TRAIN/VAL rows of all six surveys", flush=True)
for n in SURV:
    t = C[n][C[n].side == "test"]
    d, _ = tree.query(vec(t), k=1, workers=8)
    sep = np.degrees(2 * np.arcsin(d / 2)) * 3600
    check(f"{n}: {len(t)} TEST rows, nearest TRAIN/VAL row of any survey (arcsec)", round(float(sep.min()), 1), sep.min() > 60)

print("\n== 3. coverage ==")
K = pd.read_parquet(f"{W}/multimodal/multimodal_df_min1.parquet", columns=["gaia_source_id", "KID", "TIC", "lamost_obsid", "apogee_id", "galah_sobject_id"])
key = {"gaia": None, "kepler": "KID", "tess": "TIC", "lamost": "lamost_obsid", "apogee": "apogee_id", "galah": "galah_sobject_id"}
for n in SURV:
    if key[n]:
        print(f"master rows with a {n} id {int(K[key[n]].notna().sum())}, without a side {int((K[key[n]].notna() & A[n].isna()).sum())}", flush=True)
tic = pd.concat([pd.read_parquet(f"{W}/cache/tess_dfs_cache/dfs_seed1234_filter0_nall_{s}.parquet", columns=["TIC"]) for s in ("train", "val", "test")]).TIC.astype("int64")
print(f"today's TESS encoder table: {len(tic)} TICs, without a side {int((~tic.isin(C['tess'].id)).sum())}")
kid = pd.read_csv(f"{W}/kepler/tables/kepler_hdf5.csv", usecols=["KID"]).KID.astype("int64")
print(f"today's Kepler base table: {len(kid)} KIDs, without a side {int((~kid.isin(C['kepler'].id)).sum())}")

print("\n== alignment stars ==")
print("master rows by side:", A.side.value_counts().to_dict())
u = A.dropna(subset=["gaia_source_id"]).groupby("gaia_source_id").agg(side=("side", "first"), nside=("side", "nunique"))
print("unique Gaia stars by side:", u.side.value_counts().to_dict())
check("Gaia stars whose master rows carry different sides", int((u.nside > 1).sum()), not (u.nside > 1).any())
nm = A[SURV].notna().sum(axis=1)
print("TEST master rows with >= 2 modalities:", int(((A.side == "test") & (nm >= 2)).sum()),
      "| unique Gaia stars:", A.gaia_source_id[(A.side == "test") & (nm >= 2)].nunique())

print("\nAUDIT", "FAILED: " + "; ".join(fail) if fail else "PASSED: every check is zero / above 60 arcsec")
sys.exit(1 if fail else 0)
