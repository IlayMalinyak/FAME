#!/usr/bin/env python3
"""Build the shared sky-pixel split tables: one row per native survey id with its own catalogue coordinates and side.

Out (cache_splits/sky_v1/): {gaia,lamost,apogee,galah,kepler,tess}.parquet (id, ra, dec, side), align_stars.parquet
(one row per master row: side of every modality it has and the star-level side), manifest.json (counts + sha256).
Each encoder loader and the alignment then MERGE on the native id; no crossmatch decides a side.
--scan-salts prints survey fractions for salts 0..19 (coordinates only) and exits.
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
from util import sky_split as S
from util.paths import FAME_DATA, FAME_OUT
W = FAME_DATA
OUT = f"{FAME_OUT}/cache_splits/sky_v1"


def catalogues():
    """survey -> DataFrame(id, ra, dec, gid). gid = Gaia DR3 id where the survey has one (Int64, never float)."""
    c = {}
    import numpy.core as _nc, importlib           # dataset_catalog.pkl was written under numpy 2
    sys.modules.setdefault("numpy._core", _nc)
    for sub in ("numeric", "multiarray", "_multiarray_umath", "umath", "fromnumeric"):
        try:
            sys.modules.setdefault(f"numpy._core.{sub}", importlib.import_module(f"numpy.core.{sub}"))
        except ImportError:
            pass
    mm = pd.read_parquet(f"{W}/multimodal/multimodal_df_min1.parquet", columns=["gaia_source_id", "KID", "TIC"])
    mm["gaia_source_id"] = mm.gaia_source_id.where(mm.gaia_source_id > 0)
    g = pd.read_pickle(f"{W}/gaia/dataset_catalog.pkl")
    # the XP catalogue carries no coordinates; Gaia DR3 ra/dec from the archive (analysis/sky_split_gaia_coords.py)
    g = g[["source_id"]].drop_duplicates().merge(pd.read_parquet(f"{OUT}/gaia_xp_coords.parquet"), on="source_id", how="left")
    c["gaia"] = pd.DataFrame({"id": g.source_id.astype("int64"), "ra": g.ra, "dec": g.dec, "gid": g.source_id.astype("Int64")})
    L = f"{FAME_OUT}/cache_splits/lamost_2025-11-02_23018"      # the catalogue the released LAMOST job built
    l = pd.concat([pd.read_parquet(f"{L}/{s}.parquet", columns=["obsid", "ra", "dec"]) for s in ("train", "val", "test")])
    xm = pd.read_parquet(f"{W}/multimodal/crossmatch/lamost_gaia.parquet")
    c["lamost"] = pd.DataFrame({"id": l.obsid.astype("int64").values, "ra": l.ra.values, "dec": l.dec.values})
    c["lamost"]["gid"] = c["lamost"].id.map(dict(zip(xm.obsid, xm.gaia_source_id))).astype("Int64")
    a = pd.read_csv(f"{W}/apogee/allStar-dr17-synspec_rev1.csv", usecols=["APOGEE_ID", "RA", "DEC", "GAIAEDR3_SOURCE_ID"],
                    dtype={"GAIAEDR3_SOURCE_ID": "Int64"})
    c["apogee"] = pd.DataFrame({"id": a.APOGEE_ID.astype(str).str.replace(r"^b'(.*)'$", r"\1", regex=True).str.strip(),   # the csv stores b'...'
                                "ra": a.RA, "dec": a.DEC,
                                "gid": a.GAIAEDR3_SOURCE_ID.where(a.GAIAEDR3_SOURCE_ID > 0)})
    from astropy.io import fits
    with fits.open(f"{W}/galah/data/galah_dr4_allstar_240705.fits") as h:
        d = h[1].data
        gg = pd.Series(np.asarray(d["gaiadr3_source_id"]).astype("int64")).astype("Int64")
        c["galah"] = pd.DataFrame({"id": np.asarray(d["sobject_id"]).astype("int64"), "ra": np.asarray(d["ra"], float),
                                   "dec": np.asarray(d["dec"], float), "gid": gg.where(gg > 0)})
    k = pd.concat([pd.read_csv(f, usecols=["KID", "KEPLERID", "RA_OBJ", "DEC_OBJ"]) for f in
                   (f"{W}/kepler/tables/kepler_hdf5.csv", f"{W}/lightPred/tables/kepler_dr25_meta_data.csv")])
    # the FITS-header columns of these tables are shifted by one row for 53% of rows (KEPLERID != KID), so the
    # position is keyed on KEPLERID, the star the header belongs to (agrees with Berger+ to 0.06 arcsec)
    h = k.dropna(subset=["KEPLERID"]).astype({"KEPLERID": "int64"}).drop_duplicates("KEPLERID").set_index("KEPLERID")
    c["kepler"] = pd.DataFrame({"id": np.sort(k.KID.astype("int64").unique())})
    c["kepler"]["ra"], c["kepler"]["dec"] = c["kepler"].id.map(h.RA_OBJ), c["kepler"].id.map(h.DEC_OBJ)
    k2g = mm.dropna(subset=["KID", "gaia_source_id"]).drop_duplicates("KID")
    c["kepler"]["gid"] = c["kepler"].id.map(dict(zip(k2g.KID.astype("int64"), k2g.gaia_source_id.astype("int64")))).astype("Int64")
    t = pd.read_parquet(f"{OUT}/tess_tic_coords.parquet")
    ix = pd.read_csv(f"{W}/tess/catalogs/tess_hdf5_index_enriched.csv", usecols=["TIC_ID", "gaia_dr3_id"],
                     dtype={"gaia_dr3_id": "Int64"}).dropna().drop_duplicates("TIC_ID")
    t2g = dict(zip(ix.TIC_ID.astype("int64"), ix.gaia_dr3_id.astype("int64")))
    m2 = mm.dropna(subset=["TIC", "gaia_source_id"]).drop_duplicates("TIC")
    t2g.update(zip(m2.TIC.astype("int64"), m2.gaia_source_id.astype("int64")))     # the master's id wins (repaired ids)
    c["tess"] = pd.DataFrame({"id": t.TIC.astype("int64"), "ra": t.ra, "dec": t.dec})
    c["tess"]["gid"] = c["tess"].id.map(t2g).astype("Int64")
    out = {}
    for name, df in c.items():
        n0, nid = len(df), df.id.nunique()
        df["gid"] = df.gid.where(df.gid > 0)          # lamost_gaia.parquet uses -9999 for "no match"
        df = df[np.isfinite(df.ra) & np.isfinite(df.dec)]
        # one id listed at several positions must not straddle sides: keep one row per id, record the spread
        g = df.groupby("id").agg(ra=("ra", "first"), dec=("dec", "first"), gid=("gid", "first"), ra0=("ra", "min"),
                                 ra1=("ra", "max"), de0=("dec", "min"), de1=("dec", "max")).reset_index()
        spread = np.maximum((g.ra1 - g.ra0) * np.cos(np.radians(g.dec)), g.de1 - g.de0) * 3600
        print(f"[{name}] rows {n0}, unique ids {nid}, ids with coordinates {len(g)} (the rest get no side and are used for nothing), "
              f"ids whose rows differ by > 1 arcsec: {int((spread > 1).sum())}, with a Gaia id {int(g.gid.notna().sum())}", flush=True)
        out[name] = g[["id", "ra", "dec", "gid"]]
    return out


def main():
    C = catalogues()
    if "--scan-salts" in sys.argv:
        for salt in range(20):
            fr = {n: float(np.isin(S.side(d.ra.values, d.dec.values, salt), ["test", "buffer"]).mean()) for n, d in C.items()}
            print(salt, {n: round(v, 4) for n, v in fr.items()}, "max |dev|", round(max(abs(v - 0.15) for v in fr.values()), 4), flush=True)
        return
    man = {"nside": S.NSIDE, "salt": S.SALT, "test_pct": S.TEST_PCT, "val_pct": S.VAL_PCT, "buffer_arcsec": S.BUFFER_ARCSEC, "files": {}}
    for n, d in C.items():
        C[n] = d.assign(side=S.side(d.ra.values, d.dec.values))
    mm = pd.read_parquet(f"{W}/multimodal/multimodal_df_min1.parquet",
                         columns=["row_id", "gaia_source_id", "KID", "TIC", "lamost_obsid", "apogee_id", "galah_sobject_id"])
    mm["gaia_source_id"] = mm.gaia_source_id.where(mm.gaia_source_id > 0)      # the master uses -9999 for "no Gaia match"
    mods = ["gaia", "kepler", "tess", "lamost", "apogee", "galah"]
    K = pd.DataFrame({"gaia": mm.gaia_source_id, "kepler": mm.KID, "tess": mm.TIC, "lamost": mm.lamost_obsid, "galah": mm.galah_sobject_id})
    K = K.apply(lambda col: pd.to_numeric(col, errors="coerce").astype("Int64"))
    K["apogee"] = mm.apogee_id.where(mm.apogee_id.notna()).astype(str).str.strip().where(mm.apogee_id.notna())

    def align():
        A = pd.DataFrame({"row_id": mm.row_id, "gaia_source_id": mm.gaia_source_id})
        for n in mods:
            A[n] = K[n].map(dict(zip(C[n].id, C[n].side)))
        return A

    # second, independent guard. The pixel rule needs no crossmatch; this uses every crossmatch we have against it.
    # A Gaia id (survey crossmatch or master) or a master row that has any TRAIN/VAL row loses its TEST rows to
    # 'conflict' (used for nothing). Such stars sit > 1 arcmin apart in two catalogues: proper motion or a wrong match.
    for it in range(5):
        A = align()
        seen = set(pd.concat([d.gid[d.side.isin(["train", "val"])] for d in C.values()]).dropna().astype("int64"))
        row_tv = A[mods].isin(["train", "val"]).any(axis=1)
        seen |= set(A.gaia_source_id[row_tv].dropna().astype("int64"))
        star_tv = row_tv | A.gaia_source_id.isin(seen)
        n_new = 0
        for n in mods:
            d = C[n]
            hit = set(K[n][star_tv & A[n].isin(["test", "buffer"])].dropna())
            bad = d.side.isin(["test", "buffer"]) & (d.gid.isin(seen) | d.id.isin(hit))
            d.loc[bad, "side"] = "conflict"
            n_new += int(bad.sum())
        print(f"conflict pass {it}: {n_new} rows demoted", flush=True)
        if n_new == 0:
            break
    assert n_new == 0
    for n, d in C.items():
        d.to_parquet(f"{OUT}/{n}.parquet", index=False)
        man["files"][n] = dict(d.side.value_counts().to_dict(), sha256=hashlib.sha256(open(f"{OUT}/{n}.parquet", "rb").read()).hexdigest())
        print(n, man["files"][n], flush=True)
    # alignment: one row per master row; star side = the common side of all its modality rows, else 'mixed' (dropped)
    nun = A[mods].nunique(axis=1)
    A["side"] = np.where(nun == 1, A[mods].bfill(axis=1).iloc[:, 0], np.where(nun == 0, "no_side", "mixed"))
    # one side per star: a Gaia id whose master rows disagree is 'mixed' in all of them
    multi = A.groupby("gaia_source_id").side.transform("nunique") > 1
    A.loc[multi.fillna(False), "side"] = "mixed"
    A.to_parquet(f"{OUT}/align_stars.parquet", index=False)
    man["files"]["align_stars"] = dict(A.side.value_counts().to_dict(), sha256=hashlib.sha256(open(f"{OUT}/align_stars.parquet", "rb").read()).hexdigest())
    print("align", man["files"]["align_stars"], flush=True)
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, default=int)


if __name__ == "__main__":
    main()
