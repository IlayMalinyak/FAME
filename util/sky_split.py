"""One train/val/test rule for every survey and for the alignment: by sky position.

side(ra, dec) depends only on the HEALPix pixel (nside 64, nested) of the row's own catalogue coordinates, so a star
lands on the same side in every survey without any crossmatch. TEST stars whose 62 arcsec neighbourhood touches a
non-TEST pixel become BUFFER and are used for nothing, so every TEST star is > 60 arcsec from every TRAIN/VAL star.
"""
import hashlib, json, os
import numpy as np
import pandas as pd
try:
    import healpy as hp
except ImportError:   # only side() needs it; training jobs read the written tables
    hp = None

NSIDE = 64
SALT = 1            # frozen; chosen from survey fractions only (analysis/sky_split_build.py --scan-salts)
TEST_PCT, VAL_PCT = 15, 5
BUFFER_ARCSEC = 62.0   # 16 probe points at 62" guarantee a clear disc of 62*cos(11.25 deg) = 60.8"
_G = np.uint64(0x9E3779B97F4A7C15)


def bucket(pix, salt=SALT):
    """splitmix64 of the pixel index -> 0..99."""
    with np.errstate(over="ignore"):
        x = np.asarray(pix).astype(np.uint64) + (np.uint64(salt) + np.uint64(1)) * _G
        x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x % np.uint64(100)).astype(np.int64)


def _is_test(vec, salt):
    return bucket(hp.vec2pix(NSIDE, vec[:, 0], vec[:, 1], vec[:, 2], nest=True), salt) < TEST_PCT


def side(ra, dec, salt=SALT):
    """ra, dec in degrees -> array of 'train' | 'val' | 'test' | 'buffer'. Non-finite coordinates raise."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError("sky_split.side: non-finite coordinates; every row needs a position")
    v = hp.ang2vec(ra, dec, lonlat=True).reshape(-1, 3)
    b = bucket(hp.vec2pix(NSIDE, v[:, 0], v[:, 1], v[:, 2], nest=True), salt)
    out = np.where(b < TEST_PCT, "test", np.where(b < TEST_PCT + VAL_PCT, "val", "train")).astype(object)
    t = np.flatnonzero(b < TEST_PCT)
    if len(t):
        vt = v[t]
        # two unit tangents at each star, then 16 points on the circle of radius BUFFER_ARCSEC around it
        e1 = np.cross(vt, np.where(np.abs(vt[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(vt, e1)
        r = np.radians(BUFFER_ARCSEC / 3600.0)
        clear = np.ones(len(t), bool)
        for th in np.arange(16) * (2 * np.pi / 16):
            clear &= _is_test(vt * np.cos(r) + (e1 * np.cos(th) + e2 * np.sin(th)) * np.sin(r), salt)
        out[t[~clear]] = "buffer"
    return out


ENV = "FAME_SKY_SPLIT"   # directory of the audited split tables; unset = the legacy random splits


def table_sides(ids, survey):
    """Side of every id from the audited table of `survey` ('gaia', ..., 'tess', or 'align' keyed on Gaia id).

    None when $FAME_SKY_SPLIT is unset. Ids missing from the table get 'not_in_table' (used for nothing). The table must
    hash to the manifest the audit signed.
    """
    d = os.environ.get(ENV)
    if not d:
        print(f"[split] {survey}: LEGACY random split ({ENV} unset)", flush=True)
        return None
    name, col = ("align_stars", "gaia_source_id") if survey == "align" else (survey, "id")
    path = f"{d}/{name}.parquet"
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    want = json.load(open(f"{d}/manifest.json"))["files"][name]["sha256"]
    assert sha == want, f"{path} does not match manifest.json: not the audited table"
    t = pd.read_parquet(path, columns=[col, "side"]).dropna(subset=[col]).drop_duplicates(col)
    k = pd.Series(np.asarray(ids))
    if survey == "apogee":
        t, k = t.set_index(col).side, k.astype(str).str.strip()
    else:
        t = pd.Series(t.side.to_numpy(), index=t[col].to_numpy().astype("int64"))
        k = pd.to_numeric(k, errors="coerce").fillna(-1).astype("int64")
    s = t.reindex(k.to_numpy()).fillna("not_in_table").to_numpy()
    print(f"[split] {survey}: sky split {d}: {pd.Series(s).value_counts().to_dict()}", flush=True)
    return s


def dump_loaded(survey, ids, sides):
    """Record the ids this job put on each side; analysis/sky_split_audit.py --loaded checks them against the tables."""
    d = os.environ[ENV]
    os.makedirs(f"{d}/loaded", exist_ok=True)
    out = f"{d}/loaded/{survey}_{os.environ.get('SLURM_JOB_ID', 'nojid')}.parquet"
    pd.DataFrame({"id": np.asarray(ids), "side": np.asarray(sides)}).to_parquet(f"{out}.{os.getpid()}")
    os.replace(f"{out}.{os.getpid()}", out)   # every DDP rank writes the same content


def align_split(ids, subset):
    """(train_indices, val_indices) of `subset` (indices into the alignment dataset's Gaia ids) by align_stars.parquet,
    or None when $FAME_SKY_SPLIT is unset. TEST, buffer, mixed and unknown stars are left out of both."""
    s = table_sides(ids, "align")
    if s is None:
        return None
    tr, va = [i for i in subset if s[i] == "train"], [i for i in subset if s[i] == "val"]
    ids = np.asarray(ids)
    dump_loaded("align", np.r_[ids[tr], ids[va]].astype("int64"), ["train"] * len(tr) + ["val"] * len(va))
    return tr, va


def sky_frames(df, survey, id_col, renorm=()):
    """(train, val, test) frames of df by the sky tables, or None when $FAME_SKY_SPLIT is unset.

    renorm: columns that were divided by their maximum over the whole catalogue; rescaled to the TRAIN maximum.
    """
    s = table_sides(df[id_col], survey)
    if s is None:
        return None
    out = [df[s == x].copy() for x in ("train", "val", "test")]
    dump_loaded(survey, np.concatenate([o[id_col].astype(str).to_numpy() for o in out]),
                np.repeat(["train", "val", "test"], [len(o) for o in out]))
    for c in renorm:
        if c in df.columns:
            m = out[0][c].max()
            for o in out:
                o[c] = o[c] / m
    return out


if __name__ == "__main__":   # self-check: fractions, determinism, and the 60" guarantee by brute force
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    n = 4_000_000
    ra, dec = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    # dense pairs near pixel edges: jitter copies of the first points by up to 3 arcmin
    ra2, dec2 = ra + rng.normal(0, 0.03, n) / np.cos(np.radians(dec)), np.clip(dec + rng.normal(0, 0.03, n), -90, 90)
    ra, dec = np.r_[ra, ra2 % 360], np.r_[dec, dec2]
    s = side(ra, dec)
    assert (s == side(ra, dec)).all()
    f = {k: (s == k).mean() for k in ("train", "val", "test", "buffer")}
    print({k: round(v, 4) for k, v in f.items()})
    assert abs(f["test"] + f["buffer"] - 0.15) < 0.01 and abs(f["val"] - 0.05) < 0.01
    v = hp.ang2vec(ra, dec, lonlat=True)
    assert (bucket(hp.ang2pix(NSIDE, ra, dec, lonlat=True, nest=True)) < TEST_PCT)[s == "test"].all()
    d, _ = cKDTree(v[(s == "train") | (s == "val")]).query(v[s == "test"], k=1)
    dmin = np.degrees(2 * np.arcsin(d.min() / 2)) * 3600
    print(f"closest TEST to TRAIN/VAL pair among {len(ra)} random points: {dmin:.1f} arcsec")
    assert dmin > 60.0
    print("sky_split self-check OK")
