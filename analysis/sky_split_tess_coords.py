#!/usr/bin/env python3
"""TIC -> (RA, DEC) from the QLP HDF5 files themselves (datasets RA, DEC, object_id), for the sky-pixel split.
The TESS encoder tables carry no coordinates. Writes cache_splits/sky_v1/tess_tic_coords.parquet."""
import glob, sys
from concurrent.futures import ThreadPoolExecutor
import h5py, numpy as np, pandas as pd

from util.paths import FAME_DATA, FAME_OUT

ROOTS = [f"{FAME_DATA}/tess/QLP_HEALPIX", f"{FAME_DATA}/tess/QLP_HEALPIX_MAST"]
OUT = f"{FAME_OUT}/cache_splits/sky_v1/tess_tic_coords.parquet"


def one(f):
    try:
        with h5py.File(f, "r") as h:
            return pd.DataFrame({"TIC": h["object_id"][:].astype("int64"), "ra": h["RA"][:], "dec": h["DEC"][:]})
    except Exception as e:            # reported, never silently dropped
        print("FAILED", f, e, flush=True)
        return None


files = sorted(sum((glob.glob(f"{r}/s*/hdf5/QLP/healpix=*/*.hdf5") for r in ROOTS), []))
print(len(files), "files", flush=True)
with ThreadPoolExecutor(16) as ex:
    parts = [p for p in ex.map(one, files) if p is not None]
d = pd.concat(parts, ignore_index=True)
g = d.groupby("TIC").agg(ra=("ra", "median"), dec=("dec", "median"), ra_min=("ra", "min"), ra_max=("ra", "max"),
                         dec_min=("dec", "min"), dec_max=("dec", "max"), n=("ra", "size")).reset_index()
spread = np.maximum((g.ra_max - g.ra_min) * np.cos(np.radians(g.dec)), g.dec_max - g.dec_min) * 3600
print(f"{len(files) - len(parts)} files failed; {len(g)} TICs; TICs whose sectors disagree by > 1 arcsec: {int((spread > 1).sum())}", flush=True)
g[["TIC", "ra", "dec", "n"]].to_parquet(OUT, index=False)
