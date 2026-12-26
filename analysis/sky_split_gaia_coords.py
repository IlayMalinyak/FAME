#!/usr/bin/env python3
"""Gaia DR3 (ra, dec) for every source_id of the XP encoder catalogue, from the Gaia archive (gaiadr3.gaia_source).
dataset_catalog.pkl has no coordinates for 98% of its rows. Chunks are cached, so a rerun resumes.
Writes cache_splits/sky_v1/gaia_xp_coords.parquet."""
import glob, importlib, os, sys, time
import numpy as np, pandas as pd
import numpy.core as _nc
sys.modules.setdefault("numpy._core", _nc)
for sub in ("numeric", "multiarray", "_multiarray_umath", "umath", "fromnumeric"):
    try:
        sys.modules.setdefault(f"numpy._core.{sub}", importlib.import_module(f"numpy.core.{sub}"))
    except ImportError:
        pass
from astropy.table import Table
from astroquery.gaia import Gaia
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.paths import FAME_DATA, FAME_OUT  # noqa: E402

OUT = f"{FAME_OUT}/cache_splits/sky_v1"
os.makedirs(f"{OUT}/gaia_chunks", exist_ok=True)
ids = np.sort(pd.read_pickle(f"{FAME_DATA}/gaia/dataset_catalog.pkl").source_id.astype("int64").unique())
chunks = np.array_split(ids, int(np.ceil(len(ids) / 20_000)))
# one upload table name per chunk: parallel jobs sharing tap_upload.t returned partial joins
Q = "SELECT g.source_id, g.ra, g.dec FROM gaiadr3.gaia_source AS g JOIN tap_upload.t{i} AS u ON g.source_id = u.source_id"


def one(i):
    f = f"{OUT}/gaia_chunks/{i:04d}.parquet"
    if os.path.exists(f):
        return
    for attempt in range(6):
        try:
            r = Gaia.launch_job_async(Q.format(i=i), upload_resource=Table({"source_id": chunks[i]}), upload_table_name=f"t{i}", verbose=False).get_results()
            d = pd.DataFrame({"source_id": np.asarray(r["source_id"], "int64"), "ra": np.asarray(r["ra"], float), "dec": np.asarray(r["dec"], float)})
            assert len(d) == len(chunks[i]), f"partial result {len(d)} of {len(chunks[i])}"
            d.to_parquet(f + ".tmp", index=False); os.replace(f + ".tmp", f)
            print(i, len(chunks[i]), len(d), flush=True)
            return
        except Exception as e:
            print("retry", i, attempt, repr(e)[:200], flush=True); time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"chunk {i} failed")


with ThreadPoolExecutor(8) as ex:
    list(ex.map(one, range(len(chunks))))
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{OUT}/gaia_chunks/*.parquet"))]).drop_duplicates("source_id")
print(f"asked {len(ids)}, got {len(d)}, missing {len(ids) - len(d)}", flush=True)
d.to_parquet(f"{OUT}/gaia_xp_coords.parquet", index=False)
