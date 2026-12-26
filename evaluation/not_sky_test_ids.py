"""Gaia ids of every alignment star outside the sky-test side (train, val, buffer, mixed). Usage: <sky split dir> <out.npy>"""
import sys, numpy as np, pandas as pd
a = pd.read_parquet(sys.argv[1] + "/align_stars.parquet", columns=["gaia_source_id", "side"]).dropna(subset=["gaia_source_id"])
x = a.loc[a.side != "test", "gaia_source_id"].astype("int64").unique()
assert len(x) > 7_000_000, len(x)
np.save(sys.argv[2], x); print("[anom] excluded ids:", len(x))
