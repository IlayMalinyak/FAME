"""Rewrite an encoder cache in the row order of a reference cache.

Why: build_stratified_min1_subset draws from pools ordered by Python set iteration over the cache's anchors, and
that order follows the cache row order. Each LAMOST encode fills its ~790 unreadable spectra with different
duplicate rows, so two caches of the same catalogue give different 361k draws at the same seed. Row i of the output
is the first --src row holding the reference's i-th id, so ids.parquet equals the reference's and the draw is the
reference's. The unordered cache is kept as <src>_raworder and the ordered one takes the name <src>.

  python3 scripts/reorder_cache_like.py --ref <cache of the current FAME> --src <new cache> [--ids-only]
"""
import argparse, json, os, shutil
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--ref", required=True); p.add_argument("--src", required=True)
p.add_argument("--id-col", default="obsid"); p.add_argument("--chunk", type=int, default=100_000)
p.add_argument("--ids-only", action="store_true", help="check the row map only, write nothing")
a = p.parse_args()
ref, src = a.ref.rstrip("/"), a.src.rstrip("/")
ref_df = pd.read_parquet(f"{ref}/ids.parquet"); src_df = pd.read_parquet(f"{src}/ids.parquet")
rid, sid = ref_df[a.id_col].to_numpy(), src_df[a.id_col].to_numpy()
first = pd.Series(np.arange(len(sid)), index=sid); first = first[~first.index.duplicated()]   # first row per id, as the loader keeps
assert set(first.index) == set(rid), "the two caches do not hold the same ids"
idx = first.reindex(rid).to_numpy()
assert np.array_equal(sid[idx], rid)
print(f"[reorder] {len(rid):,} rows, {len(first):,} unique ids, {(idx != np.arange(len(idx))).sum() if len(idx) == len(sid) else -1:,} rows move", flush=True)
if a.ids_only:
    raise SystemExit(0)

out = src + "_ord"; os.makedirs(out, exist_ok=False)
for name in ("features", "predictions", "targets"):
    S = np.load(f"{src}/{name}.npy", mmap_mode="r")
    O = np.lib.format.open_memmap(f"{out}/{name}.npy", mode="w+", dtype=S.dtype, shape=(len(idx),) + S.shape[1:])
    for i in range(0, len(idx), a.chunk):
        j = idx[i:i + a.chunk]; o = np.argsort(j)            # sorted read from the memmap, then back to output order
        blk = np.asarray(S[j[o]]); O[i:i + a.chunk] = blk[np.argsort(o)]
    O.flush()
    chk = np.random.RandomState(0).choice(len(idx), 2000, replace=False)
    assert all(np.array_equal(O[c], S[idx[c]], equal_nan=True) for c in chk), name
    del O; print(f"[reorder] {name} {S.shape} written and spot-checked", flush=True)
ref_df.to_parquet(f"{out}/ids.parquet")
assert np.array_equal(pd.read_parquet(f"{out}/ids.parquet")[a.id_col].to_numpy(), rid)
m = json.load(open(f"{src}/metadata.json"))
m.update(n_samples=len(idx), feature_shape=[len(idx), m["feature_dim"]], reordered_like=ref)
json.dump(m, open(f"{out}/metadata.json", "w"), indent=2)
for f in os.listdir(src):                                   # anything else the encoder wrote, unchanged
    if not os.path.exists(f"{out}/{f}") and os.path.isfile(f"{src}/{f}"):
        shutil.copy2(f"{src}/{f}", f"{out}/{f}")
os.rename(src, src + "_raworder"); os.rename(out, src)
print(f"[reorder] done: {src} is in the row order of {ref}; unordered copy at {src}_raworder", flush=True)
