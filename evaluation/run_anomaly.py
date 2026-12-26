#!/usr/bin/env python3
"""Rare-populations table = analysis/anomaly_close_loose_ends.py, run
UNCHANGED through a wrapper that only
  * points --run-dir at a scratch dir whose config.json / best_checkpoint.pt
    are symlinks to the real run, so the output parquet lands in the scratch dir;
  * with --exclude: drops the listed stars from the master frame right after
    it is read (inside add_kinematics, the first thing main() does with it), so
    every population member AND every matched control is drawn from the
    complement; matching itself is unchanged.
Usage: run_anomaly.py <scratch_run_dir> <real_run_name> <out.parquet> [--exclude ids.npy]"""
import argparse, json as _json, os, sys, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathfix  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("scratch"); ap.add_argument("run"); ap.add_argument("out")
ap.add_argument("--exclude", default="")
ap.add_argument("--cpu-bf16", action="store_true", help="emulate the GPU run: evaluate_alignment.py:149 autocasts to bf16 only on CUDA; force bf16 autocast on CPU")
a = ap.parse_args()
M = pathfix.M; os.chdir(M)
for p in (M, f"{M}/analysis", f"{M}/multimodal_alignment/evaluation/fine_tune"):
    sys.path.insert(0, p)
real = f"{pathfix.FAME_OUT}/multimodal_alignment/logs/{a.run}"
os.makedirs(f"{a.scratch}/anomaly", exist_ok=True)
for f in ("config.json", "best_checkpoint.pt"):
    dst = f"{a.scratch}/{f}"
    if not os.path.lexists(dst):
        os.symlink(f"{real}/{f}", dst)
import pandas as _pd  # noqa
import multimodal_alignment.dataset as DS  # noqa
import multimodal_alignment.evaluation.fine_tune.datasets as FD  # noqa
pathfix.patch_module(DS); pathfix.patch_module(FD)
import anomaly_close_loose_ends as A  # noqa
pathfix.patch_module(A)
# hooks on the two file reads main() makes (identity: pathfix.fix)
A.json = types.SimpleNamespace(load=lambda fh: pathfix.fix(_json.load(fh)))


class _PD:
    def __getattr__(self, k):
        return getattr(_pd, k)

    def read_parquet(self, p, *args, **kw):
        return _pd.read_parquet(pathfix.fix(str(p)), *args, **kw)


A.pd = _PD()
if a.exclude:
    excl = set(np.load(a.exclude).astype("int64").tolist())
    _ak = A.add_kinematics

    def add_kinematics_excl(m):
        m = _ak(m)
        keep = ~m.gaia_source_id.isin(excl).fillna(False).to_numpy(dtype=bool)
        print(f"[wrap] master rows {len(m)} -> {int(keep.sum())} after excluding alignment train+val", flush=True)
        return m[keep].copy()
    A.add_kinematics = add_kinematics_excl
if a.cpu_bf16:
    import torch
    _ac = torch.amp.autocast

    def _autocast(device_type, *args, enabled=True, dtype=None, **kw):
        if device_type == "cuda" and not torch.cuda.is_available():
            return _ac("cpu", enabled=True, dtype=torch.bfloat16)
        return _ac(device_type, *args, enabled=enabled, dtype=dtype, **kw)
    torch.amp.autocast = _autocast
    print("[wrap] CPU bf16 autocast forced in token extraction", flush=True)
sys.argv = ["anomaly_close_loose_ends.py", "--run-dir", a.scratch, "--out", a.out]
A.main()
