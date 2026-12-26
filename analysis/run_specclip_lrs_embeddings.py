"""SpecCLIP (Zhang et al. 2025, arXiv:2507.01939) LAMOST LRS embeddings for the FAME probe stars (LAMOST arm).

Input exactly as in their downstream-with-demo/predict_lrs_wclip_v0.py: LAMOST flux + wavelength (log-linear, air),
continuum from their `gaspp_fitcont2` (their default cfsnr=60, as `load_spectrum_data` uses; the measured
SNR is not passed), flux / continuum, resampled by `interpolate_spectrum` onto their log grid of 1,462 points
(4000-5598 A). Three views, as for the XP arm: `enc` = LRS masked-transformer encoder (token-mean of "embedding",
their line `torch.mean(outputs['embedding'], -2)`), `clip` = aligned predrecon head, `split` = shared+private head.
Spectra come from our HEALPix HDF5 shards (nside 16, ring), keyed by LAMOST obsid, as in src/cross_modal.py.

    python3 analysis/run_specclip_lrs_embeddings.py --table <aion_gaia_table.npz> --master <probeset_master.parquet> \\
        --repo <SpecCLIP checkout> --weights <weights dir> --out-dir <dir> [--limit N] [--workers 15]
Outputs <out-dir>/specclip_lrs_{enc,clip,split}_emb.npz (star_ids, aion_emb, has_aion) in the table's star order,
plus <out-dir>/specclip_lrs_input.npz (the 1,462-point normalised spectra) so the preprocessing is not repeated.
"""
import argparse
import os
import sys
import types
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd
import torch

from util.paths import FAME_DATA

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--master", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--hdf5-dir", default=f"{FAME_DATA}/lamost/hdf5_data")
ap.add_argument("--batch-size", type=int, default=512)
ap.add_argument("--workers", type=int, default=15)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.repo)
sys.path.insert(0, os.path.join(a.repo, "downstream-with-demo"))
for _m, _names in (("sbi", ()), ("sbi.inference", ("SNPE",)), ("sbi.utils", ("BoxUniform",)), ("sbi.neural_nets", ("posterior_nn",))):
    if _m not in sys.modules:
        try:
            __import__(_m)
        except ImportError:
            sys.modules[_m] = types.ModuleType(_m)
            for _n in _names:
                setattr(sys.modules[_m], _n, None)
import predict_lrs_wclip_v0 as P  # noqa: E402

from astropy_healpix import HEALPix  # noqa: E402
import astropy.units as u  # noqa: E402
from astropy.coordinates import SkyCoord  # noqa: E402

NPTS = 1462


def load(fn, *args, **kw):
    """weights_only=True with a narrow allowlist (same as run_specclip_embeddings.py)."""
    import importlib
    import pickle
    import re
    for _ in range(40):
        try:
            return fn(*args, **kw)
        except pickle.UnpicklingError as e:
            m = re.search(r"Unsupported global: GLOBAL ([\w.]+)", str(e))
            if not m or not m.group(1).startswith(("specclip.", "torch.nn.", "torch.distributed._shard.sharded_tensor.",
                                                   "torch._utils.", "collections.", "lightning.pytorch.utilities.parsing.")):
                raise
            mod, _, name = m.group(1).rpartition(".")
            torch.serialization.add_safe_globals([getattr(importlib.import_module(mod), name)])
    raise RuntimeError("too many allowlist rounds")


def prep_shard(job):
    """One HDF5 shard: returns {gaia_source_id: 1462-point normalised flux or None}."""
    hp, rows = job
    out = {}
    path = os.path.join(a.hdf5_dir, f"healpix_{hp}.h5")
    if not os.path.exists(path):
        return {g: None for g, _ in rows}
    with h5py.File(path, "r") as f:
        des = [d.decode() if isinstance(d, bytes) else str(d) for d in f["designation"][:]]
        idx = {d[:-2] if d.endswith(".0") else d: i for i, d in enumerate(des)}
        for gid, obsid in rows:
            i = idx.get(str(int(obsid)))
            if i is None:
                out[gid] = None
                continue
            w, fl = f["wavelength"][i].astype(np.float64), f["flux"][i].astype(np.float64)
            try:
                ok = np.isfinite(w) & np.isfinite(fl) & (w > 0)
                w, fl = w[ok], fl[ok]
                c = P.gaspp_fitcont2(w, fl)                      # their continuum, default cfsnr
                _, nf = P.interpolate_spectrum(w, fl / c, num_points=NPTS)
                out[gid] = nf.astype(np.float32) if np.isfinite(nf).all() else None
            except Exception:
                out[gid] = None
    return out


T = np.load(a.table)
sid = T["star_ids"].astype("int64")
m = pd.read_parquet(a.master, columns=["gaia_source_id", "lamost_obsid", "ra", "dec", "has_lamost"])
m = m[m.has_lamost & m.lamost_obsid.notna()].drop_duplicates("gaia_source_id").set_index("gaia_source_id")
m = m.loc[m.index.intersection(sid)]
if a.limit:
    m = m.iloc[: a.limit]
hp = HEALPix(nside=16, order="ring", frame="icrs").skycoord_to_healpix(
    SkyCoord(ra=m.ra.to_numpy() * u.deg, dec=m.dec.to_numpy() * u.deg, frame="icrs"))
jobs = [(int(h), list(zip(g.index.to_numpy(), g.lamost_obsid.to_numpy()))) for h, g in m.groupby(hp)]
print(f"[in ] {len(sid)} stars, {len(m)} with a LAMOST obsid, {len(jobs)} HEALPix shards", flush=True)

os.makedirs(a.out_dir, exist_ok=True)
cache = f"{a.out_dir}/specclip_lrs_input{'_limit' + str(a.limit) if a.limit else ''}.npz"
if os.path.exists(cache):
    z = np.load(cache)
    X, ids = z["flux"], z["star_ids"]
    print(f"[prep] reused {cache}", flush=True)
else:
    with Pool(a.workers) as pool:
        res = {}
        for k, d in enumerate(pool.imap_unordered(prep_shard, jobs, chunksize=1)):
            res.update(d)
            if k % 100 == 0:
                print(f"  [prep] {k}/{len(jobs)} shards", flush=True)
    ids = np.array([g for g, v in res.items() if v is not None], dtype="int64")
    X = np.stack([res[g] for g in ids]) if len(ids) else np.zeros((0, NPTS), np.float32)
    np.savez(cache, star_ids=ids, flux=X)
    print(f"[prep] {len(ids)} of {len(m)} spectra normalised and resampled ({len(m) - len(ids)} failed) -> {cache}", flush=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
xp_p, lrs_p = f"{a.weights}/encoders/xp_encoder_mlp.ckpt", f"{a.weights}/encoders/lrs_encoder.ckpt"
enc = load(P.SpecFormer.load_from_checkpoint, lrs_p).to(dev).eval()
gx, ll = P.initialize_encoders(xp_encoder_path=xp_p, lrs_encoder_path=lrs_p)
clip = load(P.SpecClipModel.load_from_checkpoint, checkpoint_path=f"{a.weights}/specclip/specclip_model_predrecon_mlp.ckpt",
            gaia_xp_encoder=gx, lamost_lrs_encoder=ll, strict=True).to(dev).eval()
from specclip.models.specclip_reconstruct_split_5122562_mlp_recordloss import (  # noqa: E402
    SpecClipModel_reconstruct_split_5122562_mlp_recordloss as Split)
gxs, lls = P.initialize_encoders_split(xp_encoder_path=xp_p, lrs_encoder_path=lrs_p)
split = load(Split.load_from_checkpoint, checkpoint_path=f"{a.weights}/specclip/specclip_model_split_mlp.ckpt",
             gaia_xp_encoder=gxs, lamost_lrs_encoder=lls, strict=True).to(dev).eval()

pos = pd.Series(np.arange(len(sid)), index=sid)
idx = pos.loc[ids].to_numpy()
E_ = {k: np.full((len(sid), 768), np.nan, np.float32) for k in ("enc", "clip", "split")}
with torch.no_grad():
    for s in range(0, len(idx), a.batch_size):
        j = idx[s:s + a.batch_size]
        x = torch.as_tensor(X[s:s + a.batch_size], device=dev).unsqueeze(-1)            # (B, 1462, 1)
        E_["enc"][j] = enc(x)["embedding"].mean(-2).reshape(len(j), 768).float().cpu().numpy()
        E_["clip"][j] = clip(x, input_type="lamost_spectra").reshape(len(j), 768).float().cpu().numpy()
        sh, pr = split(x, input_type="lamost_spectra")
        E_["split"][j] = torch.cat([sh, pr], dim=-1).reshape(len(j), 768).float().cpu().numpy()
        if (s // a.batch_size) % 20 == 0:
            print(f"  [emb] {s + len(j)}/{len(idx)}", flush=True)
emb = np.zeros(len(sid), bool)
emb[idx] = True
for k, v in E_.items():
    assert np.isfinite(v[idx]).all(), f"{k}: non-finite embedding"
    out = f"{a.out_dir}/specclip_lrs_{k}_emb{'_limit' + str(a.limit) if a.limit else ''}.npz"
    tmp = out + f".tmp{os.getpid()}.npz"
    np.savez(tmp, star_ids=sid, aion_emb=v, has_aion=emb, model=f"SpecCLIP-LRS/{k}", dim=768)
    os.replace(tmp, out)
    print(f"[out] {out}  col std median {np.median(v[idx].std(0)):.4f}", flush=True)
print(f"[done] {emb.sum()} stars embedded")
