#!/usr/bin/env python3
"""SpecCLIP (Zhao et al. 2025, arXiv:2507.01939) embeddings of Gaia XP spectra for the FAME probe stars.

Input, as in their downstream-with-demo/predict_xp_wclip_v0.py: 343 flux points on np.arange(336, 1021, 2) nm,
divided by the flux at index 107 (550 nm). We build the sampled spectrum from the XP coefficients with the
GaiaXPy design and merge matrices; this reproduces the archive's XP_SAMPLED product to 1e-6 (checked on 20 stars).

Three views, each 768-d, loaded exactly as their StellarParameterPredictorXP does:
  enc    XP encoder alone (MLP autoencoder, their default):  model(flux)["latent"], the 768-d bottleneck
         (their demo reads ["embedding"], which only the transformer variant returns)
  clip   SpecCLIP "predrecon" model:                          model(flux, input_type="gaia_spectra")
  split  SpecCLIP "split" model:                              concat(shared, private)

    python3 analysis/run_specclip_embeddings.py --table <aion_gaia_table.npz> --repo <SpecCLIP checkout> \\
        --weights <dir with encoders/, specclip/> --out-dir <dir>
"""
import argparse
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--batch-size", type=int, default=2048)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.repo)
sys.path.insert(0, os.path.join(a.repo, "downstream-with-demo"))
# their script imports `sbi` for posterior heads we do not use; stub it so the package need not be installed
import types  # noqa: E402
for _m, _names in (("sbi", ()), ("sbi.inference", ("SNPE",)), ("sbi.utils", ("BoxUniform",)), ("sbi.neural_nets", ("posterior_nn",))):
    if _m not in sys.modules:
        try:
            __import__(_m)
        except ImportError:
            sys.modules[_m] = types.ModuleType(_m)
            for _n in _names:
                setattr(sys.modules[_m], _n, None)
import predict_xp_wclip_v0 as P  # noqa: E402  their loader code

from gaiaxpy.core.config import load_xpmerge_from_xml, load_xpsampling_from_xml  # noqa: E402

grid, merge = load_xpmerge_from_xml()
D = load_xpsampling_from_xml()
assert np.array_equal(np.asarray(grid), np.arange(336, 1021, 2)), "sampling grid is not SpecCLIP's"
T = np.load(a.table)
sid = T["star_ids"].astype("int64")
has = T["has_xp"].astype(bool) & np.isfinite(T["bp_coeff"]).all(1) & np.isfinite(T["rp_coeff"]).all(1)
idx = np.flatnonzero(has)
if a.limit:
    idx = idx[: a.limit]
spec = (T["bp_coeff"][idx].astype(np.float64) @ np.asarray(D["bp"])) * np.asarray(merge["bp"]) \
    + (T["rp_coeff"][idx].astype(np.float64) @ np.asarray(D["rp"])) * np.asarray(merge["rp"])
good = np.isfinite(spec).all(1) & (spec[:, 107] > 0)        # their normalisation divides by the 550 nm flux
idx, spec = idx[good], spec[good]
flux = (spec / spec[:, [107]]).astype(np.float32)
print(f"[in ] {len(sid)} stars, {has.sum()} with XP coefficients, {len(idx)} with a positive 550 nm flux", flush=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(fn, *args, **kw):
    """Their checkpoints pickle a few of their own module classes. Keep torch's weights_only=True and allowlist
    only classes from the `specclip` package and torch.nn, one at a time as torch names them; anything else aborts."""
    import importlib
    import pickle
    import re
    for _ in range(40):
        try:
            return fn(*args, **kw)
        except pickle.UnpicklingError as e:
            m = re.search(r"Unsupported global: GLOBAL ([\w.]+)", str(e))
            # also torch.nn modules and the two torch hooks an nn.Module pickle carries; nothing else
            if not m or not m.group(1).startswith(("specclip.", "torch.nn.", "torch.distributed._shard.sharded_tensor.",
                                                   "torch._utils.", "collections.", "lightning.pytorch.utilities.parsing.")):
                raise
            mod, _, name = m.group(1).rpartition(".")
            torch.serialization.add_safe_globals([getattr(importlib.import_module(mod), name)])
            print(f"[load] allowlisted {m.group(1)}", flush=True)
    raise RuntimeError("too many allowlist rounds")


xp_p, lrs_p = f"{a.weights}/encoders/xp_encoder_mlp.ckpt", f"{a.weights}/encoders/lrs_encoder.ckpt"
enc = load(P.SpecFormer.load_from_checkpoint, xp_p).to(dev).eval()
gx, ll = P.initialize_encoders(xp_encoder_path=xp_p, lrs_encoder_path=lrs_p)
clip = load(P.SpecClipModel.load_from_checkpoint, checkpoint_path=f"{a.weights}/specclip/specclip_model_predrecon_mlp.ckpt",
                                            gaia_xp_encoder=gx, lamost_lrs_encoder=ll, strict=True).to(dev).eval()
from specclip.models.specclip_reconstruct_split_5122562_mlp_recordloss import (  # noqa: E402
    SpecClipModel_reconstruct_split_5122562_mlp_recordloss as Split)
gxs, lls = P.initialize_encoders_split(xp_encoder_path=xp_p, lrs_encoder_path=lrs_p)
split = load(Split.load_from_checkpoint, checkpoint_path=f"{a.weights}/specclip/specclip_model_split_mlp.ckpt",
                                   gaia_xp_encoder=gxs, lamost_lrs_encoder=lls, strict=True).to(dev).eval()

E_ = {k: np.full((len(sid), 768), np.nan, np.float32) for k in ("enc", "clip", "split")}
with torch.no_grad():
    for s in range(0, len(idx), a.batch_size):
        j = idx[s:s + a.batch_size]
        x = torch.as_tensor(flux[s:s + a.batch_size], device=dev).unsqueeze(-1)       # (B, 343, 1)
        E_["enc"][j] = enc(x)["latent"].reshape(len(j), 768).float().cpu().numpy()    # the key their CLIP head reads
        E_["clip"][j] = clip(x, input_type="gaia_spectra").reshape(len(j), 768).float().cpu().numpy()
        sh, pr = split(x, input_type="gaia_spectra")
        E_["split"][j] = torch.cat([sh, pr], dim=-1).reshape(len(j), 768).float().cpu().numpy()
        if (s // a.batch_size) % 10 == 0:
            print(f"  [emb] {s + len(j)}/{len(idx)}", flush=True)
emb = np.zeros(len(sid), bool)
emb[idx] = True
os.makedirs(a.out_dir, exist_ok=True)
for k, v in E_.items():
    assert np.isfinite(v[idx]).all(), f"{k}: non-finite embedding"
    out = f"{a.out_dir}/specclip_xp_{k}_emb.npz"
    tmp = out + f".tmp{os.getpid()}.npz"
    np.savez(tmp, star_ids=sid, aion_emb=v, has_aion=emb, model=f"SpecCLIP/{k}", dim=768)
    os.replace(tmp, out)
    print(f"[out] {out}  col std median {np.median(v[idx].std(0)):.4f}", flush=True)
print(f"[done] {emb.sum()} stars embedded")
