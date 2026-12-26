"""Rebuild ONLY the flow's conditioning vector, with the codebase's standard token layout.

WHY. build_flow_data.py mean-pools BOTH token blocks across the 5 non-target modalities:

    sh = sum_m mask_m * shared_tokens[m]   / n_present      # correct: shared tokens are ALIGNED
    rs = sum_m mask_m * residual_tokens[m] / n_present      # WRONG: residuals are modality-SPECIFIC

A residual token is by construction the part of a modality that the others do NOT explain. Averaging
Gaia's residual with TESS's and LAMOST's throws away the one thing it encodes -- which modality it
came from -- and the divisor changes with how many modalities the star happens to have, so identical
physics lands at a different scale depending on availability. Every probe / fine-tune in this repo
uses the other layout (analysis/inclination_cleaning_ab.py:97):

    mean_full = concat( masked-mean(shared) , concat_m(residual_m) )

The flow was the only consumer that deviated, and it deviated on the block where it does damage:
ridge(cond -> teff,logg,feh) recovers [Fe/H] at R2 only 0.63 (apogee) / 0.57 (galah), while the
residual block ALONE reaches 0.54/0.47 -- i.e. the residuals carry real, complementary metallicity
information that the mean is smearing out. That lost [Fe/H] precision is the leading suspect for why
the `full` arm LOSES to a flow conditioned on nothing but true (teff, logg, feh).

WHAT THIS DOES. Recomputes the conditioning for the SAME stars, in the SAME order, as the existing
meta.parquet, and writes it to a NEW file (cond_concat.npy). flux/err/valid/meta and the train/val/
test split are untouched, so an arm trained on the new cond is directly comparable to the ones
already trained on cond.npy. Nothing is overwritten.

    [ mean(shared_others) | residual_m1 | ... | residual_m5 | presence(5) | log10 SNR ]
              128                 5 x 128                        5            1        = 774

Absent modalities contribute zeros to their residual slot (and the presence bits say which), instead
of silently rescaling everyone else's.

    python -m multimodal_alignment.generative.build_flow_cond --target apogee
    python -m multimodal_alignment.generative.build_flow_cond --target galah
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from multimodal_alignment.generative.build_flow_data import RAW_TOKENS, RUN, MULTIDESA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="apogee", choices=["apogee", "galah"])
    ap.add_argument("--out-name", default="cond_concat.npy")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--layout", default="published", choices=["published", "ladder"],
                    help="ladder: concat [shared | residual] of every other modality AND the astrometry "
                         "token, absent -> zeros. Same rule for every arm (vanilla has no residual), the ladder's "
                         "full-latent view. The presence/SNR tail is unchanged (astrometry is always present).")
    a = ap.parse_args()

    import sys
    for p in (str(MULTIDESA),):
        if p not in sys.path:
            sys.path.insert(0, p)
    from multimodal_alignment.evaluation.evaluate_alignment import _build_module_from_checkpoint

    out_dir = RUN / f"flow_{a.target}"
    meta = pd.read_parquet(out_dir / "meta.parquet")
    want = meta["gaia_source_id"].to_numpy().astype(np.int64)
    old = np.load(out_dir / "cond.npy")

    raw = np.load(RAW_TOKENS, allow_pickle=True)
    mods = [str(m) for m in raw["mods"]]
    dims = {m: int(d) for m, d in zip(mods, raw["mod_dims"])}
    sid = raw["star_ids"].astype(np.int64)
    masks = {m: raw[f"mask__{m}"].astype(bool) for m in mods}
    aux_all = np.asarray(raw["aux"], np.float32)

    # exact row order of meta.parquet -- the split lives on these rows, so it must not be permuted
    pos = pd.Series(np.arange(len(sid)), index=sid)
    pos = pos[~pos.index.duplicated(keep="first")].reindex(want)
    if pos.isna().any():
        raise SystemExit(f"[fatal] {int(pos.isna().sum())} meta stars missing from the raw tokens")
    idx = pos.to_numpy().astype(np.int64)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(RUN / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dims, dev, attach_v1_backbone_shim=True).eval()

    others = [m for m in mods if m != a.target]
    C = []
    with torch.no_grad():
        for s in range(0, len(idx), a.batch):
            j = idx[s:s + a.batch]
            lat, msk = {}, {}
            for m in mods:
                z = torch.tensor(raw[f"z__{m}"][j], dtype=torch.float32, device=dev)
                mk = torch.tensor(masks[m][j], device=dev)
                if m == a.target:                       # the leak-free step: target is never seen
                    z, mk = torch.zeros_like(z), torch.zeros_like(mk)
                lat[m], msk[m] = z, mk
            out = module(lat, msk, torch.tensor(aux_all[j], device=dev))
            w = torch.stack([msk[m].float() for m in others], 1)          # [B, 5]
            den = w.sum(1, keepdim=True).clamp(min=1.0)
            sh = (torch.stack([out.shared_tokens[m] for m in others], 1)
                  * w[..., None]).sum(1) / den                             # mean over modalities
            rs = torch.cat([out.residual_tokens[m] * msk[m].float()[:, None]
                            for m in others], 1)                           # CONCAT, absent -> zeros
            if a.layout == "ladder":
                slots = others + [m for m in out.shared_tokens if m not in mods]      # + astrometry
                C.append(torch.cat([torch.cat([out.shared_tokens[m], out.residual_tokens[m]], 1)
                                    * out.modality_mask[m].float()[:, None] for m in slots], 1).float().cpu().numpy())
                continue
            C.append(torch.cat([sh, rs], 1).float().cpu().numpy())
    C = np.concatenate(C)
    P = np.stack([masks[m][idx] for m in others], 1).astype(np.float32)
    snr = np.log10(np.clip(meta["snr"].to_numpy(), 1, None))[:, None].astype(np.float32)
    cond = np.concatenate([C, P, snr], 1).astype(np.float32)

    if a.layout == "ladder":
        w = out.shared_tokens[others[0]].shape[1] + out.residual_tokens[others[0]].shape[1]
        assert C.shape[1] == w * len(slots), (C.shape, w, slots)
        print(f"[cond] ladder layout: {len(slots)} x {w} = {C.shape[1]} | slots {slots}")
    d_res = out.residual_tokens[others[0]].shape[1]
    d_sh = C.shape[1] - d_res * len(others)
    print(f"[cond] {a.target}: {cond.shape} (was {old.shape})  order: {others}")
    print(f"[cond] layout: mean(shared)={d_sh} | {len(others)} x residual({d_res})={d_res*len(others)}"
          f" | presence={P.shape[1]} | logSNR=1")

    # the presence/SNR tail MUST be identical to the old file -- that is the proof the star order
    # was preserved and the split still means what it meant.
    tail_old, tail_new = old[:, -(P.shape[1] + 1):], cond[:, -(P.shape[1] + 1):]
    if not np.allclose(tail_old, tail_new, atol=1e-5):
        raise SystemExit("[fatal] presence/SNR tail differs from cond.npy -> star order NOT preserved")
    print(f"[cond] presence+SNR tail matches cond.npy exactly -> same stars, same order, same split")

    np.save(out_dir / a.out_name, cond)
    print(f"artifacts -> {out_dir / a.out_name}   (cond.npy untouched)")


if __name__ == "__main__":
    main()
