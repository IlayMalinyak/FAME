#!/usr/bin/env python3
"""Embed our stars with AION-1, using EVERY modality it actually has for them.

WHY NOT GAIA-ONLY
-----------------
An earlier version fed AION nothing but Gaia, justified by an SDSS
cross-match of 42/144,974 (0.03%). That justification does not survive contact
with the data:

  * SDSS is a SPECTROSCOPIC survey with a sparse, colour-selected target list.
    The Legacy Survey is an IMAGING survey and catalogues everything it detects.
    Carrying a spectroscopic hit rate over to an imaging catalogue is the same
    error as quoting a sky-CELL bound as coverage.
  * The old note said "our Kepler field is NORTH". Only 5.0% of this sample is
    in the Kepler field — it is all-sky TESS, median dec +34.7 deg, 46% of it
    below dec +32, squarely inside DECaLS/DES.

TRUE measured coverage (1", random sample): Legacy Survey DR10 **51.5%**,
DESI DR1 1.83%, SDSS DR17 0.33%. So AION had been running at roughly half
strength on ~69,000 stars. See `fetch_legacysurvey_dr10.py`.

TOKEN BUDGET — the trap that would have silently truncated everything
----------------------------------------------------------------------
`forward_mask_encoder` keeps only the first `num_encoder_tokens` after sorting
valid-before-masked, and SILENTLY DROPS the rest. The Gaia block is 116 tokens,
so the old default of 256 was fine. A Legacy Survey image alone is **576**, and
a spectrum 273 — a full star is ~977. Leaving the old default would have thrown
away most of the image and reported it as a result. This script now sizes the
budget from the ACTUAL token count per group and refuses to silently truncate.

WHY GROUPS INSTEAD OF MASKS
---------------------------
AION does support partial modality sets via a per-token `mask` dict. But a mask
still pays full compute for absent modalities — 576 image tokens for a star with
no image. Instead we bucket stars by their exact coverage pattern and give each
bucket only the modalities it has. Same result, and the ~46% of stars with no
image never pay for one.

🚩 MASKED MEAN, NOT PLAIN MEAN. `model.encode()` throws away the encoder mask,
so it cannot be used here: the encoder pads up to `num_encoder_tokens` with
ZEROED pad tokens, and a plain `.mean(1)` would divide by the padded length and
shrink every embedding toward zero by a factor that depends on how many
modalities the star had. We call `embed_inputs` + `_encode` directly and average
over VALID tokens only.

🚩 RAW INPUTS. AION's scalar codec `_encode()` is the identity; quantisation
statistics ship with the pretrained codec. Fluxes go in as published
nanomaggies. Do NOT pre-normalise.

POOLING IS A CHOICE, AND IT IS OURS
-----------------------------------
AION's own protocol pools with a LEARNED cross-attention layer + MLP (paper
S7.2), which is not a frozen readout and so is not comparable to a frozen ridge
on FAME. `--pool mean` averages valid tokens. `--pool block` averages within
each survey block and concatenates, so a 576-token image cannot swamp a
1-token parallax. Report which was used; they are different representations.
`--pool ragged` keeps every VALID token (pads dropped) for every coverage
pattern, streamed to `<out>.tokens.f16` (float16, (total_tokens, D)) with an
index npz at `<out>` (start/length per star, survey-block id per token). This
is the input of the B3 learned attention-pooling probe
(analysis/b3_attnpool_probe.py). AION-L Gaia-only is ~32 GB for 135k stars;
all-modality ~120 GB (images are 576 tokens), so point --out off /rg.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

# Survey blocks for `--pool block`, in a fixed order so the output dimension is
# stable no matter which modalities a given star happened to have.
BLOCKS = ["gaia_xp", "gaia_scalar", "ls_scalar", "ls_image", "spectrum"]
BLOCK_OF = {
    "tok_xp_bp": "gaia_xp", "tok_xp_rp": "gaia_xp",
    "tok_parallax": "gaia_scalar", "tok_ra": "gaia_scalar",
    "tok_dec": "gaia_scalar", "tok_flux_g_gaia": "gaia_scalar",
    "tok_flux_bp_gaia": "gaia_scalar", "tok_flux_rp_gaia": "gaia_scalar",
    "tok_flux_g": "ls_scalar", "tok_flux_r": "ls_scalar",
    "tok_flux_i": "ls_scalar", "tok_flux_z": "ls_scalar",
    "tok_flux_w1": "ls_scalar", "tok_flux_w2": "ls_scalar",
    "tok_flux_w3": "ls_scalar", "tok_flux_w4": "ls_scalar",
    "tok_ebv": "ls_scalar", "tok_shape_e1": "ls_scalar",
    "tok_shape_e2": "ls_scalar", "tok_shape_r": "ls_scalar",
    "tok_image": "ls_image",
    "tok_spectrum_desi": "spectrum", "tok_spectrum_sdss": "spectrum",
}
LS_SCALARS = ["flux_g", "flux_r", "flux_i", "flux_z", "flux_w1", "flux_w2",
              "flux_w3", "flux_w4", "ebv", "shape_e1", "shape_e2", "shape_r"]


def load_cutouts(d: Path, n: int, size: int = 96, min_bands: int = 4):
    """Consolidate the cutout shards into a disk-backed memmap.

    🐞 Do NOT materialise a dense (n_stars, 4, 96, 96) array — at 144,974 stars
    that is 21 GB of RAM for a cube that is ~half empty. We pack only the stars
    that HAVE a cutout into a contiguous memmap on disk (~5 GB at 4-band) and
    keep a row->slot index, so the batch loop pages in just what it touches.

    🔑 BANDS ARE DETECTED PER STAR, NOT ASSUMED. `ImagePadder` (aion/codecs/
    preprocessing/image.py) pads to 9 channels, places the bands you name at
    their BAND_TO_INDEX slots and returns a channel_mask — so a partial band set
    is fully supported and the absent channels are MASKED. Passing a grz stamp
    as DES-G/R/I/Z instead would tell the model it measured an i-band flux of
    exactly zero, which is a fabricated observation.
    This matters a lot here: DECam i covers only the DES footprint, so requiring
    4 bands keeps just **8.5%** of matched stars, while grz keeps most of the
    southern ~60%. We therefore return a per-star BAND CODE (bit i = plane i is
    non-empty) and the caller groups by it, naming exactly the bands present.
    """
    shards = sorted(d.glob("cut_*.npz"))
    if not shards:
        raise SystemExit(f"[fatal] no cut_*.npz shards in {d}")
    merged, index = d / "_merged.npy", d / "_merged_idx.npz"
    stamp = f"{len(shards)}:{sum(p.stat().st_size for p in shards)}:{min_bands}"
    if not (index.exists() and str(np.load(index)["stamp"]) == stamp):
        slot = np.full(n, -1, np.int64)
        code = np.zeros(n, np.int8)
        keep, codes, bad = [], [], []
        for p in shards:                      # pass 1: who survives the cut
            try:
                zz = np.load(p)
                _ = zz["image"].shape
            except Exception as e:            # noqa: BLE001
                # A shard truncated by a crash or a concurrent writer must not
                # take down the whole merge — name it and carry on.
                print(f"[img] SKIPPING unreadable shard {p.name}: "
                      f"{type(e).__name__}", flush=True)
                bad.append(p)
                continue
            # Band presence is derived from the PIXELS, not from the stored
            # count, so shards written before per-band bookkeeping existed still
            # work and there is one source of truth.
            present = np.abs(zz["image"]).sum(axis=(2, 3)) > 0     # (n, 4)
            c = (present * (1 << np.arange(4))).sum(1).astype(np.int8)
            m = zz["ok"] & (present.sum(1) >= min_bands)
            keep.append(zz["rows"][m])
            codes.append(c[m])
        rows = np.concatenate(keep) if keep else np.array([], np.int64)
        cds = np.concatenate(codes) if codes else np.array([], np.int8)
        o = np.argsort(rows, kind="stable")
        rows, cds = rows[o], cds[o]
        slot[rows] = np.arange(len(rows))
        code[rows] = cds
        mm = np.lib.format.open_memmap(merged, mode="w+", dtype=np.float32,
                                       shape=(max(len(rows), 1), 4, size, size))
        for p in shards:                      # pass 2: copy the pixels
            if p in bad:
                continue
            zz = np.load(p)
            present = np.abs(zz["image"]).sum(axis=(2, 3)) > 0
            m = zz["ok"] & (present.sum(1) >= min_bands)
            if m.any():
                mm[slot[zz["rows"][m]]] = zz["image"][m]
        mm.flush()
        del mm
        np.savez(index, slot=slot, code=code, stamp=stamp)
        print(f"[img] consolidated {len(shards)} shards -> {merged} "
              f"({len(rows)} stars, {merged.stat().st_size / 1e9:.1f} GB)",
              flush=True)
    zi = np.load(index)
    slot, code = zi["slot"], zi["code"]
    ok = slot >= 0
    print(f"[img] {len(shards)} shards, {ok.sum()} stars with a >={min_bands}-band "
          f"cutout", flush=True)
    for c in sorted(set(code[ok].tolist())):
        names = "".join(b for k, b in enumerate("griz") if c & (1 << k))
        print(f"      {int(((code == c) & ok).sum()):7d}  bands {names}", flush=True)
    return np.load(merged, mmap_mode="r"), slot, code, ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="npz from build_aion_gaia_table.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="polymathic-ai/aion-base")
    ap.add_argument("--ls-match", default=None,
                    help="npz from fetch_legacysurvey_dr10.py (12 LS scalars)")
    ap.add_argument("--ls-cutouts", default=None,
                    help="dir of cut_*.npz from fetch_ls_cutouts.py (tok_image)")
    ap.add_argument("--spectra", default=None,
                    help="npz from fetch_aion_spectra.py (DESI / SDSS)")
    ap.add_argument("--pool", choices=["mean", "block", "tokens", "ragged"], default="mean")
    ap.add_argument("--no-gaia", action="store_true",
                    help="encode the non-Gaia inputs alone (separate pass). Stars with no "
                         "non-Gaia input are not embedded. The star set still requires the full Gaia block.")
    ap.add_argument("--gaia-xp-only", action="store_true",
                    help="input-matched AION vs FAME-gaia: feed only the XP coefficients "
                         "(GaiaXpBp, GaiaXpRp), no parallax / ra / dec / Gaia fluxes. Use without --ls-match/--spectra.")
    ap.add_argument("--batch-size", type=int, default=64,
                    help="lower than the old 256: an image adds 576 tokens/star")
    ap.add_argument("--num-encoder-tokens", type=int, default=0,
                    help="0 = size it from the actual token count (recommended)")
    ap.add_argument("--min-bands", type=int, default=3,
                    help="cutouts need this many non-empty planes; 4 = genuine "
                         "DECam griz, since AION types stamps as DES bands")
    args = ap.parse_args()

    from aion import AION
    from aion.codecs import CodecManager
    from aion.modalities import (Dec, DESISpectrum, GaiaFluxBp, GaiaFluxG,
                                 GaiaFluxRp, GaiaParallax, GaiaXpBp, GaiaXpRp,
                                 LegacySurveyEBV, LegacySurveyFluxG,
                                 LegacySurveyFluxI, LegacySurveyFluxR,
                                 LegacySurveyFluxW1, LegacySurveyFluxW2,
                                 LegacySurveyFluxW3, LegacySurveyFluxW4,
                                 LegacySurveyFluxZ, LegacySurveyImage,
                                 LegacySurveyShapeE1, LegacySurveyShapeE2,
                                 LegacySurveyShapeR, Ra, SDSSSpectrum)

    LS_CLS = {"flux_g": LegacySurveyFluxG, "flux_r": LegacySurveyFluxR,
              "flux_i": LegacySurveyFluxI, "flux_z": LegacySurveyFluxZ,
              "flux_w1": LegacySurveyFluxW1, "flux_w2": LegacySurveyFluxW2,
              "flux_w3": LegacySurveyFluxW3, "flux_w4": LegacySurveyFluxW4,
              "ebv": LegacySurveyEBV, "shape_e1": LegacySurveyShapeE1,
              "shape_e2": LegacySurveyShapeE2, "shape_r": LegacySurveyShapeR}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(args.table)
    star_ids = z["star_ids"].astype("int64")
    N = len(star_ids)
    has_gaia = z["complete"].astype(bool)
    print(f"[in ] {N} stars, {has_gaia.sum()} with the full Gaia block "
          f"({100 * has_gaia.mean():.1f}%)", flush=True)

    # ---- optional modality sources -----------------------------------------
    ls, has_ls = None, np.zeros(N, bool)
    if args.ls_match:
        d = np.load(args.ls_match)
        if not np.array_equal(d["star_ids"], star_ids):
            raise SystemExit("[fatal] --ls-match star_ids do not match --table")
        has_ls = d["has_ls"].astype(bool)
        ls = {k: np.nan_to_num(d[k].astype(np.float32)) for k in LS_SCALARS}
        print(f"[ls ] {has_ls.sum()} stars with Legacy Survey scalars "
              f"({100 * has_ls.mean():.1f}%)", flush=True)

    img, img_slot, has_img = None, None, np.zeros(N, bool)
    img_code = np.zeros(N, np.int8)
    if args.ls_cutouts:
        img, img_slot, img_code, has_img = load_cutouts(
            Path(args.ls_cutouts), N, min_bands=args.min_bands)

    spec, has_desi, has_sdss = {}, np.zeros(N, bool), np.zeros(N, bool)
    if args.spectra:
        d = np.load(args.spectra)
        for name in ("desi", "sdss"):
            if f"rows_{name}" not in d:
                continue
            rows = d[f"rows_{name}"]
            spec[name] = dict(rows=rows, flux=d[f"flux_{name}"],
                              ivar=d[f"ivar_{name}"], mask=d[f"mask_{name}"],
                              wave=d[f"wave_{name}"],
                              pos={int(r): i for i, r in enumerate(rows)})
            h = np.zeros(N, bool)
            h[rows] = True
            if name == "desi":
                has_desi = h
            else:
                has_sdss = h
            print(f"[spc] {h.sum()} stars with a {name.upper()} spectrum",
                  flush=True)
    # A star can only carry ONE spectrum token stream per survey; if it somehow
    # has both, prefer DESI (deeper, and 5x more of them here).
    has_sdss &= ~has_desi

    model = AION.from_pretrained(args.model).to(dev).eval()
    cm = CodecManager(device=dev)
    print(f"[mdl] {args.model} on {dev}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params",
          flush=True)

    # ---- bucket stars by exact coverage pattern -----------------------------
    # 🔑 The image BAND SET is part of the pattern, not just image yes/no: each
    # bucket names exactly the bands it actually has, so a grz star is never
    # told it measured zero i-band flux.
    pat = (has_ls.astype(np.int64)
           | (img_code.astype(np.int64) & 0xF) << 1
           | has_desi.astype(np.int64) << 5
           | has_sdss.astype(np.int64) << 6)
    pat[~has_gaia] = -1                    # no Gaia -> AION cannot embed at all
    groups = {int(p): np.flatnonzero(pat == p) for p in np.unique(pat)
              if p >= 0 and not (args.no_gaia and p == 0)}
    print(f"[grp] {len(groups)} coverage patterns:", flush=True)
    for p, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        bands = "".join(b for k, b in enumerate("griz") if (p >> 1) & (1 << k))
        tags = ([] if args.no_gaia else ["gaia"]) + (["ls"] if p & 1 else []) \
            + ([f"img[{bands}]"] if bands else []) \
            + (["desi"] if (p >> 5) & 1 else []) + (["sdss"] if (p >> 6) & 1 else [])
        print(f"      {len(rows):7d}  {'+'.join(tags)}", flush=True)

    out_dim = {}
    store: dict[int, np.ndarray] = {}
    ntok_seen = set()

    # 🐞 ONE BAD GROUP MUST NOT DESTROY THE RUN. The output npz is only written
    # at the end, so when a spectrum codec failed to load on the LAST 0.1% of
    # stars it discarded 26 minutes of completed image embedding and the job
    # moved on to the next model size looking healthy. Groups are independent —
    # a failure now costs only that group's stars, which are reported and left
    # NaN (and therefore excluded from the paired intersection downstream).
    failed_groups = {}
    if args.pool == "ragged":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tok_path = out.with_name(out.name + ".tokens.f16")
        tok_tmp = tok_path.with_name(f".{tok_path.name}.{os.getpid()}.tmp")
        tok_f = open(tok_tmp, "wb")
        start = np.full(N, -1, np.int64)
        length = np.zeros(N, np.int64)
        blocks_all, n_written = [], 0
    for p, rows in groups.items():
      try:
        for i in range(0, len(rows), args.batch_size):
            idx = rows[i: i + args.batch_size]

            def T(key, src=None):
                a = np.asarray(src[key] if src is not None else z[key])[idx]
                return torch.as_tensor(a, dtype=torch.float32, device=dev)

            mods = [GaiaXpBp(value=T("bp_coeff")), GaiaXpRp(value=T("rp_coeff")),
                    GaiaParallax(value=T("parallax")), Ra(value=T("ra")),
                    Dec(value=T("dec")), GaiaFluxG(value=T("flux_g")),
                    GaiaFluxBp(value=T("flux_bp")),
                    GaiaFluxRp(value=T("flux_rp"))]
            if args.gaia_xp_only:
                mods = mods[:2]                    # GaiaXpBp, GaiaXpRp only
            if args.no_gaia:
                mods = []
            if p & 1:
                mods += [LS_CLS[k](value=T(k, ls)) for k in LS_SCALARS]
            bcode = (p >> 1) & 0xF
            if bcode:
                planes = [k for k in range(4) if bcode & (1 << k)]
                names = ["DES-G", "DES-R", "DES-I", "DES-Z"]
                mods.append(LegacySurveyImage(
                    flux=torch.as_tensor(
                        np.ascontiguousarray(img[img_slot[idx]][:, planes]),
                        dtype=torch.float32, device=dev),
                    bands=[names[k] for k in planes]))
            for bit, name, cls in ((1 << 5, "desi", DESISpectrum),
                                   (1 << 6, "sdss", SDSSSpectrum)):
                if not (p & bit):
                    continue
                s = spec[name]
                j = np.array([s["pos"][int(r)] for r in idx])
                mods.append(cls(
                    flux=torch.as_tensor(s["flux"][j], dtype=torch.float32, device=dev),
                    ivar=torch.as_tensor(s["ivar"][j], dtype=torch.float32, device=dev),
                    mask=torch.as_tensor(s["mask"][j], dtype=torch.bool, device=dev),
                    wavelength=torch.as_tensor(s["wave"][j], dtype=torch.float32,
                                               device=dev)))

            with torch.no_grad():
                toks = cm.encode(*mods)
                ntok = int(sum(t.shape[1] if t.dim() > 1 else 1
                               for t in toks.values()))
                nt = args.num_encoder_tokens or ntok
                if nt < ntok:
                    raise SystemExit(
                        f"[fatal] --num-encoder-tokens {nt} < {ntok} actual "
                        f"tokens: AION would SILENTLY DROP the remainder. "
                        f"Raise it or leave it at 0 to auto-size.")
                ntok_seen.add(ntok)
                et, ee, em, mm = model.embed_inputs(toks, num_encoder_tokens=nt)
                e = model._encode(et, ee, em)          # (B, nt, D)
                valid = ~em.squeeze(1).bool()          # (B, nt), True = real
                if args.pool in ("block", "ragged"):
                    # 🐞 mod_mask holds a GLOBAL modality id
                    # (`self.modality_info[mod]["id"]` in cat_encoder_tensors),
                    # NOT the position of the key in the input dict. Comparing
                    # against enumerate() order matched nothing and produced an
                    # all-zero embedding with no error. Map through modality_info.
                    bid = torch.full_like(mm, -1)
                    for bi, b in enumerate(BLOCKS):
                        for key in toks:
                            if BLOCK_OF.get(key) == b and key in model.modality_info:
                                bid[mm == model.modality_info[key]["id"]] = bi
                    # Every valid token must land in exactly one block, or the
                    # pooling is silently dropping part of the representation.
                    lost = int((valid & (bid < 0)).sum())
                    if lost:
                        raise SystemExit(
                            f"[fatal] --pool {args.pool}: {lost} valid tokens matched "
                            f"no block. Keys={list(toks)} — extend BLOCK_OF.")
                if args.pool == "ragged":
                    ef = e.to(torch.float16).cpu().numpy()
                    vb, bb = valid.cpu().numpy(), bid.cpu().numpy()
                    for k, r in enumerate(idx):
                        t = ef[k][vb[k]]
                        tok_f.write(np.ascontiguousarray(t).tobytes())
                        start[r], length[r] = n_written, len(t)
                        n_written += len(t)
                        blocks_all.append(bb[k][vb[k]].astype(np.uint8))
                    out_dim[e.shape[-1]] = True
                    if (i // args.batch_size) % 20 == 0:
                        print(f"  [emb] pattern {p}: {i + len(idx)}/{len(rows)} "
                              f"({ntok} tokens)", flush=True)
                    continue
                if args.pool == "tokens":
                    if len(groups) > 1:
                        raise SystemExit(
                            "[fatal] --pool tokens needs one coverage pattern; "
                            "token counts differ per star here.")
                    v = e
                elif args.pool == "mean":
                    w = valid.unsqueeze(-1).to(e.dtype)
                    v = (e * w).sum(1) / w.sum(1).clamp(min=1.0)
                else:                                   # block
                    # An absent block (bid never equals bi) pools to zeros.
                    parts = []
                    for bi in range(len(BLOCKS)):
                        w = ((bid == bi) & valid).unsqueeze(-1).to(e.dtype)
                        parts.append((e * w).sum(1) / w.sum(1).clamp(min=1.0))
                    v = torch.cat(parts, dim=1)

            arr = v.float().cpu().numpy()
            out_dim[arr.shape[-1]] = True
            for k, r in enumerate(idx):
                store[int(r)] = arr[k]
            if (i // args.batch_size) % 20 == 0:
                print(f"  [emb] pattern {p}: {i + len(idx)}/{len(rows)} "
                      f"({ntok} tokens)", flush=True)
      except Exception as e:                          # noqa: BLE001
        failed_groups[p] = (len(rows), f"{type(e).__name__}: {str(e)[:200]}")
        print(f"  [emb] !! pattern {p} FAILED after {len(rows)} stars — "
              f"{type(e).__name__}: {str(e)[:200]}", flush=True)

    if args.pool == "ragged":
        tok_f.close()
        # A star whose group failed keeps start -1 / length 0 (= no AION).
        for p_, (cnt, _) in failed_groups.items():
            start[groups[p_]], length[groups[p_]] = -1, 0
        embedded = length > 0
        dim = next(iter(out_dim))
        assert n_written * dim * 2 == tok_tmp.stat().st_size, "token file size mismatch"
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp, star_ids=star_ids, start=start, length=length,
                 block=np.concatenate(blocks_all) if blocks_all else np.zeros(0, np.uint8),
                 block_names=np.array(BLOCKS), has_aion=embedded, has_gaia=has_gaia,
                 has_ls=has_ls, has_img=has_img, has_desi=has_desi, has_sdss=has_sdss,
                 pool=args.pool, model=args.model, dim=dim, n_total=n_written,
                 n_tokens=sorted(ntok_seen))
        os.replace(tok_tmp, tok_path)
        os.replace(tmp, out)
        print(f"\n[out] {out} + {tok_path} ({tok_path.stat().st_size / 1e9:.2f} GB)")
        print(f"  embedded {embedded.sum()}/{N}, dim={dim}, {n_written} tokens, "
              f"token counts {sorted(ntok_seen)}")
        if failed_groups:
            print(f"  🚩 FAILED patterns (stars left without tokens): {failed_groups}")
        return

    if len(out_dim) != 1:
        raise SystemExit(f"[fatal] inconsistent embedding dims {list(out_dim)}")
    dim = next(iter(out_dim))
    full = np.full((N, dim), np.nan, np.float32)
    for r, v in store.items():
        full[r] = v
    embedded = np.zeros(N, bool)
    embedded[list(store)] = True

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 🚩 ATOMIC. A local run and a resumed sbatch can both decide this file is
    # missing and write it at once; two concurrent np.savez_compressed calls to
    # one path yield a TRUNCATED archive that only fails when something later
    # tries to read it. Temp + os.replace means the loser overwrites cleanly.
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, star_ids=star_ids, aion_emb=full,
                        has_aion=embedded, has_gaia=has_gaia, has_ls=has_ls,
                        has_img=has_img, has_desi=has_desi, has_sdss=has_sdss,
                        pool=args.pool, model=args.model, dim=dim,
                        n_tokens=sorted(ntok_seen))
    os.replace(tmp, out)
    print(f"\n[out] {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"  embedded {embedded.sum()}/{N}, dim={dim}, pool={args.pool}, "
          f"token counts {sorted(ntok_seen)}")
    print(f"  coverage: ls {has_ls.sum()}  img {has_img.sum()}  "
          f"desi {has_desi.sum()}  sdss {has_sdss.sum()}")
    if failed_groups:
        n = sum(v[0] for v in failed_groups.values())
        print(f"  🚩 {len(failed_groups)} coverage pattern(s) FAILED, "
              f"{n} stars left NaN:")
        for p, (cnt, err) in failed_groups.items():
            print(f"       pattern {p}: {cnt} stars — {err}")
    print("  🚩 rows without AION are NaN. FAME must be scored on the SAME "
          "subset or the comparison is not paired.")


if __name__ == "__main__":
    main()
