"""Build the (x, c) dataset for the cross-modal spectral flow-matching experiment.

Generalizes over the target survey (`--target apogee|galah`). Supersedes
build_apogee_flow_data.py, which was apogee-only.

x = the TARGET modality: continuum-normalized, REST-FRAME flux + per-pixel error + a
    per-star validity mask.
c = the CONDITION: what the OTHER five modalities know about this star, computed by re-running
    the frozen backbone with the TARGET slot MASKED.

WHY NOT the encoder's input space: `_{apogee,galah}_transforms` z-score each chip section, which
destroys the physical flux scale. Line depths and equivalent widths are only meaningful in
continuum-normalized units, and the whole experiment turns on measuring line depths.

WHY the error array: the model's per-pixel spread sigma_model(lambda) is only interpretable
against the observational floor. Irreducible information = sigma_model^2 - sigma_obs^2.

LEAKAGE: the backbone is CROSS-ATTENTIVE. Masking apogee moves
shared[lamost] by 43% relative (cos 0.857) and shared[gaia] to cos 0.508. So the cached
shared__*/residual__* in features_all.npz DO carry the target and must never be the condition.
We recompute with the target slot zeroed AND its mask cleared -- leak-free by construction.

PER-SURVEY FACTS (all verified against the data, not assumed):
  apogee -- aspcapStar flux is ALREADY ASPCAP pseudo-continuum-normalized (median 1.010) and
    rest-framed on a FIXED 8575-px grid, with a per-pixel `error`. Nothing to do. healpix
    nside=16, flat [n_star, npix] arrays keyed by `designation`.
  galah -- per-star HDF5 groups (`sob` flux, `uob` uncertainty, `mob` mask, `smod` best-fit
    synthetic model, `wave`). `sob` IS continuum-normalized (median ~0.96). The `wave` grid is
    already REST-FRAME but differs per star: corr(wave[0], rv_comp_1) = -0.77 with slope
    -0.0150 A/(km/s) vs the +0.0157 expected for an observed-frame grid -- the negative sign of
    matching magnitude means the pipeline de-shifted it. So we only RESAMPLE onto a common
    log-lambda grid; no RV lookup. Some stars have a dead CCD (6896 px instead of ~15088) --
    that goes into `valid`, never zero-filled silently. healpix nside=8.

  python -m multimodal_alignment.generative.build_flow_data --target apogee
  python -m multimodal_alignment.generative.build_flow_data --target galah
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from util.paths import FAME_DATA, FAME_OUT, REPO

MULTIDESA = Path(REPO)
WORK = Path(FAME_DATA)
# Encoder whose latents condition the flow. Override with FLOW_RUN_DIR (absolute path)
# to retarget the whole flow chain -- build_flow_cond and flow_line_eval import this.
RUN = Path(os.environ.get(
    "FLOW_RUN_DIR",
    Path(FAME_OUT) / "multimodal_alignment/logs/align_astro_perceiver_total"))
RAW_TOKENS = RUN / "abundance_raw_tokens.npz"
MASTER = WORK / "multimodal/multimodal_df_min2.parquet"
SEED = 42

# GALAH is FOUR disjoint CCD bands, not a contiguous spectrum. A single 4715-7885 A grid would
# put 73% of its pixels in the inter-CCD gaps, where np.interp silently draws straight lines --
# ~11k fabricated pixels per star. Grid each band separately and concatenate. Edges are the
# conservative intersection over stars (min-start / max-end), measured from the data.
GALAH_BANDS = [(4714.6, 4900.8), (5650.6, 5871.8), (6478.1, 6733.7), (7681.7, 7884.2)]
GALAH_NPIX = 15000
_w = np.array([hi - lo for lo, hi in GALAH_BANDS], float)
_n = np.maximum(1, np.round(GALAH_NPIX * _w / _w.sum()).astype(int))
_n[-1] += GALAH_NPIX - _n.sum()                       # force the total to divide the patch size
GALAH_GRID = np.concatenate([np.exp(np.linspace(np.log(lo), np.log(hi), k))
                             for (lo, hi), k in zip(GALAH_BANDS, _n)]).astype(np.float64)
assert len(GALAH_GRID) == GALAH_NPIX

TARGETS = {
    "apogee": dict(
        npix=8575, nside=16, layout="flat", master_id="apogee_id",
        h5dir=WORK / "apogee/hdf5_data", fname="healpix_{h}.h5",
        keys=dict(flux="flux", err="error"), grid=None,
    ),
    "galah": dict(
        npix=GALAH_NPIX, nside=8, layout="group", master_id="galah_sobject_id",
        h5dir=WORK / "galah/data/hdf5", fname="galah_dr4_healpix_{h}.h5",
        keys=dict(flux="sob", err="uob", mask="mob", wave="wave", model="smod"),
        grid=GALAH_GRID,
    ),
}


def healpix_index(ra, dec, nside):
    """Must match dataset.py:get_healpix_index (ring order) or we open the wrong file.
    NOTE nside differs per survey: apogee 16, galah 8."""
    from astropy_healpix import HEALPix
    import astropy.units as u
    hp = HEALPix(nside=nside)
    return hp.lonlat_to_healpix(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)


def load_condition(target, device):
    import sys
    for p in (str(MULTIDESA),):
        if p not in sys.path:
            sys.path.insert(0, p)
    from multimodal_alignment.evaluation.evaluate_alignment import _build_module_from_checkpoint

    raw = np.load(RAW_TOKENS, allow_pickle=True)
    mods = [str(m) for m in raw["mods"]]
    dims = {m: int(d) for m, d in zip(mods, raw["mod_dims"])}
    ckpt = torch.load(RUN / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dims, device, attach_v1_backbone_shim=True).eval()

    sid = raw["star_ids"].astype(np.int64)
    masks = {m: raw[f"mask__{m}"].astype(bool) for m in mods}
    keep = masks[target] & np.stack([masks[m] for m in mods if m != target], 1).any(1)
    idx = np.where(keep)[0]
    print(f"[cond] {len(idx):,} stars with {target} + >=1 other modality")

    aux_all = np.asarray(raw["aux"], np.float32)
    others = [m for m in mods if m != target]
    C, B = [], 4096
    with torch.no_grad():
        for s in range(0, len(idx), B):
            j = idx[s:s + B]
            lat, msk = {}, {}
            for m in mods:
                z = torch.tensor(raw[f"z__{m}"][j], dtype=torch.float32, device=device)
                mk = torch.tensor(masks[m][j], device=device)
                if m == target:                                   # <-- THE leak-free step
                    z, mk = torch.zeros_like(z), torch.zeros_like(mk)
                lat[m], msk[m] = z, mk
            out = module(lat, msk, torch.tensor(aux_all[j], device=device))
            w = torch.stack([msk[m].float() for m in others], 1)
            den = w.sum(1, keepdim=True).clamp(min=1.0)
            sh = (torch.stack([out.shared_tokens[m] for m in others], 1) * w[..., None]).sum(1) / den
            rs = (torch.stack([out.residual_tokens[m] for m in others], 1) * w[..., None]).sum(1) / den
            C.append(torch.cat([sh, rs], 1).float().cpu().numpy())
    C = np.concatenate(C)
    P = np.stack([masks[m][idx] for m in others], 1).astype(np.float32)
    print(f"[cond] pooled {C.shape}, presence {P.shape} (order: {others})")
    return sid[idx], C, P


def _clean(x, e, v):
    """Bad pixels carry huge/non-finite error; in float16 they overflow to inf and would poison
    any accidental unmasked reduction. Park them at the continuum. `valid` is the only truth."""
    x = np.where(v, np.clip(x, -10.0, 10.0), 1.0)
    e = np.where(v, np.clip(e, 0.0, 10.0), 1.0)
    return x.astype(np.float32), e.astype(np.float32)


def read_flat(f, spec, ids, rows, out):
    desig = [d.decode() if isinstance(d, bytes) else str(d) for d in f["designation"][:]]
    imap = {}
    for i, d in enumerate(desig):
        imap[d] = i
        if d.startswith("aspcapStar-dr17-") and d.endswith(".fits"):
            imap[d[len("aspcapStar-dr17-"):-len(".fits")]] = i
    fl, er = f[spec["keys"]["flux"]], f[spec["keys"]["err"]]
    for r in rows:
        i = imap.get(ids[r])
        if i is None:
            continue
        x, e = fl[i].astype(np.float32), er[i].astype(np.float32)
        v = np.isfinite(x) & np.isfinite(e) & (x != 0) & (e > 0) & (e < 0.5)
        if v.mean() < 0.5:
            continue
        x, e = _clean(x, e, v)
        out["flux"][r], out["err"][r], out["valid"][r], out["got"][r] = x, e, v, True


def read_group(f, spec, ids, rows, out):
    """GALAH: per-star groups on a per-star rest-frame grid -> resample to the common grid.
    A dead CCD shows up as a short/absent wavelength span and lands in `valid` as False."""
    k = spec["keys"]
    grid = spec["grid"]
    for r in rows:
        g = f.get(ids[r])
        if g is None:
            continue
        w = np.asarray(g[k["wave"]], np.float64)
        x = np.asarray(g[k["flux"]], np.float32)
        e = np.asarray(g[k["err"]], np.float32)
        m = np.asarray(g[k["mask"]], bool)
        good = np.isfinite(w) & np.isfinite(x) & np.isfinite(e) & (e > 0) & m
        if good.sum() < 1000:
            continue
        w, x, e = w[good], x[good], e[good]
        o = np.argsort(w); w, x, e = w[o], x[o], e[o]
        xi = np.interp(grid, w, x, left=np.nan, right=np.nan)
        ei = np.interp(grid, w, e, left=np.nan, right=np.nan)
        # A grid point is only real if an actual sample sits next to it. np.interp happily
        # bridges the inter-CCD gaps and the dead-CCD span with a straight line, which would
        # feed the flow ~5000 fabricated pixels. Distance to the nearest true sample kills both.
        j = np.clip(np.searchsorted(w, grid), 1, len(w) - 1)
        d_near = np.minimum(np.abs(grid - w[j - 1]), np.abs(w[j] - grid))
        cov = (grid >= w[0]) & (grid <= w[-1]) & (d_near < 1.0)     # 1 A >> the ~0.05 A sampling
        v = cov & np.isfinite(xi) & np.isfinite(ei) & (ei > 0) & (ei < 0.5) & (xi != 0)
        if v.mean() < 0.3:
            continue
        xi, ei = _clean(np.nan_to_num(xi, nan=1.0), np.nan_to_num(ei, nan=1.0), v)
        out["flux"][r], out["err"][r], out["valid"][r], out["got"][r] = xi, ei, v, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="apogee", choices=list(TARGETS))
    ap.add_argument("--n-max", type=int, default=0, help="0 = all")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    spec = TARGETS[a.target]
    out_dir = a.out_dir or RUN / f"flow_{a.target}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NPIX = spec["npix"]

    star_ids, C, P = load_condition(a.target, dev)

    mid = spec["master_id"]
    md = pd.read_parquet(MASTER, columns=["gaia_source_id", mid, "ra", "dec"])
    md = md[md[mid].notna() & md["gaia_source_id"].notna()].drop_duplicates("gaia_source_id")
    md["gaia_source_id"] = md["gaia_source_id"].astype("int64")
    pos = {int(g): i for i, g in enumerate(md["gaia_source_id"].to_numpy())}
    take = np.array([pos.get(int(g), -1) for g in star_ids])
    ok = take >= 0
    print(f"[join] {ok.sum():,}/{len(star_ids):,} matched to a {mid} (exact-int join)")
    star_ids, C, P, take = star_ids[ok], C[ok], P[ok], take[ok]
    sub = md.iloc[take].reset_index(drop=True)
    sid_str = sub[mid].astype(str).str.replace(r"^b'(.*)'$", r"\1", regex=True)
    if a.target == "galah":                          # sobject_id is numeric -> group name
        sid_str = sid_str.str.replace(r"\.0$", "", regex=True)
    ids = sid_str.to_numpy()
    hp = healpix_index(sub["ra"].to_numpy(), sub["dec"].to_numpy(), spec["nside"])

    if a.n_max and len(star_ids) > a.n_max:
        r = np.random.default_rng(SEED).choice(len(star_ids), a.n_max, replace=False)
        star_ids, C, P, ids, hp = star_ids[r], C[r], P[r], ids[r], hp[r]

    N = len(star_ids)
    mm = lambda n, dt: np.lib.format.open_memmap(out_dir / f"{n}.npy", "w+", dt, (N, NPIX))
    out = dict(flux=mm("flux", np.float16), err=mm("err", np.float16),
               valid=mm("valid", np.bool_), got=np.zeros(N, bool))

    reader = read_flat if spec["layout"] == "flat" else read_group
    order = np.argsort(hp)
    for h in np.unique(hp):
        p = spec["h5dir"] / spec["fname"].format(h=h)
        if not p.exists():
            continue
        rows = order[hp[order] == h]
        with h5py.File(p, "r") as f:
            reader(f, spec, ids, rows, out)

    got = out["got"]
    print(f"[data] read {got.sum():,}/{N:,} spectra")
    valid, err = out["valid"], out["err"]
    snr = np.array([1.0 / np.median(err[i][valid[i]]) if got[i] and valid[i].any() else np.nan
                    for i in range(N)], np.float32)

    keep = got & np.isfinite(snr)
    cond = np.concatenate([C, P, np.log10(np.clip(snr, 1, None))[:, None]], 1).astype(np.float32)
    np.save(out_dir / "cond.npy", cond[keep])
    for nm in ("flux", "err", "valid"):
        np.save(out_dir / f"{nm}_keep.npy", np.asarray(out[nm])[keep])
        os.remove(out_dir / f"{nm}.npy")
    if spec["grid"] is not None:
        np.save(out_dir / "wave.npy", spec["grid"])

    rng = np.random.default_rng(SEED)
    u = rng.permutation(int(keep.sum()))
    split = np.array(["train"] * len(u), object)
    split[u[: int(0.05 * len(u))]] = "test"
    split[u[int(0.05 * len(u)): int(0.10 * len(u))]] = "val"
    from util.sky_split import table_sides       # sky split when $FAME_SKY_SPLIT is set, so "test" = sky-test
    sides = table_sides(star_ids[keep], "align")  # buffer / mixed / not_in_table rows stay on disk and are used by nothing
    split = split if sides is None else sides
    pd.DataFrame(dict(gaia_source_id=star_ids[keep], snr=snr[keep], split=split)).to_parquet(
        out_dir / "meta.parquet", index=False)

    print(f"[data] kept {keep.sum():,}  npix {NPIX}  cond dim {cond.shape[1]}")
    print(f"[data] median SNR {np.nanmedian(snr[keep]):.0f}; "
          f"mean valid px {np.asarray(valid)[keep].mean():.3f}")
    print(f"artifacts -> {out_dir}")


if __name__ == "__main__":
    main()
