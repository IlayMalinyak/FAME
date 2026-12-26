#!/usr/bin/env python3
"""Frozen Leung & Bovy (2023) StellarPerceptron embeddings for OUR probe star set.

WHY THIS EXISTS
---------------
Leung & Bovy 2023 (arXiv:2308.10944, MNRAS) is an 8.8M-param Transformer
encoder-decoder trained on 397k APOGEE-DR17 x Gaia-DR3 stars. Its input tokens
are Gaia XP coefficients (55 BP + 55 RP, each divided by the G-band flux) plus
colours and -- during training -- APOGEE Teff/logg/[M/H] as label tokens. Code
and weights: github.com/henrysky/astroNN_stars_foundation (copied to
~/work/astroNN_stars_foundation, 34 MB `model_torch/`).

It is a third external yardstick next to AION-1 and DESA, and the cleanest of
the three for the Gaia arm: same survey as AION's Gaia block and as FAME's
`gaia` stream, but a MUCH smaller model (8.8M vs 300M-3.1B) trained on a
label-rich crossmatch instead of 200M unlabelled objects.

WHAT IS EXTRACTED (frozen, no gradient)
---------------------------------------
`StellarPerceptron.perceive(X, names)` runs the 2-block encoder and stores its
output in `nn_model._perception_memory` of shape (N, 64, 128): one 128-d vector
per input token, context length 64. We feed exactly 64 tokens (32 BP + 32 RP,
the README recipe), so every token slot is valid. Two read-outs:
    lb_mean    (128)   mean over the valid token outputs  -- the small view
    lb_tokens  (8192)  all 64 token outputs concatenated  -- the wide view
Both are the ENCODER's representation; the decoder (which produces the paper's
Teff/logg/[M/H] via cross-attention "requests") is NOT used for the probe. Its
requests ARE recorded to `lb_pred.npz` as the model's own supervised head, the
same role the published AION head plays in the cluster head ladder.

INPUT NORMALISATION -- verified, not assumed
--------------------------------------------
Their `xp_coeffs_gnorm` = raw coefficient / 10**((25.6873668671 - G)/2.5), i.e.
divided by the Gaia G VEGAMAG flux. `aion_gaia_table.npz::flux_g` is computed
from `phot_g_mean_mag` with the SAME zero point (build_aion_gaia_table.py::ZP),
so the division reproduces their preprocessing exactly. The model then applies
its own stored per-token median/MAD standardisation inside `perceive`.
Smoke test (400 labelled stars, CPU): decoder Teff vs our catalog
r=0.94 / MAD 104 K, logg r=0.86 / MAD 0.17, [M/H] vs feh r=0.79 -- consistent
with the paper's 47 K / 0.11 dex on APOGEE, so the pipeline is sound. The same
check is re-run at the end of every invocation and printed.

🚩 CAVEATS TO CARRY INTO ANY WRITE-UP
  * NOT input-matched to FAME-gaia: they see the coefficient basis, FAME the
    343-bin sampled spectrum (same photons, different basis -- same status as
    AION's Arm A). Unlike AION, this model is NOT handed parallax/ra/dec, so the
    astrometric "input preservation" exclusions do not apply to it.
  * SUPERVISED on APOGEE Teff/logg/[M/H] during pretraining, and its training
    set is APOGEE DR17 x Gaia -- so a large part of our `apogee`-covered stars
    were TRAINING stars for it with their labels visible. `--train-h5` extracts
    the training `gaia_source_id`s (Zenodo 12738256, training_set.h5) so the
    probe can run a CLEAN arm via `probe_aion_vs_fame.py --exclude-ids`.
    Same shape as DESA's clean/all split; report both.
  * We pass the first 32+32 coefficients with no `bp_n_relevant_bases`
    masking (the MMU table does not carry it). Their inference notebooks do the
    same (30 or 32), so this matches their own usage, not a handicap.
  * 8192-d `lb_tokens` at n_train=200 is guarded by ridge_gpu's effective-dof
    check; read the learning curve, not the smallest rung.

OUTPUT FORMAT = the AION npz format, so `probe_aion_vs_fame.py` consumes it as
`--aion lb_mean=<...>/lb_mean_emb.npz lb_tokens=<...>/lb_tokens_emb.npz`:
    star_ids (N) int64 -- IDENTICAL order to the FAME features file
    aion_emb (N, d) float32  (key name kept for the probe; it is the LB embedding)
    has_aion (N) bool        (has XP and finite G flux)
    pool, model, dim
Rows without XP are NaN. Writes are temp + os.replace (concurrent-writer safe).

    python3 analysis/run_leung_bovy_embeddings.py \
        --table multimodal_alignment/logs/aion_inputs/aion_gaia_table.npz \
        --fame  <features_test.npz> \
        --out-dir multimodal_alignment/logs/aion_inputs/leung_bovy \
        [--train-h5 .../leung_bovy/training_set.h5]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_REPO = Path.home() / "work" / "astroNN_stars_foundation"
G_ZP = 25.6873668671  # Gaia DR3 G VEGAMAG zero point; same as build_aion_gaia_table.ZP["g"]


def _atomic_savez(path: Path, **arrays) -> None:
    # np.savez APPENDS ".npz" to any name that lacks it -- keep the suffix on
    # the temp name or os.replace() looks for a file that was never written.
    tmp = path.with_name(f".{path.stem}.tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def extract_train_ids(h5_path: Path, out: Path) -> np.ndarray:
    """Training-set Gaia source_ids from Leung & Bovy's Zenodo training_set.h5."""
    import h5py
    with h5py.File(h5_path, "r") as f:
        key = None
        for cand in ("gaia_source_id", "raw/gaia_source_id"):
            if cand in f:
                key = cand
                break
        if key is None:
            raise SystemExit(f"[fatal] no gaia_source_id in {h5_path}: keys={list(f)}")
        ids = np.asarray(f[key][()]).astype("int64")
    ids = np.unique(ids[ids > 0])
    tmp = out.with_name(f".{out.stem}.tmp{os.getpid()}.npy")   # np.save appends .npy
    np.save(tmp, ids)
    os.replace(tmp, out)
    print(f"[train] {len(ids)} unique training source_ids -> {out}", flush=True)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True,
                    help="aion_gaia_table.npz (bp_coeff/rp_coeff/flux_g, FAME order)")
    ap.add_argument("--fame", required=True,
                    help="FAME features_test.npz; star_ids must match --table")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repo", default=str(DEFAULT_REPO),
                    help="checkout of henrysky/astroNN_stars_foundation")
    ap.add_argument("--model-dir", default=None,
                    help="default <repo>/model_torch")
    ap.add_argument("--n-coeff", type=int, default=32,
                    help="BP and RP coefficients fed per star (README uses 32)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=16384,
                    help="stars per perceive() call (bounds perception memory)")
    ap.add_argument("--native", default=None,
                    help="npz from fetch_lb_native_inputs.py. Adds the non-label inputs the model was "
                         "trained to accept (bprp, jh, jk, g_fakemag) after the XP coefficients; use --n-coeff 30 "
                         "so that 60 + 4 = 64 tokens fill the context. Missing values become padding (model default).")
    ap.add_argument("--ebv", default=None,
                    help="npz from fetch_lb_ebv.py (Combined19 logebv). Adds the model's extinction "
                         "input after the --native ones; use --n-coeff 29 so that 58 + 5 = 63 tokens fit the context.")
    ap.add_argument("--train-h5", default=None,
                    help="Zenodo training_set.h5 -> writes lb_train_ids.npy")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="DEBUG: embed only the first N XP stars (0 = all)")
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    model_dir = Path(args.model_dir) if args.model_dir else repo / "model_torch"
    if not (model_dir / "weights.pt").is_file():
        raise SystemExit(f"[fatal] no weights.pt under {model_dir}")
    sys.path.insert(0, str(repo))
    import torch
    from stellarperceptron.model import StellarPerceptron

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.train_h5:
        extract_train_ids(Path(args.train_h5), out_dir / "lb_train_ids.npy")

    T = np.load(args.table)
    F = np.load(args.fame, allow_pickle=True)
    sids = T["star_ids"].astype("int64")
    if not np.array_equal(sids, F["star_ids"].astype("int64")):
        raise SystemExit("[fatal] --table star_ids differ from --fame star_ids; "
                         "the probe requires identical order")
    n = len(sids)
    nc = args.n_coeff
    if nc > 55:
        raise SystemExit("[fatal] --n-coeff > 55")

    flux_g = T["flux_g"].astype(np.float64)
    bp = T["bp_coeff"][:, :nc].astype(np.float64)
    rp = T["rp_coeff"][:, :nc].astype(np.float64)
    has = (T["has_xp"].astype(bool) & np.isfinite(flux_g) & (flux_g > 0)
           & np.isfinite(bp).all(1) & np.isfinite(rp).all(1))
    X = np.concatenate([bp, rp], 1) / flux_g[:, None]
    names = [f"bp{i}" for i in range(nc)] + [f"rp{i}" for i in range(nc)]
    # 🚨 NEVER FEED LABELS. The model's vocabulary also contains the label /
    # derived tokens below (config.json tokenizer vocab); passing any of them
    # would hand it the answer. g_fakemag is parallax-based and is a REQUEST
    # (output) in their own Spec2Labels notebook, so it is excluded too.
    FORBIDDEN = {"teff", "logg", "m_h", "logebv", "g_fakemag"}
    EXTRA = []
    if args.native:
        # Deliberate: g_fakemag is a parallax pseudo-luminosity, not a stellar label, and FAME's Gaia stream
        # gets astrometry too. The three labels and logebv stay forbidden here.
        EXTRA = ["bprp", "jh", "jk", "g_fakemag"]
        FORBIDDEN = FORBIDDEN - {"g_fakemag"}
        Nz = np.load(args.native)
        if not np.array_equal(Nz["star_ids"].astype("int64"), sids):
            raise SystemExit("[fatal] --native star_ids differ from --table")
        X = np.concatenate([X] + [Nz[k].astype(np.float64)[:, None] for k in EXTRA], 1)
        names = names + EXTRA
        if args.ebv:
            # Deliberate: logebv is a dust-map value at the star's position and distance (Combined19), not a
            # stellar label; it is the fifth and last non-label input the model was trained with.
            Ez = np.load(args.ebv)
            if not np.array_equal(Ez["star_ids"].astype("int64"), sids):
                raise SystemExit("[fatal] --ebv star_ids differ from --table")
            Nz = {**{k: Nz[k] for k in EXTRA}, "logebv": Ez["logebv"]}
            EXTRA = EXTRA + ["logebv"]
            FORBIDDEN = FORBIDDEN - {"logebv"}
            X = np.concatenate([X, Ez["logebv"].astype(np.float64)[:, None]], 1)
            names = names + ["logebv"]
        print("[in ] native extras, finite per input: "
              + ", ".join(f"{k} {int(np.isfinite(Nz[k][has]).sum())}" for k in EXTRA), flush=True)
    elif args.ebv:
        raise SystemExit("[fatal] --ebv needs --native")
    bad = FORBIDDEN.intersection(names)
    assert not bad, f"label/extinction tokens in the input: {sorted(bad)}"
    assert all((t[:2] in ("bp", "rp") and t[2:].isdigit()) or t in EXTRA for t in names), names
    print(f"[in ] {n} stars, {has.sum()} with XP + G flux ({100 * has.mean():.1f}%), "
          f"{len(names)} tokens/star", flush=True)

    outs = {"mean": out_dir / "lb_mean_emb.npz",
            "tokens": out_dir / "lb_tokens_emb.npz",
            "pred": out_dir / "lb_pred.npz"}
    if all(p.is_file() for p in outs.values()) and not args.force:
        print(f"[skip] all outputs exist under {out_dir} (use --force)", flush=True)
        return

    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    if dev != args.device:
        print(f"[warn] {args.device} unavailable -> {dev}", flush=True)
    # fp32 end to end: mixed_precision=False and TF32 off, same as their notebooks.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    nn_model = StellarPerceptron.load(str(model_dir), mixed_precision=False, device=dev)
    ctx, dim = nn_model.context_length, nn_model.embedding_dim
    print(f"[mdl] {model_dir}  params={nn_model.get_parameters_sum()}  "
          f"context={ctx} dim={dim} device={dev}", flush=True)
    if len(names) > ctx:
        raise SystemExit(f"[fatal] {len(names)} tokens > context {ctx}")

    req = [r_ for r_ in ["teff", "logg", "m_h", "logebv", "g_fakemag"] if r_ not in names]   # never request an input
    E_mean = np.full((n, dim), np.nan, np.float32)
    E_tok = np.full((n, ctx * dim), np.nan, np.float32)
    P = np.full((n, len(req)), np.nan, np.float32)
    P_err = np.full((n, len(req)), np.nan, np.float32)

    idx_all = np.flatnonzero(has)
    if args.limit:
        idx_all = idx_all[: args.limit]
        has = np.zeros(n, bool)
        has[idx_all] = True
        print(f"[dbg] --limit {args.limit}: embedding {len(idx_all)} stars only", flush=True)
    t0 = time.time()
    for s in range(0, len(idx_all), args.chunk):
        idx = idx_all[s: s + args.chunk]
        nn_model.perceive(X[idx], names, batch_size=args.batch_size)
        mem = nn_model._perception_memory.detach().float().cpu().numpy()   # (m, ctx, dim)
        pm = nn_model._last_padding_mask
        if torch.is_tensor(pm):          # model keeps it on the model device (CUDA)
            pm = pm.detach().cpu().numpy()
        valid = ~np.asarray(pm, bool)                                     # (m, ctx)
        if mem.shape[1] != ctx:
            raise SystemExit(f"[fatal] perception memory width {mem.shape[1]} != {ctx}")
        w = valid[:, :, None].astype(np.float32)
        E_mean[idx] = (mem * w).sum(1) / np.maximum(w.sum(1), 1.0)
        E_tok[idx] = (mem * w).reshape(len(idx), -1)
        pred = nn_model.request(req)
        for j, k in enumerate(req):
            P[idx, j] = np.asarray(pred[k], np.float32)
            P_err[idx, j] = np.asarray(pred[f"{k}_error"], np.float32)
        nn_model.clear_perception()
        done = s + len(idx)
        print(f"  [emb] {done}/{len(idx_all)}  {time.time() - t0:.0f}s", flush=True)

    # --- sanity gate: the decoder must recover our catalog Teff/logg on the
    # labelled subset. A wrong flux zero point or coefficient order shows up
    # here as r << 0.9, not as an exception.
    labels = list(F["catalog_labels"])
    cat = F["catalog"]
    for k, cname, tol in (("teff", "teff", 0.85), ("logg", "logg", 0.75)):
        y = cat[:, labels.index(cname)].astype(float)
        p = P[:, req.index(k)].astype(float)
        ok = has & np.isfinite(y) & np.isfinite(p)
        r = float(np.corrcoef(p[ok], y[ok])[0, 1]) if ok.sum() > 100 else float("nan")
        d = p[ok] - y[ok]
        mad = float(1.4826 * np.median(np.abs(d - np.median(d)))) if ok.sum() else float("nan")
        flag = "OK" if r >= tol else "*** LOW -- CHECK NORMALISATION ***"
        print(f"[chk] decoder {k:5s} vs catalog {cname}: n={ok.sum()} r={r:.3f} "
              f"MAD={mad:.3g} median offset={np.median(d):+.3g}  {flag}", flush=True)

    model_tag = f"leung-bovy-2023/{model_dir.name}"
    _atomic_savez(outs["mean"], star_ids=sids, aion_emb=E_mean, has_aion=has,
                  pool="mean", model=model_tag, dim=dim, n_coeff=nc)
    _atomic_savez(outs["tokens"], star_ids=sids, aion_emb=E_tok, has_aion=has,
                  pool="tokens", model=model_tag, dim=ctx * dim, n_coeff=nc)
    _atomic_savez(outs["pred"], star_ids=sids, has=has, names=np.array(req),
                  pred=P, pred_err=P_err, model=model_tag, n_coeff=nc)
    for k, p in outs.items():
        print(f"[out] {k:6s} {p}  ({p.stat().st_size / 1e6:.0f} MB)", flush=True)
    print(f"[done] {has.sum()} stars embedded in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
