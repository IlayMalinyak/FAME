#!/usr/bin/env python3
"""Dump frozen per-modality z_i over the PROBE star set.

WHY THIS EXISTS. `probe_lsmooth_learning_curve.py` draws its `zi_pca` baseline
from per-task caches:

    RAW_CACHE = {"age": "age_raw_tokens_tars.npz",
                 "activity": "activity_raw_tokens.npz",
                 "vsini": "vsini_raw_tokens.npz"}

Those were dumped for the fine-tune tasks, so the Teff / log g / [Fe/H] / plx /
RUWE panels simply have NO z_i curve -- not a plotting choice, a missing file.
Merging the existing caches does not fix it: their UNION covers only 66% of the
144,974 probe stars (largest single cache, age_tars, covers 38%), and they were
built on different star universes, so stitching them would silently mix
provenance.

WHAT IT COSTS. Nothing on the GPU. `MultimodalRecordDataset(mode="aligned")`
reads PRECOMPUTED encoder caches -- `record["modalities"][mod]` IS z_i, the same
vector the alignment module consumes. This is cache I/O, not an encoder forward.

SCHEMA -- byte-compatible with the existing *_raw_tokens.npz so the probe's
`build_baselines` reads it unchanged: `star_ids`, `mods`, `mod_dims`, `aux`,
and per modality `z__<mod>` + `mask__<mod>`.

⚠️ ABSENT MODALITIES ARE ZERO-FILLED and flagged in `mask__<mod>`. The probe
concatenates the mask bits into the feature block on purpose -- presence is
information the aligned model also had, so withholding it would handicap the
baseline rather than make it fair.

    python analysis/dump_probe_zi_tokens.py            # -> probe_raw_tokens.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:          # runnable as a plain script, not just -m
    sys.path.insert(0, str(REPO))
STEM = "align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60"
from util.paths import FAME_OUT  # noqa: E402
RUN = Path(FAME_OUT) / "multimodal_alignment" / "logs" / f"{STEM}_s1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(RUN))
    ap.add_argument("--features", default=None,
                    help="features_test.npz whose star_ids define the probe set")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fallback-root", default="")
    args = ap.parse_args()

    run = Path(args.run_dir)
    feats = Path(args.features) if args.features else run / "features" / "features_test.npz"
    out = Path(args.out) if args.out else run / "probe_raw_tokens.npz"

    from multimodal_alignment.dataset import (MODALITY_NAMES,
                                              MultimodalRecordDataset)
    from multimodal_alignment.evaluation.fine_tune.datasets import (
        load_gaia_aux, load_kinematics_aux)

    want = np.asarray(np.load(feats, allow_pickle=True)["star_ids"], dtype=np.int64)
    print(f"[1/4] probe stars: {len(want):,}")

    cfg = json.load(open(run / "config.json"))
    ds = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
        fallback_root=args.fallback_root or cfg.get("fallback_root", ""))

    dims = ds.modality_dims
    mods = [m for m in MODALITY_NAMES if m in dims]
    print(f"[2/4] modalities: {[(m, dims[m]) for m in mods]}")

    # Index the dataset's own anchor list so we take the SAME cache rows the
    # encoder saw, rather than re-deriving membership from the master.
    pos = pd.Series(np.arange(len(ds.kids)),
                    index=np.asarray(ds.kids, dtype=np.int64))
    pos = pos[~pos.index.duplicated(keep="first")]
    row = pd.Series(want).map(pos)
    have = row.notna().to_numpy()
    if have.mean() < 0.99:
        # Not fatal, but it means the probe scores stars the dataset cannot
        # serve -- worth knowing before the curve is drawn.
        print(f"[warn] dataset serves only {have.sum():,}/{len(want):,} "
              f"({100*have.mean():.2f}%) of the probe stars")
    idx = row.fillna(0).astype(int).to_numpy()

    Z = {m: np.zeros((len(want), dims[m]), dtype=np.float32) for m in mods}
    M = {m: np.zeros(len(want), dtype=np.float32) for m in mods}
    # 🔑 Take aux from the RECORD, not by re-running load_gaia_aux +
    # load_kinematics_aux and concatenating. Those two returned 12 columns
    # against the 13 the existing *_raw_tokens.npz carry, which would have made
    # the new panels' zi_pca block one column narrower than the old ones'. The
    # record's `aux` is the 13-d vector the encoder actually consumed, already
    # normalized by aux_stats.npz.
    AUX = None

    t0 = time.time()
    for i, (j, ok) in enumerate(zip(idx, have)):
        if not ok:
            continue
        rec = ds[int(j)]
        for k, m in enumerate(mods):
            v = rec["modalities"].get(m)
            if v is not None:
                Z[m][i] = v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                M[m][i] = 1.0
        a = rec.get("aux")
        if a is not None:
            a = a.numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
            if AUX is None:
                AUX = np.zeros((len(want), a.shape[0]), dtype=np.float32)
            AUX[i] = a
        if i % 10000 == 0:
            el = time.time() - t0
            print(f"[3/4] {i:,}/{len(want):,}  {el:.0f}s "
                  f"(eta {el/max(i,1)*(len(want)-i):.0f}s)", flush=True)

    for m in mods:
        print(f"      {m:10s} present={M[m].mean()*100:5.1f}%  "
              f"std={Z[m][M[m]>0].std() if M[m].any() else 0:.4f}")

    if AUX is None:                      # aux_enabled=False on this run
        gx = load_gaia_aux(want, cfg["master_path"])
        kx = load_kinematics_aux(want)
        AUX = np.concatenate([np.asarray(gx["X"], np.float32),
                              np.asarray(kx["X"], np.float32)], axis=1)
        print(f"[aux] record carried none; rebuilt from loaders -> {AUX.shape[1]}d")
    aux = AUX
    print(f"[aux] {aux.shape[1]}d  (existing *_raw_tokens.npz carry 13)")

    blob = {"star_ids": want, "mods": np.array(mods),
            "mod_dims": np.array([dims[m] for m in mods]), "aux": aux}
    for m in mods:
        blob[f"z__{m}"] = Z[m]
        blob[f"mask__{m}"] = M[m]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **blob)
    total = sum(dims[m] for m in mods) + aux.shape[1] + len(mods)
    print(f"[4/4] wrote {out}  stars={len(want):,}  "
          f"z_i block = {total}d  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
