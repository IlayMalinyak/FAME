#!/usr/bin/env python3
"""Shared tokens of one alignment run under different input sets (inference only).

Stars = the run's test-fold feature file (minus the --exclude ids, if given).
Keys written (each [N, d_shared], zero where the modality is absent, see mask__<m>):
  joint__<m>       all present modalities + astrometry in one pass (how the paper's features are dumped)
  only_aux__<m>    only modality m + astrometry
  only_zero__<m>   only modality m, astrometry vector set to zero (= the mean star; token still attended)
  only_noaux__<m>  only modality m, astrometry token removed from the keys (Perceiver runs only)
  auxonly__<m>     no modality token, astrometry only, read by m's query (Perceiver runs only)
  res__<m>         residual token [N, d_res] of modality m (single-modality pass, astrometry as trained)
  res_zero__<m>    the same residual token with the astrometry vector set to zero
--raw-out also writes the frozen encoder features raw__<m> (float16, run-independent; scorecard.py reference).
A run without a latent backbone has one MLP head per modality (no Perceiver), so its only_* tokens equal its joint tokens by
construction; for it only joint__ (= only_aux__) and only_zero__ are written.

Usage: python evaluation/b_tokens.py --run <run dir name> --out <name>.npz [--raw-out raw_features_<name>.npz] [--exclude none]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from util.paths import FAME_OUT  # noqa: E402
from multimodal_alignment.dataset import MultimodalRecordDataset, collate_records, MODALITY_NAMES  # noqa: E402
from multimodal_alignment.evaluation.evaluate_alignment import _build_module_from_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ids-from", default="fame/features_permod/features_test.npz")
ap.add_argument("--exclude", default="none")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--raw-out", default="")
ap.add_argument("--checkpoint", default="best_checkpoint.pt")
a = ap.parse_args()
LOGS = Path(FAME_OUT) / "multimodal_alignment" / "logs"
rd = LOGS / a.run


cfg = json.load(open(rd / "config.json"))
ds = MultimodalRecordDataset(
    cache_root=cfg["cache_root"], master_path=cfg["master_path"], anchor=cfg.get("anchor", "gaia_source_id"),
    mode="aligned", modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
    aux_enabled=bool(cfg.get("aux_enabled", False)), aux_stats_path=cfg.get("aux_stats_path"), kinematics_path=cfg.get("kinematics_path"),
    abundance_labels_path=cfg.get("abundance_labels_path"), prot_labels_path=cfg.get("prot_labels_path"),
    prot_labels_col=cfg.get("prot_labels_col", "adopted_Prot"), prot_labels_ci_col=cfg.get("prot_labels_ci_col", "CI80_rel"),
    prot_labels_max_ci=cfg.get("prot_labels_max_ci", 0.4))
ids = np.load(LOGS / a.ids_from, allow_pickle=True)["star_ids"].astype(np.int64)
if a.exclude != "none":   # leak-free runs: the test fold is the sky test side, nothing to remove
    ids = ids[~np.isin(ids, np.load(a.exclude).astype(np.int64))]
if a.limit:
    ids = ids[:a.limit]
pos = {int(s): i for i, s in enumerate(ds.ids)}
loader = DataLoader(Subset(ds, [pos[int(s)] for s in ids]), batch_size=1024, shuffle=False, collate_fn=collate_records, num_workers=0)
dev = torch.device("cuda")
module = _build_module_from_checkpoint(torch.load(rd / a.checkpoint, map_location="cpu", weights_only=False), ds.modality_dims, dev).eval()
bb = module.latent_backbone
mods = [m for m in module.config.modality_dims if m != "astrometry"]  # astrometry is its own seat in aux_as_modality runs, never an input of m
buf, raw = {}, {}


def put(key, t):
    buf.setdefault(key, []).append(t.float().cpu().numpy())


with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    for b in loader:
        z = {m: b["modalities"][m].to(dev) for m in mods if b["modalities"][m] is not None}
        pm = {m: b["modality_mask"][:, MODALITY_NAMES.index(m)].to(dev) for m in mods}
        aux = b["aux"].to(dev)
        B = aux.shape[0]
        for m in mods:
            buf.setdefault(f"mask__{m}", []).append(pm[m].cpu().numpy().astype(bool))
            if m not in z:   # absent in the whole batch
                z[m] = torch.zeros(B, module.config.modality_dims[m], device=dev)
            if a.raw_out:
                raw.setdefault(f"raw__{m}", []).append((z[m] * pm[m].unsqueeze(-1)).float().cpu().numpy().astype(np.float16))
        w = {m: pm[m].unsqueeze(-1).float() for m in mods}
        if bb is None:   # vanilla: per-modality heads
            for key, ax in (("joint", aux), ("only_zero", torch.zeros_like(aux))):
                o = module(z, pm, aux=ax)
                for m in mods:
                    put(f"{key}__{m}", o.shared_tokens[m])
                    if key == "joint":
                        put(f"res__{m}", o.residual_tokens[m])
            continue
        s = bb(z, pm, aux=aux)[0]
        for m in mods:
            put(f"joint__{m}", s[m] * w[m])
        for m in mods:
            one = ({m: z[m]}, {m: pm[m]})
            sh, rs = bb(*one, aux=aux)
            put(f"only_aux__{m}", sh[m] * w[m])
            put(f"res__{m}", rs[m] * w[m])
            sh0, rs0 = bb(*one, aux=torch.zeros_like(aux))
            put(f"only_zero__{m}", sh0[m] * w[m])
            put(f"res_zero__{m}", rs0[m] * w[m])
            proj, bb.aux_projector = bb.aux_projector, None
            try:
                put(f"only_noaux__{m}", bb(*one, aux=None)[0][m] * w[m])
            finally:
                bb.aux_projector = proj
        # astrometry only: every seat absent. The backbone then unmasks seat 0, which holds an all-zero token
        # (latent_backbone.py:343, 361-367), the same constant for every star.
        s = bb(z, {m: torch.zeros_like(pm[m]) for m in mods}, aux=aux)[0]
        for m in mods:
            put(f"auxonly__{m}", s[m])
out = {k: np.concatenate(v) for k, v in buf.items()}
assert all(len(v) == len(ids) for v in out.values())
np.savez_compressed(a.out, star_ids=ids, modalities=np.asarray(mods), **out)
if a.raw_out:
    np.savez_compressed(a.raw_out, star_ids=ids, modalities=np.asarray(mods), **{k: np.concatenate(v) for k, v in raw.items()},
                        **{k: v for k, v in out.items() if k.startswith("mask__")})
print("[saved]", a.out, len(ids), {k: v.shape for k, v in list(out.items())[:8]})
