"""Step 0 — one forward pass per encoder arm over the clean-MS slice.

Writes arrays/features_<arm>.npz with, for every clean-MS star:
  S  (n, 6, d_shared)   per-survey shared tokens   (zero where absent)
  R  (n, 6, d_res)      per-survey residual tokens (absent when d_res == 0)
  Sbar (n, d_shared)    modality-average over PRESENT blocks

Arm 1 (raw z_i) needs no forward pass and is read from the npz on demand by
run_all; nothing is dumped for it.

Runs on GPU if one is visible, else CPU (~46k stars through a 2.7M-parameter
backbone is minutes on CPU, so the sbatch does not strictly need a GPU).

🔑 Every arm is forwarded over the SAME row indices, taken from sample.build().
The star_ids of each arm's cache are asserted byte-identical to the sample
run's, so a cross-arm difference cannot be a sample difference.
"""
from __future__ import annotations

import gc

import numpy as np
import torch

from analysis.gaussianity import sample
from analysis.gaussianity.config import (ARR, CHECKPOINT, ENCODER_ARMS, MODS,
                                         SAMPLE_RUN_DIR, ZI_NPZ_NAME)

BATCH = 512


class SlimStore:
    """RawStore restricted to the analysis rows.

    RawStore holds all 363,500 stars (4.3 GiB); we only ever forward the 46k
    clean-MS rows, so we gather once and keep ~0.6 GiB instead. Same tensors,
    same dtype casts, same order as RawStore.batch -- only the rows differ.
    """

    def __init__(self, npz_path, rows: np.ndarray, device):
        raw = np.load(npz_path, allow_pickle=True)
        self.mods = [str(m) for m in raw["mods"]]
        self.dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
        self.device = device
        self.z, self.mask = {}, {}
        for m in self.mods:
            self.z[m] = torch.from_numpy(np.ascontiguousarray(raw[f"z__{m}"][rows]))
            self.mask[m] = torch.from_numpy(
                np.ascontiguousarray(raw[f"mask__{m}"][rows].astype(bool)))
            gc.collect()
        self.aux = torch.from_numpy(np.ascontiguousarray(raw["aux"][rows]))
        self.star_ids = raw["star_ids"].astype(np.int64)[rows]
        del raw
        gc.collect()

    def batch(self, lo: int, hi: int):
        z = {m: self.z[m][lo:hi].to(self.device).float() for m in self.mods}
        mk = {m: self.mask[m][lo:hi].to(self.device) for m in self.mods}
        return z, mk, self.aux[lo:hi].to(self.device)


def _assert_same_stars(run_dir, ref_ids: np.ndarray) -> None:
    d = np.load(run_dir / ZI_NPZ_NAME, allow_pickle=True)
    got = d["star_ids"].astype(np.int64)
    assert got.shape == ref_ids.shape and np.array_equal(got, ref_ids), (
        f"{run_dir.name}: star_ids differ from the sample run -- the arms are "
        "NOT on a common star set, refusing to continue")


def forward_arm(arm: str, run_dir, stream: str, rows: np.ndarray,
                device) -> dict:
    from multimodal_alignment.evaluation.evaluate_alignment import \
        _build_module_from_checkpoint

    store = SlimStore(run_dir / ZI_NPZ_NAME, rows, device)
    ckpt = torch.load(str(run_dir / CHECKPOINT), map_location="cpu",
                      weights_only=False)
    module = _build_module_from_checkpoint(ckpt, store.dims, device,
                                           attach_v1_backbone_shim=True)
    bb = module.latent_backbone.eval()

    n = len(rows)
    S = R = None
    with torch.no_grad():
        for lo in range(0, n, BATCH):
            hi = min(lo + BATCH, n)
            z, mk, aux = store.batch(lo, hi)
            s, r = bb(z, mk, aux)
            if S is None:
                d_s = int(s[MODS[0]].shape[-1])
                d_r = int(r[MODS[0]].shape[-1]) if r and MODS[0] in r else 0
                S = np.zeros((n, len(MODS), d_s), np.float32)
                R = np.zeros((n, len(MODS), d_r), np.float32) if d_r else None
            for j, m in enumerate(MODS):
                pm = store.mask[m][lo:hi].numpy()
                S[lo:hi, j][pm] = s[m].float().cpu().numpy()[pm]
                if R is not None:
                    R[lo:hi, j][pm] = r[m].float().cpu().numpy()[pm]
            if lo % (BATCH * 20) == 0:
                print(f"  [{arm}] {hi:,}/{n:,}", flush=True)

    M = np.stack([store.mask[m].numpy() for m in MODS], axis=1)
    cnt = np.maximum(M.sum(axis=1), 1).astype(np.float32)
    Sbar = (S * M[:, :, None]).sum(axis=1) / cnt[:, None]
    out = dict(mods=np.array(MODS), rows=rows, ids=store.star_ids, mask=M,
               S=S.astype(np.float16), Sbar=Sbar.astype(np.float32),
               d_shared=np.int32(S.shape[-1]),
               d_res=np.int32(0 if R is None else R.shape[-1]))
    if R is not None:
        out["R"] = R.astype(np.float16)
    del store, module, bb
    gc.collect()
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[dump] device={device}")
    S = sample.build()
    print(sample.describe(S))
    rows = np.where(S["clean_ms"])[0]          # forward the union once per arm
    ref_ids = S["ids"]
    ARR.mkdir(parents=True, exist_ok=True)
    np.savez(ARR / "sample.npz",
             rows=rows, ids=ref_ids[rows], teff=S["teff"][rows],
             logg=S["logg"][rows], feh=S["feh"][rows],
             mask=np.stack([S["masks"][m][rows] for m in MODS], axis=1),
             rows_cross=S["rows_cross"], rows_cross_sig=S["rows_cross_sig"],
             cross_sig_name=np.array(S["cross_sig_name"]),
             blocks=np.array([len(S["blocks"][m]) for m in MODS]),
             **{f"block__{m}": S["blocks"][m] for m in MODS})
    S["sig_table"].to_csv(ARR / "signature_cells.csv", index=False)

    # One forward pass per RUN DIR -- shared and residual arms of the same run
    # come out of the same pass, so `residual_smooth` costs nothing extra.
    for run_dir in dict.fromkeys(rd for rd, _ in ENCODER_ARMS.values()):
        f = ARR / f"features_{run_dir.name}.npz"
        if f.exists():
            print(f"[dump] {run_dir.name}: cached, skipping")
            continue
        _assert_same_stars(run_dir, ref_ids)
        print(f"[dump] forwarding {run_dir.name}", flush=True)
        np.savez(f, **forward_arm(run_dir.name, run_dir, "both", rows, device))
        print(f"[dump] wrote {f}", flush=True)
    print("[dump] done")


def load_arm(arm: str) -> dict:
    """Features for one arm, as (n, 6, d) per-survey + (n, d) modality-mean."""
    run_dir, stream = ENCODER_ARMS[arm]
    d = np.load(ARR / f"features_{run_dir.name}.npz", allow_pickle=True)
    if stream == "residual":
        if int(d["d_res"]) == 0:
            raise SystemExit(f"{arm}: d_res == 0, no residual stream to analyse")
        return dict(per_block=d["R"], pooled=None, width=int(d["d_res"]),
                    mask=d["mask"])
    return dict(per_block=d["S"], pooled=d["Sbar"], width=int(d["d_shared"]),
                mask=d["mask"])


if __name__ == "__main__":
    main()
