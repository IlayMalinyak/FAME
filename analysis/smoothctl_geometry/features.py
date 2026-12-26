"""Pre-extracted test-fold features -> the arrays the geometry
code expects, with no forward pass.

`dump_alignment_features.py --save-per-modality` writes, per star of the
alignment TEST fold, the per-survey shared/residual tokens and availability
masks. These are exactly the tensors `dump_arms.forward_arm()` /
`fourier_suite.dump_latents` compute by running the backbone; reading them
instead keeps every arm on ONE extraction code path and container (the bf16
extraction is hardware-sensitive, so a re-extraction cannot join a cross-arm
comparison).

    S     (n, 6, 64)  per-survey shared tokens, zero where absent
    R     (n, 6, 192) per-survey residual tokens, zero where absent
    Sbar  (n, 64)     mean over PRESENT surveys (dump_latents' formula)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from analysis.gaussianity.config import MODS
from util.paths import FAME_OUT

REPO = Path(__file__).resolve().parents[2]
LOGS = Path(FAME_OUT) / "multimodal_alignment/logs"
STEM = "align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60"
# The sample-defining sidecars of `…pat60_s1` (sigbal gold dump, over-active
# candidates).
SIDECAR_DIR = Path(os.environ.get("SMOOTHCTL_SIDECAR_DIR", str(LOGS / f"{STEM}_s1")))  # env: smoke tests only

# Every encoder of the extraction (one code path). `s2` is extracted but is NOT a valid yardstick (older recipe).
ARMS = {
    "fame": f"{STEM}_s1_smoothctl_fame",
    "perm": f"{STEM}_s1_smoothctl_perm",
    "latent": f"{STEM}_s1_smoothctl_latent",
    "zi": f"{STEM}_s1_smoothctl_zi",
    "nosmooth_uni": f"{STEM}_s1_smoothctl_nosmooth_uni",
    "paper_fame": f"{STEM}_s1_alpha1_eps_a1_uni_count10eps",
    "paper_nol": f"{STEM}_s1_nosmooth",
    "alpha0": f"{STEM}_s1_smoothctl_alpha0",
    "warp": f"{STEM}_s1_smoothctl_warp",
}
# SMOOTHCTL_VARIANT=nocov: every smoothctl arm re-trained with
# early_stop_metric=total_nocov, and paper FAME = …count10eps_nocovestop (the
# paper pipeline's selection criterion). paper_nol is unchanged.
VARIANT = os.environ.get("SMOOTHCTL_VARIANT", "")
if VARIANT == "nocov":
    ARMS = {a: (r + "_nocov" if "_smoothctl_" in r else r) for a, r in ARMS.items()}
    ARMS["paper_fame"] = f"{STEM}_s1_alpha1_eps_a1_uni_count10eps_nocovestop"
elif VARIANT:
    raise SystemExit(f"unknown SMOOTHCTL_VARIANT {VARIANT!r}")
LABEL = {"fame": "FAME", "perm": "permuted", "latent": "latent",
         "zi": r"$z_i$", "nosmooth_uni": "no Laplacian",
         "paper_fame": "paper FAME", "paper_nol": "paper no-L",
         "alpha0": r"$\alpha=0$", "warp": "warped"}


# "all": every aligned star, shared stream only.
# "test": the test-fold dump the probes used.
SOURCES = {"all": ("features_shared_all", "features_all.npz", "DUMP_ALL_DONE"),
           "test": ("features_permod", "features_test.npz", "DUMP_DONE")}


def features_path(arm: str, source: str = "all") -> Path:
    sub, name, marker = SOURCES[source]
    run = LOGS / ARMS[arm]
    f = run / sub / name
    if not (run / sub / marker).exists():
        raise SystemExit(f"{arm}: {f} has no {marker} marker (not a finished dump)")
    return f


def container(arm: str, source: str = "all") -> str:
    sub, _, marker = SOURCES[source]
    return (LOGS / ARMS[arm] / sub / marker).read_text().split()[0]


def load(npz) -> dict:
    d = np.load(npz, allow_pickle=True)
    mods = [str(m) for m in d["modalities"]]
    assert mods == MODS, f"unexpected modality order {mods}"
    ids = d["star_ids"].astype(np.int64)
    assert len(np.unique(ids)) == len(ids), "duplicate star_ids in features"
    masks = {m: d[f"mask__{m}"].astype(bool) for m in MODS}
    M = np.stack([masks[m] for m in MODS], axis=1)
    S = np.stack([d[f"shared__{m}"] for m in MODS], axis=1).astype(np.float32)
    S[~M] = 0.0
    R = None
    if f"residual__{MODS[0]}" in d.files:
        R = np.stack([d[f"residual__{m}"] for m in MODS], axis=1).astype(np.float32)
        R[~M] = 0.0
    cnt = M.sum(axis=1).astype(np.float32)
    Sbar = (S * M[:, :, None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]
    # the dump's own masked mean must agree (same formula)
    ok = cnt > 0
    err = np.abs(Sbar[ok] - d["pooled_shared"][ok]).max()
    assert err < 1e-4, f"Sbar disagrees with pooled_shared ({err:.2e})"
    return dict(ids=ids, masks=masks, M=M, S=S, R=R, Sbar=Sbar)
