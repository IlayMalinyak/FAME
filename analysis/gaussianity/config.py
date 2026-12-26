"""Config for the Gaussianity / marginal-shape sweep.

Preregistration: analysis/gaussianity/REGISTERED_PREDICTIONS.md (commit b51a189).

Zero training. Cached features only. Every path below is read-only input except
OUT, which is the only thing this suite writes.

🔑 The star set is built ONCE from SAMPLE_RUN_DIR and reused verbatim for every
arm — the same symlink-harness discipline the L_smooth Fourier ablation used, so
that a cross-arm difference cannot be a sample difference. Every arm's
binarity_raw_tokens_v3.npz is asserted to carry byte-identical star_ids.
"""
from __future__ import annotations

import os
from pathlib import Path

from util.paths import FAME_DATA, FAME_OUT

REPO = Path(__file__).resolve().parents[2]
LOGS = Path(FAME_OUT) / "multimodal_alignment/logs"

# ---- the arms ------------------------------------------------------------
# The sample-defining run: the promoted encoder. Its clean-singles inputs
# (sigbal dump, overactive candidates) define the star set for ALL arms.
SAMPLE_RUN_DIR = LOGS / (
    "align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1")

RUN_SMOOTH = SAMPLE_RUN_DIR
RUN_NOSMOOTH = LOGS / (
    "align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot"
    "_pat60_s1_nosmooth")
RUN_VANILLA = LOGS / "align_naive_vicreg_galahabund_keplernewprot_s1"

# (arm_key, run_dir, stream) -- stream in {"shared", "residual"}.
# arm 1 (raw z_i) needs no forward pass; it is read straight from the npz.
ENCODER_ARMS = {
    "shared_smooth":    (RUN_SMOOTH, "shared"),      # arm 2
    "residual_smooth":  (RUN_SMOOTH, "residual"),    # arm 5
    "shared_nosmooth":  (RUN_NOSMOOTH, "shared"),    # arm 3
    "vanilla_vicreg":   (RUN_VANILLA, "shared"),     # arm 4 (d_res = 0)
}
ARM_LABEL = {
    "raw_zi":           "arm 1 — raw $z_i$ (frozen upstream)",
    "shared_smooth":    r"arm 2 — shared, with $\mathcal{L}_{\rm smooth}$",
    "shared_nosmooth":  r"arm 3 — shared, w/o $\mathcal{L}_{\rm smooth}$",
    "vanilla_vicreg":   "arm 4 — vanilla VICReg (one latent)",
    "residual_smooth":  r"arm 5 — residual, with $\mathcal{L}_{\rm smooth}$",
}
ARM_ORDER = ["raw_zi", "shared_smooth", "shared_nosmooth", "vanilla_vicreg",
             "residual_smooth"]

ZI_NPZ_NAME = "binarity_raw_tokens_v3.npz"
CHECKPOINT = "best_checkpoint.pt"

# ---- sample construction (copied from analysis/latent_geometry_fourier_latent.py
#      and analysis/fourier_suite/dump_latents.py so the star set matches the
#      published lattice program exactly) ------------------------------------
SIGBAL_DUMP = "binarity_unified_flex_sigbal/predictions/predictions_zi_xgb.csv"
WAVE1A_CAND = "anomaly/overactive_wave1/candidates.csv"
BINARIES_PARQUET = Path(FAME_OUT) / "multimodal_alignment/labeled_datasets/binaries_dataset.parquet"
AGES_PARQUET = Path(FAME_OUT) / "multimodal_alignment/labeled_datasets/ages_dataset_reliable.parquet"
MASTER_PARQUET = Path(FAME_DATA, "multimodal/multimodal_df_min2.parquet")
CLUSTER_PROB_MIN = 0.5

MODS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]

# clean-MS slice: identical cuts to the Teff-MS lattice
TEFF_RANGE = (4200.0, 6800.0)
MS_LOGG_MIN = 4.2
FEH_ABS_MAX = 0.2

# the fixed cross-arm sample (the mix test's 10,213 lamost x apogee stars)
CROSS_BLOCKS = ("lamost", "apogee")
# minimum n for an exact-signature cell to be usable for the modality-averaged
# token (which is the only construction whose value depends on co-availability)
SIG_CELL_MIN_N = 2000

MIN_N = 1000          # min-stratum: no panel is reported below this
N_MAX = 20000         # subsample cap per (arm, block) for tractability
SEED = 0

# ---- statistics ----------------------------------------------------------
N_PC_MAX = 256        # PCs reported per arm (all of them when d <= this)
N_RANDOM = 512        # random unit projections (the sketched-null comparison)
N_DIP_PCS = 16        # dip statistic on the top-N PCs
CLIP_SIGMA = 6.0      # robustness twin
VAR_FLOOR = 1e-6      # drop directions with var < VAR_FLOOR * leading var
N_NULL = 100          # moment-matched Gaussian synthetic samples
NULL_LO, NULL_HI = 5.0, 95.0
DIP_ALPHA = 0.01

# Epps-Pulley, exactly as algorithm 1 of Balestriero & LeCun 2025 (arXiv:2511.08544):
#   t = linspace(-5, 5, 17); phi(t) = exp(-t^2/2); w(t) = exp(-t^2/2)
#   EP = N * trapz(|ecf(t) - phi(t)|^2 * w(t), t)
EP_T_LO, EP_T_HI, EP_T_N = -5.0, 5.0, 17
EP_T_N_DENSE = 129    # accuracy check on the 17-knot quadrature

# ---- positive control ----------------------------------------------------
CTRL_N_MODES = 4
CTRL_D = 64
CTRL_SEED = 7

# ---- output --------------------------------------------------------------
OUT = Path(os.environ.get(
    "GAUSSIANITY_OUT", str(SAMPLE_RUN_DIR / "latent_geometry/gaussianity")))
ARR = OUT / "arrays"
FIG = OUT / "figures"
RESULTS = OUT / "results.md"
SUMMARY_CSV = OUT / "summary.csv"
PREREG = REPO / "analysis/gaussianity/REGISTERED_PREDICTIONS.md"
