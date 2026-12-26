"""Config for the latent Fourier-symmetry suite."""
import os
from pathlib import Path

from util.paths import FAME_DATA

# 🔑 RUN_DIR was hardcoded, so every re-run silently analysed the ORIGINAL
# encoder no matter which one you meant. Overridable via FOURIER_RUN_DIR;
# the default is kept so existing invocations reproduce the published results.
RUN_DIR = Path(os.environ.get(
    "FOURIER_RUN_DIR",
    "multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1"))
ZI_NPZ = RUN_DIR / "binarity_raw_tokens_v3.npz"
CHECKPOINT = "best_checkpoint.pt"
SIGBAL_DUMP = RUN_DIR / "binarity_unified_flex_sigbal/predictions/predictions_zi_xgb.csv"
WAVE1A_CAND = RUN_DIR / "anomaly/overactive_wave1/candidates.csv"
BINARIES_PARQUET = Path("multimodal_alignment/labeled_datasets/binaries_dataset.parquet")
AGES_PARQUET = Path("multimodal_alignment/labeled_datasets/ages_dataset_reliable.parquet")
MASTER_PARQUET = Path(FAME_DATA, "multimodal/multimodal_df_min2.parquet")
CLUSTER_PROB_MIN = 0.5

# FOURIER_OUT relocates the outputs (e.g. smoothctl_geometry reads
# pre-extracted test-fold features and must not touch the run dir). Default
# unchanged.
OUT = Path(os.environ.get("FOURIER_OUT", str(RUN_DIR / "latent_geometry/fourier_suite")))
ARR = OUT / "arrays"
FIG = OUT / "figures"
RESULTS = OUT / "results.md"

SEED = 0
NBOOT = 500          # star bootstraps for every fitted quantity (>=500 per prompt)
NSHUF = 200          # shuffle-null draws
NGP = 500            # non-stationary GP-null draws
NPERM = 2000         # permutation draws (task 5)

# Teff main sequence (the primary ordered coordinate).
# 🔑 Overridable by env so this suite can be put on the SAME lattice as the
# money figure (analysis/plot_shared_money_ablation.py: 4200-6800 K, 32 bins,
# logg > 4.2 with no upper cap). Without that, the suite's R2_Toep and the
# figure's differ purely by binning and read as a contradiction on the page.
# Defaults are unchanged, so every existing result reproduces.
TEFF_RANGE = (float(os.environ.get("FOURIER_TEFF_LO", 4200.0)),
              float(os.environ.get("FOURIER_TEFF_HI", 6600.0)))
NBINS = int(os.environ.get("FOURIER_NBINS", 40))   # prompt's 30-50 window
NBINS_SENS = (20, 80)
MIN_PER_BIN = 50
MS_LOGG = (4.2, float(os.environ.get("FOURIER_MS_LOGG_HI", 4.65)))
                                 # MS band for sliced sequences (K dwarfs
                                 # reach logg ~4.6; a 4.5 cap distorts them)
FEH_ABS_MAX = 0.2                # |FeH| cut for the Teff/logg sequences

# logg sequence
LOGG_RANGE = (3.6, 4.6)
TEFF_SLICE = (5300.0, 5700.0)    # narrow Teff band for the sliced logg sequence

# FeH sequences (task 7)
FEH_RANGE = (-0.7, 0.45)
FEH_SLICES = {
    "G dwarfs (5600-6000 K, logg 4.2-4.5)": dict(teff=(5600, 6000), logg=(4.2, 4.5)),
    "K dwarfs (5000-5400 K, logg 4.3-4.55)": dict(teff=(5000, 5400), logg=(4.3, 4.55)),
}

# HR plane (tasks 3b, 6)
HR_TEFF = (4200.0, 6800.0)
HR_LOGG = (3.5, 4.6)
HR_GRID = (12, 8)                # (teff cells, logg cells)
HR_MIN_PER_CELL = 10             # per modality, task 6 common-sample grid

# Task 5 candidate transitions (Teff in K) + provenance
TRANSITIONS = {
    "Kraft break": 6250.0,
    "K/G activity regime": 5000.0,
}

MODS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]
