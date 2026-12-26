#!/bin/bash
# CausalFM model inputs for every whole 90-d window of the full-length Kepler set (cluster/causal_inputs_full.py). CPU only.
# Site settings: edit the partition (and add account / QOS lines) once. Container: set FAME_CONTAINER (see ../cluster/env.sh).
# Submit from the repository root: sbatch lightcurve_encoders/cluster/<this file> ...
#SBATCH --partition=<your-partition>
#SBATCH --job-name=np_causal_inputs_full
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=lightcurve_encoders/logs/%x-%j.log
set -euo pipefail
source lightcurve_encoders/cluster/env.sh
test ! -e data_real_full/causal_inputs.npy || { echo "data_real_full/causal_inputs.npy exists"; exit 1; }
rm -f data_real_full/causal_inputs.tmp.npy
FAME_SKY_SPLIT=$FAME_OUT/cache_splits/sky_v1 KEPLER_NPY_DIR=$WORK/lightPred/data/raw_npy \
  fame_run python cluster/causal_inputs_full.py "$R/configs/encoders/kepler_leakfree_data_sup.yaml"
echo "[job] done $(date -Is)"
