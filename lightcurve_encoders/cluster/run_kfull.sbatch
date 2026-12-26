#!/bin/bash
# One search_kfull.py command on one GPU (Kepler flow + CausalFM on the full-length set). Arguments are passed unchanged.
# Site settings: edit the partition (and add account / QOS lines) once. Container: set FAME_CONTAINER (see ../cluster/env.sh).
# Submit from the repository root: sbatch lightcurve_encoders/cluster/<this file> ...
#SBATCH --partition=<your-partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=4-00:00:00
#SBATCH --output=lightcurve_encoders/logs/%x-%j.log
set -euo pipefail
source lightcurve_encoders/cluster/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[job] search_kfull.py $*"
fame_run python search_kfull.py "$@"
echo "[job] done $(date -Is)"
