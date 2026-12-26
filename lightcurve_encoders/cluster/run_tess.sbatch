#!/bin/bash
# One search_tess.py command on one GPU (TESS flow + encoder). Arguments are passed to search_tess.py unchanged.
# Site settings: edit the partition (and add account / QOS lines) once. Container: set FAME_CONTAINER (see ../cluster/env.sh).
# Submit from the repository root: sbatch lightcurve_encoders/cluster/<this file> ...
#SBATCH --partition=<your-partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=2-00:00:00
#SBATCH --output=lightcurve_encoders/logs/%x-%j.log
set -euo pipefail
source lightcurve_encoders/cluster/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[job] search_tess.py $*"
fame_run python search_tess.py "$@"
echo "[job] done $(date -Is)"
