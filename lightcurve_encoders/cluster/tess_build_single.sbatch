#!/bin/bash
# Single-sector TESS stars for search_tess.py --single (cluster/tess_build_single.py); CPU only.
# Site settings: edit the partition (and add account / QOS lines) once. Container: set FAME_CONTAINER (see ../cluster/env.sh).
# Submit from the repository root: sbatch lightcurve_encoders/cluster/<this file> ...
#SBATCH --partition=<your-partition>
#SBATCH --job-name=np_tess_single
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=lightcurve_encoders/logs/%x-%j.log
set -euo pipefail
source lightcurve_encoders/cluster/env.sh
export FAME_SKY_SPLIT=$FAME_OUT/cache_splits/sky_v1
fame_run python cluster/tess_build_single.py
echo "[job] done $(date -Is)"
