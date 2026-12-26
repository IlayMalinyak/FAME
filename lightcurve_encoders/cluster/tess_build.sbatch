#!/bin/bash
# data_tess/ for search.py from the leak-free TESS transform cache (cluster/tess_build.py); CPU only, cache read in place.
# Site settings: edit the partition (and add account / QOS lines) once. Container: set FAME_CONTAINER (see ../cluster/env.sh).
# Submit from the repository root: sbatch lightcurve_encoders/cluster/<this file> ...
#SBATCH --partition=<your-partition>
#SBATCH --job-name=np_tess_build
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=lightcurve_encoders/logs/%x-%j.log
set -euo pipefail
source lightcurve_encoders/cluster/env.sh
export FAME_SKY_SPLIT=$FAME_OUT/cache_splits/sky_v1
fame_run python cluster/tess_build.py "$@"
echo "[job] done $(date -Is)"
