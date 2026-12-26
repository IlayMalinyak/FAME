#!/bin/bash
# Step 0 of spectra generation: the frozen z_i token cache the flow builders read (<run>/abundance_raw_tokens.npz).
# Only the tokens are wanted, so the XGBoost side fit is cut to one element (--elements BA_FE_galah; extraction always
# covers the full star list).
#   sbatch cluster/flow_tokens.sbatch <run folder name>      (e.g. fame)
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=flow_tokens
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
RUN="$FAME_OUT/multimodal_alignment/logs/${1:?run folder name}"; RAW="$RUN/abundance_raw_tokens.npz"
[ -f "$RAW" ] && { echo "[skip] $RAW exists"; exit 0; }
fame_run bash -lc "cd $R && export FAME_SKY_SPLIT=$FAME_OUT/cache_splits/sky_v1 && \
    python -m multimodal_alignment.evaluation.fine_tune.abundance_xgb --run-dir $RUN --checkpoint best_checkpoint.pt --raw-cache $RAW \
      --arms xgb --split full --elements BA_FE_galah --out-dir $RUN/abundance_xgb_tokens"
RC=$?; echo "[flow_tokens] exit $RC $(date -Is)"; exit "$RC"
