#!/bin/bash
# Appendix cross-modal table: single-survey XGBoost rows and XGBoost on all z_i, activity and vsini (vsini with
# --gaia-aux --kinematics-aux). Split clean under $FAME_SKY_SPLIT as cluster/withheld_modalities.sbatch, so the test stars
# are those of the FAME rows. XGBoost arms are pinned at seed 42.
#   bash cluster/crossmodal_unimodal.sh     (GPU node; FAME_CONTAINER honoured)
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
RUN_DIR="$FAME_OUT/multimodal_alignment/logs/fame"
cd "$R"; export FAME_SKY_SPLIT="$FAME_OUT/cache_splits/sky_v1" FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
OUT="${RUN_DIR}/crossmodal_unimodal"; RC=0
A="fame_run python3 -m multimodal_alignment.evaluation.fine_tune.activity_xgb --run-dir ${RUN_DIR} --checkpoint best_checkpoint.pt --raw-cache ${RUN_DIR}/activity_raw_tokens.npz --split clean --max-depth 6 --n-estimators 3000 --learning-rate 0.03 --dump-predictions"
$A --unimodal --out-dir "$OUT/activity" || RC=$?
$A --arms zi_xgb --out-dir "$OUT/activity_zi" || RC=$?
fame_run python3 -m multimodal_alignment.evaluation.fine_tune.vsini_xgb --run-dir "${RUN_DIR}" --checkpoint best_checkpoint.pt \
  --raw-cache "${RUN_DIR}/vsini_raw_tokens.npz" --arms unimodal,zi_xgb --splits clean --no-verify --split-seed 42 \
  --gaia-aux --kinematics-aux --dump-predictions --out-dir "$OUT/vsini" || RC=$?
echo "=== rc $RC"
