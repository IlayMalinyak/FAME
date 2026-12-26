#!/bin/bash
# Withheld-modalities table on the adopted run: FAME fine-tuned (unfrozen_tx) and the transformer on frozen
# pre-alignment z_i (zi_tx), trained with modality dropout p=0.5, scored with full input and with the native survey withheld.
#   split clean under $FAME_SKY_SPLIT: train + cal = labelled sky-train/val stars, test = labelled sky-test stars
#     (runner._clean_masks drops buffer stars); both arms in one call, so they share the test rows by construction;
#   vsini: no predict-only Kepler cache, the labelled population is extracted from the run.
# The supervised from-scratch arm is cluster/supervised_mdrop.sbatch (it reuses these folds).
#
#   sbatch cluster/withheld_modalities.sbatch          array 0 = activity (drop LAMOST), 1 = vsini (drop APOGEE+GALAH)
#   seeds 42 0 1 run one after the other: the first extracts the raw-token cache, the others reuse it (no race)
#   sbatch cluster/withheld_modalities.sbatch smoke    seed 42, one epoch, into <run>/withheld_smoke (also writes the real raw-token cache)
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=withheld_modalities
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=100G
#SBATCH -t 24:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
RUN_DIR="$FAME_OUT/multimodal_alignment/logs/fame"
if [ "${1:-}" != inner ]; then
  TARGETS=(activity vsini); TARGET="${TARGETS[${SLURM_ARRAY_TASK_ID:-0}]}"
  [ -f "${RUN_DIR}/best_checkpoint.pt" ] || { echo "[fatal] no checkpoint in ${RUN_DIR}" >&2; exit 1; }
  echo "[withheld_modalities] JOB=${SLURM_JOB_ID:-none} TARGET=${TARGET} $(date -Is)"
  fame_run bash "$R/cluster/withheld_modalities.sbatch" inner "${TARGET}" "${1:-full}"
  rc=$?; echo "[withheld_modalities] exit ${rc} $(date -Is)"; exit $rc
fi
TARGET="$2"
if [ "${3:-full}" = smoke ]; then SEEDS="42"; EXTRA="--max-epochs 1"; TAG=withheld_smoke; else SEEDS="42 0 1"; EXTRA=""; TAG=withheld_mdrop50; fi
cd "$R"
export FAME_SKY_SPLIT="$FAME_OUT/cache_splits/sky_v1" FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
RC=0
for SEED in $SEEDS; do
  OUT="${RUN_DIR}/${TAG}/seed${SEED}/${TARGET}"; mkdir -p "$OUT"
  if [ "$TARGET" = activity ]; then
    python3 -m multimodal_alignment.evaluation.fine_tune.activity_xgb \
      --run-dir "${RUN_DIR}" --checkpoint best_checkpoint.pt --raw-cache "${RUN_DIR}/activity_raw_tokens.npz" \
      --split clean --arms unfrozen_tx,zi_tx --seed "${SEED}" \
      --modality-dropout-p 0.5 --dropout-modality lamost \
      --test-dropout-p 1.0 --test-dropout-modality lamost \
      --d-model 256 --n-layers 4 --ffn 1024 \
      --max-epochs 80 --patience 10 --batch-size 512 \
      --lr-head 5e-4 --lr-backbone 5e-5 \
      --dump-predictions --out-dir "${OUT}" ${EXTRA} || RC=$?
  else
    python3 -m multimodal_alignment.evaluation.fine_tune.vsini_xgb \
      --run-dir "${RUN_DIR}" --checkpoint best_checkpoint.pt --raw-cache "${RUN_DIR}/vsini_raw_tokens.npz" \
      --arms unfrozen_tx,zi_tx --splits clean --no-verify \
      --seed "${SEED}" --split-seed 42 \
      --gaia-aux --kinematics-aux \
      --tx-dropout-modalities apogee,galah --tx-modality-dropout-p 0.5 \
      --tx-test-dropout-modalities apogee,galah --tx-test-dropout-p 1.0 \
      --d-model 256 --n-heads 8 --n-layers 4 --ffn 1024 \
      --max-epochs 200 --patience 20 \
      --dump-predictions --out-dir "${OUT}" ${EXTRA} || RC=$?
  fi
  echo "[inner] ${TARGET} seed ${SEED} rc ${RC} $(date -Is)"
done
exit $RC
