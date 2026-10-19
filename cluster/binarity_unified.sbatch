#!/bin/bash
# Binarity UNIFIED fine-tune on astro_perceiver_total — ONE binary/single
# classifier over the WHOLE aligned dataset (the nss_hard idea, but on the full
# population instead of the Kepler-field nss_dataset.csv catalog).
#
#   positive = binary in ANY physical channel (eclipsing|sb1|sb2|astrometric|wide),
#              union, NO modality gating (keeps all-sky Gaia binaries too).
#   negative = confident_single (clean trustworthy negatives).
#
# Single training, TWO held-out evals from the SAME model (each arm trained once,
# both evals slice the same predictions — no double-training):
#   * unified_cs   = held-out confident_single negatives  -> THE headline (matched
#                    modality availability, honest full-dataset ROC).
#   * unified_gold = gold singles (nss class 0) as negatives -> reference only
#                    (already ~solved; modality-distribution caveat noted in code).
#
# Arms: zi_xgb, zi_tx, frozen_xgb, frozen_tx, unfrozen_tx. Reuses the SHARED raw
# z_i cache that binarity_finetune builds (binarity_raw_tokens_v3.npz) — same
# star superset, so if that job already ran this is a cache-hit (no re-extract).
#
# Pure-encoder by default (no --gaia-aux: it carries RUWE columns and astrometric/
# wide positives are RUWE-defined -> would be partly circular).
#
# Submit from a LOGIN node: sbatch cluster/binarity_unified.sbatch
#SBATCH --job-name=binarity_unified
#SBATCH --partition=compute-gpu
#SBATCH --qos=owner_90
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
RUN_DIR="${MULTIDESA_DIR}/multimodal_alignment/logs/align_astro_perceiver_total"
# SHARED superset cache (same `needed` set as binarity_finetune): reuse if present.
RAW="${RUN_DIR}/binarity_raw_tokens_v3.npz"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle1_iit_perets_prj:/shared/cycle1_iit_perets_prj"

echo "[sbatch] SLURM_JOB_ID=${SLURM_JOB_ID}  RUN_DIR=${RUN_DIR}"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}

    echo '########## UNIFIED binary/single, all arms ##########'
    python -m multimodal_alignment.evaluation.fine_tune.binarity_unified \
      --run-dir '${RUN_DIR}' --checkpoint best_checkpoint.pt --raw-cache '${RAW}' \
      --channels eclipsing,sb1,sb2,astrometric,wide \
      --arms zi_xgb,zi_tx,frozen_xgb,frozen_tx,unfrozen_tx \
      --neg-ratio 10 --max-train-neg 60000 --max-test-neg 20000 \
      --d-model 384 --n-layers 4 --ffn 1536 \
      --max-epochs 80 --patience 10 --batch-size 512 \
      --dump-predictions \
      --out-dir '${RUN_DIR}/binarity_unified'
    echo \"[unified] exit: \$?\"
  "
RC=$?
echo "[sbatch] overall exit code: ${RC}"
exit "${RC}"
