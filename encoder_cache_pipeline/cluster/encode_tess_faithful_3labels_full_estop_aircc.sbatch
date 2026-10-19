#!/bin/bash
# Encode the FULL TESS catalog with the best faithful-3label checkpoint:
# the early-stopped full run `tess_causal_faithful_3labels_full_estop`
# (run dir 2026-05-19-04-38). Replaces the stale `tess_faithful_3labels`
# cache.
#
# Scope: ALL stars with Tmag <= 16 (~3M). The estop model was trained on
# the full ~3M catalog (only ~20% carry a Prot label) with NaN-masked
# supervised loss, so it produces valid z_physics embeddings for every
# star -- the alignment needs features for all of them, not just the
# rotation-labelled 20%.
#
# Config      : tess_causal_faithful_3labels_full_estop.yaml -- the
#               estop run's OWN config: `prot_only: False` (NO Prot
#               filter), `tmag_filter: 16.0`, `sample_size: null`.
# Checkpoint  : tess_causal_faithful_3labels_full_estop.pth -- best by
#               total val loss (ep 199), the frozen-embedding-quality
#               checkpoint. Encoder is bf16-robust -> cached features
#               are clean. Verified on CPU: loads with 0 missing / 0
#               unexpected keys, forward yields z1 (B, 512).
# Cache subdir: tess_faithful_3labels_full_estop_<ckpt_hash>/ -- newest
#               `tess_*` cache, picked up automatically by
#               star_record._find_cache_dir for the alignment.
#
# Resources: 1 node x 1 B200. `encode_tess_full` is rank-0-only in
# encode.py (no DDP path for TESS -- unlike lamost/apogee/gaia), so
# extra GPUs would idle. ~3M stars single-GPU is long; walltime 48 h.
# owner_90 is non-preemptible, so the job runs uninterrupted -- the
# encode itself has no partial-resume.
#SBATCH --job-name=encode_tess_faithful_3labels_full_estop
#SBATCH --partition=compute-gpu
#SBATCH --qos=owner_90
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --signal=B:SIGTERM@180
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

echo "[sbatch] SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "[sbatch] SLURM_RESTART_COUNT=${SLURM_RESTART_COUNT:-0}"

cleanup() {
  echo "[$(date -Is)] [sbatch] SIGTERM caught -> forwarding to PID=$PID"
  kill -TERM "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  echo "[$(date -Is)] [sbatch] child exited; wrapper done"
  exit 0
}
trap cleanup SIGTERM

MULTILLM_DIR="/home/users/ilay.kamai/work/MultiLLM"
MULTIDESA_DIR="/home/users/ilay.kamai/work/MultiDESA"
CACHE_ROOT="${MULTILLM_DIR}/data/encoder_cache"
CACHE_MODALITY="tess_faithful_3labels_full_estop"
PLOT_OUT="${MULTIDESA_DIR}/multimodal_alignment/plots/encoder/tess_faithful_3labels_full_estop"
CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/users/ilay.kamai:/home/users/ilay.kamai,/shared/cycle1_iit_perets_prj:/shared/cycle1_iit_perets_prj"

TESS_CONFIG_PATH="${MULTIDESA_DIR}/configs/tess_causal_faithful_3labels_full_estop.yaml"
TESS_CHECKPOINT_PATH="${MULTIDESA_DIR}/logs/tess_causal_faithful_3labels_full_estop/2026-05-19-04-38/tess_causal_faithful_3labels_full_estop.pth"

# 1) Encode the full Tmag<=16 catalog (single GPU, rank-0-only path)
srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTILLM_DIR} && python -m src.data.encode \
    --modality tess \
    --full-dataset \
    --cache-root ${CACHE_ROOT} \
    --batch-size 32 \
    --tess-config ${TESS_CONFIG_PATH} \
    --tess-checkpoint ${TESS_CHECKPOINT_PATH} \
    --tess-cache-modality ${CACHE_MODALITY}" &
PID=$!
wait "$PID"
ENCODE_RC=$?
echo "[sbatch] encode exit code: $ENCODE_RC"
[ "$ENCODE_RC" -eq 0 ] || exit "$ENCODE_RC"

# 2) Diagnostic plots = on-cluster pipeline verification: feature_stats,
#    label_distributions, pred_vs_true (R2/MAE for Prot/logg/Tmag_abs),
#    residuals, umap. Confirm pred-vs-true Prot R2 ~= 0.76 (matches the
#    run's val) and ch0 frac_zero ~ 0 (real-data read path intact).
srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTILLM_DIR} && python -m src.data.plot_encoder_features \
      --modality ${CACHE_MODALITY} \
      --cache-root ${CACHE_ROOT} \
      --output-dir ${PLOT_OUT}"
