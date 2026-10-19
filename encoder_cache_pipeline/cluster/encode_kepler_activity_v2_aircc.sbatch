#!/bin/bash
# Encode the full Kepler crossmatch (~193k stars) with the activity-v2
# DoubleInputRegressor checkpoint (2026-05-12-14-24). Writes a fresh cache
# slot under data/encoder_cache/kepler_activity_v2_<ckpt_hash>/ so it sits
# beside the canonical 512-d cache.
#
# Config: configs/kepler_activity_v2_inference.yaml
#   - seq_len=21600 (450 d @ 30 min), use_activity_proxy=True (6 input
#     channels: flux_std, flux_med, proxy_long, proxy_mid, ACF, LS), no
#     flag channels (catalog-mode), meta=Prot_ci_width.
#   - Outputs 768-d features (DualFormer embed=512 + meta_proj latent=256).
#
# Single GPU: encode_modality's crossmatch path is rank-0-only — adding
# more GPUs would idle them. 12h wall-clock budget covers the ~3k batches
# at batch_size=64 with the heavier transforms (ActivityProxy is the new
# hot path).
#SBATCH --job-name=encode_kepler_activity_v2
#SBATCH --partition=compute-gpu
#SBATCH --qos=owner_90
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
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
KEPLER_CONFIG="${MULTIDESA_DIR}/configs/kepler_activity_v2_inference.yaml"
CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/users/ilay.kamai:/home/users/ilay.kamai,/shared/cycle1_iit_perets_prj:/shared/cycle1_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,PYTHONPATH="${MULTILLM_DIR}:${MULTIDESA_DIR}" \
  bash -lc "cd ${MULTILLM_DIR} && python -m src.data.encode \
    --modality kepler \
    --cache-root ${CACHE_ROOT} \
    --batch-size 64 \
    --kepler-config ${KEPLER_CONFIG} \
    --kepler-cache-modality kepler_activity_v2" &
PID=$!
wait "$PID"
ENCODE_RC=$?
echo "[sbatch] encode exit code: $ENCODE_RC"
[ "$ENCODE_RC" -eq 0 ] || exit "$ENCODE_RC"

# Diagnostic plots (CPU, single rank). Uses the cache-modality prefix so
# plot_encoder_features finds the v2 slot.
PLOT_OUT="${MULTILLM_DIR}/plots/encoder/kepler_activity_v2"
srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,PYTHONPATH="${MULTILLM_DIR}:${MULTIDESA_DIR}" \
  bash -lc "cd ${MULTILLM_DIR} && python -m src.data.plot_encoder_features \
      --modality kepler_activity_v2 \
      --cache-root ${CACHE_ROOT} \
      --output-dir ${PLOT_OUT}"
