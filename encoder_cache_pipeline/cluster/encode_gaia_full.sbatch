#!/bin/bash
# Encode the full Gaia BP-RP catalog (~5.7M spectra) with the SpectralViT
# encoder, then write diagnostic plots. 1 node x 8 B200 = 8 GPUs.
#
# Each rank writes a per-rank shard via DDP DistributedSampler; rank 0
# merges shards into the canonical features/predictions/targets/ids files.
# Smoke-tested on N=64 (R²=0.95 on labeled subset).
#SBATCH --job-name=encode_gaia_full
#SBATCH --partition=compute-gpu
#SBATCH --qos=owner_90
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --signal=B:SIGTERM@180
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
export MASTER_ADDR=$(scontrol show node "$MASTER_HOST" | grep -oP 'NodeAddr=\K\S+')
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
echo "[sbatch] MASTER_HOST=$MASTER_HOST MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT"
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
CACHE_ROOT="${MULTILLM_DIR}/data/encoder_cache"
PLOT_OUT="${MULTILLM_DIR}/plots/encoder/gaia_full"
CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/users/ilay.kamai:/home/users/ilay.kamai,/shared/cycle1_iit_perets_prj:/shared/cycle1_iit_perets_prj"

# 1) Encode (DDP, 8 GPUs)
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTILLM_DIR} && torchrun \
    --nnodes=${SLURM_NNODES} \
    --nproc_per_node=\${SLURM_GPUS_ON_NODE:-8} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    -m src.data.encode \
      --modality gaia \
      --full-dataset \
      --cache-root ${CACHE_ROOT} \
      --batch-size 256" &
PID=$!
wait "$PID"
ENCODE_RC=$?
echo "[sbatch] encode exit code: $ENCODE_RC"
[ "$ENCODE_RC" -eq 0 ] || exit "$ENCODE_RC"

# 2) Diagnostic plots (CPU, single rank)
srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTILLM_DIR} && python -m src.data.plot_encoder_features \
      --modality gaia_full \
      --cache-root ${CACHE_ROOT} \
      --output-dir ${PLOT_OUT}"
