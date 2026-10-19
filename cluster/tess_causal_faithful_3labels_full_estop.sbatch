#!/bin/bash
# Identical to cluster/tess_causal_faithful_3labels_full.sbatch (job 5304);
# only the --job-name and the --config target file differ. Same 12 nodes x 8
# B200, same --cpus-per-task=16, same container. The config it points at
# (configs/tess_causal_faithful_3labels_full_estop.yaml) differs from 5304's
# config only in the two added Optimization keys (early_stopping_metric +
# early_stopping_patience) and the renamed log_dir/exp_name.
#SBATCH --job-name=tess_causal_faithful_3labels_full_estop
#SBATCH --partition=compute-gpu
#SBATCH --qos=owner_90
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --time=168:00:00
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

srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --mail-type=NONE \
  --container-image=docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1 \
  --container-mounts=/home/ilay.kamai:/home/ilay.kamai,/shared/cycle1_iit_perets_prj:/shared/cycle1_iit_perets_prj \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "torchrun \
    --nnodes=${SLURM_NNODES} \
    --nproc_per_node=\${SLURM_GPUS_ON_NODE:-8} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    /home/ilay.kamai/work/MultiDESA/src/tess_causal.py \
    --config /home/ilay.kamai/work/MultiDESA/configs/tess_causal_faithful_3labels_full_estop.yaml" &

PID=$!
wait "$PID"
