#!/bin/bash
# GALAH SpectralViT retrain WITH abundance supervision (configs/galah_abund.yaml).
# Same architecture/optimization as the original galah.yaml run; adds 11 strong
# GALAH DR4 elements (Mg/Si/Ca/Ti, Na/Al, Mn/Ni/Cr, Ba/Y) to TEFF/LOGG/FEH/VSINI.
# Writes to logs/galah_abund/<date>/ — original logs/galah results untouched.
#
# Resume: trainer saves best-by-val-loss <exp>.pth on every improvement and dumps
# <exp>.json each epoch. Any start (spot requeue OR manual resubmit after the
# wall-clock TIMEOUT) auto-picks the newest galah_abund ckpt via RESUME_CKPT —
# weights reload, log_dir reattaches, epoch counter + history continue, and the
# best ckpt is protected from being clobbered by a worse post-resume epoch.
# Optimizer state restarts fresh (acceptable for AdamW + 2e-5). FRESH=1 overrides.
#SBATCH --job-name=galah_abund
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=100:00:00
#SBATCH --signal=B:SIGTERM@180
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

REPO=/home/ilay.kamai/work/MultiDESA
CONFIG=$REPO/configs/galah_abund.yaml

MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
export MASTER_ADDR=$(scontrol show node "$MASTER_HOST" | grep -oP 'NodeAddr=\K\S+')
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
echo "[sbatch] MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT RESTART_COUNT=${SLURM_RESTART_COUNT:-0}"

# ── Resume policy ──
# Picks up the newest best checkpoint of THIS experiment on ANY start, so it
# covers both spot requeue (SLURM_RESTART_COUNT>0) and a manual resubmit after
# the wall-clock TIMEOUT (which slurm does NOT requeue).
#   FRESH=1        -> ignore checkpoints, train from scratch
#   RESUME_CKPT=.. -> resume from that exact checkpoint
# e.g.  sbatch --export=ALL,FRESH=1 cluster/galah_abund.sbatch
if [ "${FRESH:-0}" = "1" ]; then
  RESUME_CKPT=""
  echo "[sbatch] FRESH=1 -> ignoring existing checkpoints, training from scratch"
elif [ -n "${RESUME_CKPT:-}" ]; then
  echo "[sbatch] explicit RESUME_CKPT=$RESUME_CKPT"
else
  RESUME_CKPT=$(ls -1t "$REPO"/logs/galah_abund/*/galah_abund_SpectralViT.pth 2>/dev/null | head -n1 || true)
  if [ -n "$RESUME_CKPT" ]; then
    echo "[sbatch] auto-resume (restart_count=${SLURM_RESTART_COUNT:-0}) -> $RESUME_CKPT"
  else
    echo "[sbatch] no checkpoint found -> training from scratch"
  fi
fi
export RESUME_CKPT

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
  --container-mounts=/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj \
  --export=ALL,PYTHONUNBUFFERED=1,NCCL_DEBUG=WARN,RESUME_CKPT,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash -lc "torchrun \
    --nnodes=${SLURM_NNODES} \
    --nproc_per_node=\${SLURM_GPUS_ON_NODE:-4} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    $REPO/src/galah.py $CONFIG" &

PID=$!
wait "$PID"
