#!/bin/bash
#SBATCH --job-name=gaia_ddp
#SBATCH --nodes=1
#SBATCH --ntasks=1                   
#SBATCH --gres=gpu:nvidia_a100:6
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --partition=a100-public
#SBATCH --qos=72h_8g
#SBATCH -t 72:00:00

set -euo pipefail

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=$((29500 + ${SLURM_JOB_ID} % 1000))

export APPTAINER_BIND="$PRJ_WORKSPACE,work:/data"

# export TMPDIR=work/tmp
# export TRANSFORMERS_CACHE=work/.cache/hf
# export PIP_CACHE_DIR=work/.cache/pip
# mkdir -p $TMPDIR $TRANSFORMERS_CACHE $PIP_CACHE_DIR

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 \
    --output=/home/ilay.kamai/athena/logs/%x_%j_%N_%t.out \
  --error=/home/ilay.kamai/athena/logs/%x_%j_%N_%t.err \
  --container=/apps/apptainer/images/pytorch/latest/torch2.7-tf2.20-cu128.sif \
  bash -lc "torchrun \
    --nnodes=${SLURM_NNODES} \
    --nproc_per_node=\${SLURM_GPUS_ON_NODE:-4} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    /data/MultiDESA/src/gaia.py"
