#!/bin/bash
# Retrain the Kepler activity-v2 encoder on the NEW windowed rotation catalog.
#
#   sbatch cluster/kepler_activity_v2_newprot.sbatch
#
# IDENTICAL to cluster/kepler_activity_v2.sbatch except:
#   1. config -> configs/kepler_activity_v2_newprot.yaml
#   2. cycle-2 slurm header (the original is cycle-1: compute-gpu/owner_90 +
#      /shared/cycle1_... mount, which now fails "Invalid qos specification")
#
# The only MODEL-side change is the Prot target. Architecture, channels,
# prediction_labels ['Prot','logg','kmag_abs'], loss weights [0.3,1.0,1.0],
# batch size, LR schedule and epoch budget are all unchanged, so this is a
# clean labels-only A/B against the 2026-05-12-14-24 run.
#
# Labels: rotation_catalog_master.parquet, adopted_Prot, gated CI80_rel < 0.4
#   -> 119,428 supervised stars (vs ~41.7k from the 4-catalog consensus).
#
# ── NOTHING IS OVERWRITTEN ────────────────────────────────────────────────────
#   * src/kepler.py:1110 stamps log_dir with the launch minute
#     (logs/kepler/<YYYY-MM-DD-HH-MM>/), so the old run dir is untouchable.
#   * exp_name differs (..._activity_v2_newprot), so artifacts inside it differ.
#   * load_checkpoint stays False -- with it True, log_dir would be REDIRECTED
#     to the checkpoint's own directory (src/kepler.py:1104-1108) and this job
#     WOULD write into the old run. Do not enable it here.
#   * The encoder cache key is sha256(checkpoint)[:12], so a retrained model
#     cannot collide with kepler_activity_v2_d72d38d4ab60 either.
#SBATCH --job-name=kepler_activity_v2_newprot
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00   # backfill-friendly. Ref: the v2 run did 264 epochs in
                          # ~24h (~5.5 min/epoch, best @ep173 ~16h in); 48h covers
                          # the full num_epochs:400 budget with margin.
#SBATCH --signal=B:SIGTERM@180
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

CONFIG="${CONFIG:-/home/ilay.kamai/work/MultiDESA/configs/kepler_activity_v2_newprot.yaml}"

MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
export MASTER_ADDR=$(scontrol show node "$MASTER_HOST" | grep -oP 'NodeAddr=\K\S+')
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
echo "[sbatch] JOB=${SLURM_JOB_ID} CONFIG=${CONFIG}"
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
  --container-mounts=/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj \
  --export=ALL,PYTHONUNBUFFERED=1,NCCL_DEBUG=WARN,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash -lc "torchrun \
    --nnodes=${SLURM_NNODES} \
    --nproc_per_node=\${SLURM_GPUS_ON_NODE:-8} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    /home/ilay.kamai/work/MultiDESA/src/kepler.py \
    ${CONFIG}" &

PID=$!
wait "$PID"
RC=$?
echo "[sbatch] train exit code: $RC"

# Hand the run directory to the downstream eval/cache job. src/kepler.py stamps
# it with the launch minute, so it can only be discovered after the fact.
RUN_DIR=$(ls -dt /home/ilay.kamai/work/MultiDESA/logs/kepler/20*/ 2>/dev/null \
          | xargs -I{} sh -c 'ls {}*_newprot_*_best.pth >/dev/null 2>&1 && echo {}' \
          | head -n1)
echo "[sbatch] newprot run dir: ${RUN_DIR:-<not found>}"
echo "${RUN_DIR}" > /home/ilay.kamai/work/MultiDESA/logs/kepler/.latest_newprot_run
exit "$RC"
