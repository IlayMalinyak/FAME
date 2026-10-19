#!/bin/bash
# Dump aligned features (shared+residual tokens, per-star pooled embeddings) and
# compute UMAPs for the WINNER alignment model:
#   align_perceiver_min1_recon1pass_cov1  (n>=2 / 300k-trained, best logg recovery)
#
# Two passes:
#   1. --fold all  -> the ENTIRE n>=2 multimodal dataset (~1.61M stars)
#   2. --fold test -> the held-out test split (~145k stars)
# Each writes multimodal_alignment/logs/<run>/features/{features_<fold>.npz,
# umap_pooled_<fold>.{npz,png}, umap_cloud_<fold>.{npz,png}}.
#
# Single GPU, single process: extract_tokens is a plain frozen forward pass (no
# DDP / torchrun needed). GPU does the forward; UMAP runs on CPU (umap-learn is
# in the container — the eval's shared_embedding_umap renders fine).
#
# CYCLE 2 allocation (rolled over 2026-07-06). Short (<=2h) single-GPU job ->
# sandbox tier. VALIDATE the combo before submit:
#   srun --account=cycle2_iit_perets_prj --partition=sandbox --qos=sandbox_spot_320 \
#        --gres=gpu:1 --time=00:05:00 --test-only true
# If your cycle-1 access is still live you can instead use:
#   --partition=compute-gpu --qos=owner_90  (drop --account)  as the old training sbatches did.
#SBATCH --job-name=dump_align_features_recon1pass_cov1
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=sandbox
#SBATCH --qos=sandbox_spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
RUN_DIR="multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

echo "[sbatch] JOB=${SLURM_JOB_ID} host=$(hostname) run=${RUN_DIR}"

# One task, container-wrapped. Extract + UMAP for the whole dataset, then the test split.
srun --ntasks=1 \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTIDESA_DIR} && \
    python -m multimodal_alignment.scripts.dump_alignment_features \
      --run-dir ${RUN_DIR} --fold all  --num-workers 16 --umap-max-points 80000 && \
    python -m multimodal_alignment.scripts.dump_alignment_features \
      --run-dir ${RUN_DIR} --fold test --num-workers 16 --umap-max-points 80000"
RC=$?
echo "[sbatch] exit code: $RC"
exit "$RC"
