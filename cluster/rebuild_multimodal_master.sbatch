#!/bin/bash
# Rebuild the multimodal master crossmatch (multimodal_df_min2.parquet) with the
# TESS gaia_dr3_id dtype fix + the cluster-migration path fix. CPU-only
# pandas/astropy job — runs scripts/rebuild_multimodal_master.py, which verifies
# inputs, backs up the old master, then calls get_dfs(min_modalities=2).
#
# Submit:  sbatch cluster/rebuild_multimodal_master.sbatch
# (Requests a GPU only because compute-gpu is the reliable partition; the job
#  itself is CPU-bound — pure pandas/astropy.)
#SBATCH --job-name=rebuild_multimodal_master
#SBATCH --partition=compute-gpu
#SBATCH --qos=owner_90
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle1_iit_perets_prj:/shared/cycle1_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTIDESA_DIR} && python scripts/rebuild_multimodal_master.py"
RC=$?
echo "[sbatch] rebuild exit code: $RC"
exit "$RC"
