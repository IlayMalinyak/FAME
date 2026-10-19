#!/bin/bash
#SBATCH --job-name=encode_full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --partition=l40s-shared
#SBATCH --qos=12h_4g
#SBATCH -t 12:00:00
#SBATCH --output=/home/users/ilay.kamai/athena/logs/%x_%j.out
#SBATCH --error=/home/users/ilay.kamai/athena/logs/%x_%j.err

set -euo pipefail

export APPTAINER_BIND="$PRJ_WORKSPACE,work:/data"

MULTILLM_DIR="/rg/perets_prj/ilay.kamai/MultiLLM"
CACHE_ROOT="${MULTILLM_DIR}/data/encoder_cache"

# Encode full LAMOST (~5M spectra) then full APOGEE (~500K spectra)
# Uses chunked memmap inference to avoid OOM on large catalogs
# TESS has its own sbatch: cluster/encode_tess.sbatch
srun --ntasks=1 \
  --container=/apps/apptainer/images/pytorch/latest/torch2.7-tf2.20-cu128.sif \
  bash -lc "cd ${MULTILLM_DIR} && python -m src.data.encode \
    --modality all \
    --full-dataset \
    --cache-root ${CACHE_ROOT} \
    --batch-size 128 \
    --device cuda:0"

PLOT_OUT="${MULTILLM_DIR}/plots/encoder"

# Generate diagnostic plots (mmap-backed, no GPU needed)
for MODALITY in lamost_full apogee_full; do
  srun --ntasks=1 \
    --container=/apps/apptainer/images/pytorch/latest/torch2.7-tf2.20-cu128.sif \
    bash -lc "cd ${MULTILLM_DIR} && python -m src.data.plot_encoder_features \
      --modality ${MODALITY} \
      --cache-root ${CACHE_ROOT} \
      --output-dir ${PLOT_OUT}/${MODALITY} \
      --skip-umap"
done
