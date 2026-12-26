#!/bin/bash
# Encoder caches of the label-free (FAME-SSL) encoders: checkpoints in .../results/leakfree_nolabel, caches <survey>_leakfree_nolabel_*.
#
#   sbatch cluster/encode_caches_ssl.sbatch gaia|apogee|galah|kepler|tess
#   sbatch --gres=gpu:4 --cpus-per-task=60 --mem=400G cluster/encode_caches_ssl.sbatch lamost   (5.1M spectra)
#
# Spectra: encoder_cache_pipeline/src/data/encode.py --full-dataset with configs/encoders/<survey>_leakfree_nolabel_inference.yaml (every row
# of the catalogue, all sides). Light curves: scripts/encode_lc_leakfree.py (192-d physics z, mean over windows).
# FAME_SKY_SPLIT stays unset here on purpose: the galah loader would drop the buffer rows, and the features do not
# depend on the split (SNR is a loss weight only).
# Output: $FAME_DATA/MultiLLM/data/encoder_cache/<survey>_leakfree_*_<sha256[:12] of the checkpoint>/
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=fame_encode_ssl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=100G
#SBATCH -t 24:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
S="${1:?gaia | apogee | galah | lamost | kepler | tess}"
CACHE_ROOT="$FAME_DATA/MultiLLM/data/encoder_cache"
NGPU="${SLURM_GPUS_ON_NODE:-1}"
echo "[encode] JOB=${SLURM_JOB_ID:-none} survey=${S} host=$(hostname) gpus=${NGPU} $(date -Is)"
case "$S" in
  kepler|tess)
    CMD="cd $R && python3 scripts/encode_lc_leakfree.py ${S} --variant nolabel --cache-root ${CACHE_ROOT}" ;;
  gaia|apogee|galah|lamost)
    MOD="$S"; [ "$S" = galah ] && MOD=galah_abund
    CMD="cd $R/encoder_cache_pipeline && export PYTHONPATH=$R/encoder_cache_pipeline:$R && torchrun --standalone --nnodes=1 --nproc_per_node=${NGPU} -m src.data.encode --modality ${MOD} --full-dataset --batch-size 256 --cache-root ${CACHE_ROOT} --config $R/configs/encoders/${S}_leakfree_nolabel_inference.yaml --cache-prefix ${S}_leakfree_nolabel_full" ;;
  *) echo "[fatal] unknown survey ${S}" >&2; exit 1 ;;
esac
fame_run bash -lc "export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && nvidia-smi -L && ${CMD}"
RC=$?
echo "[encode] ${S} exit ${RC} $(date -Is)"
ls -d ${CACHE_ROOT}/${S}_leakfree_* 2>/dev/null
exit $RC
