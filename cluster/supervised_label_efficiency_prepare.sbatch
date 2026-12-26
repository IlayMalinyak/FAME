#!/bin/bash
# Supervised end-to-end arm of the probe ladder (probe_leakfree/abl_astroall), every target at every rung. Step 1 of 2.
# Per stream (array 0 catalog, 1 age, 2 activity, 3 vsini):
#   (a) re-run the ladder's first probe call (cluster/probe_ladder.sbatch, set abl, probe seed 0) with
#       --dump-subsamples --dump-only: the exact training stars of every (target, n, draw), no ridge fitted;
#   (b) build the raw-input master over every star in that dump (label-independent).
# Probe flags must stay identical to the ladder's or the draws differ (shared RNG stream).
#   sbatch cluster/supervised_label_efficiency_prepare.sbatch
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=sup_le_prep
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
LOGS="$FAME_OUT/multimodal_alignment/logs"
AGES="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
CONTROL=fame; ABL=fame_no_smooth; TWIN=fame_s2
ADD="control_s3=fame_s3,nosmooth_s2=fame_no_smooth_s2,nosmooth_s3=fame_no_smooth_s3"
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) TAG=catalog;  TARGETS="";         CATALOG="teff,logg,feh";;
  1) TAG=age;      TARGETS="age";      CATALOG="";;
  2) TAG=activity; TARGETS="activity"; CATALOG="";;
  3) TAG=vsini;    TARGETS="vsini";    CATALOG="";;
  *) echo "[fatal] bad array index" >&2; exit 1;;
esac
SWEEP="${LOGS}/supervised_label_efficiency/sky_astroall"; mkdir -p "$SWEEP"
SUB="${SWEEP}/probe_subsamples_${TAG}_seed0.npz"; PM="${SWEEP}/probeset_master_${TAG}.parquet"
fame_run bash -lc "set -uo pipefail; cd $R && export FAME_AGES_DIR=${AGES} OMP_NUM_THREADS=16 && \
    python evaluation/run_lc_probe.py --device cuda --zi-run ${CONTROL} --astrometry-view --encoder ablation=${ABL} --encoder seedtwin=${TWIN} -- --control-run ${CONTROL} --add-encoders ${ADD} --targets=${TARGETS} --catalog-targets=${CATALOG} --views shared64,full_latent1536,full_latent1792 --seed 0 --no-view-cap --out ${SWEEP}/dump_${TAG} --dump-subsamples ${SUB} --dump-only && \
    python evaluation/dump_ids_to_split.py ${SUB} ${PM}.split.parquet && python -m multimodal_alignment.baselines.build_training_master --split ${PM}.split.parquet --out ${PM} --fold-col fold_full --min-modalities 0"
RC=$?; echo "[sup_le_prep] ${TAG} exit ${RC} $(date -Is)"; exit "$RC"
