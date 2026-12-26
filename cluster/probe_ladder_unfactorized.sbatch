#!/bin/bash
# Probe ladder of the unfactorized arms (vanilla JEPA without / with L_smooth, 3 seeds each), paired draws with the
# FAME curves of cluster/probe_ladder.sbatch abl (same control, seeds and folds). The unfactorized arms have d_res 0,
# so their 256-d shared view is not width-matched: full-latent views only, no baselines.
#   sbatch cluster/probe_ladder.sbatch zi     (once, writes the control's probe_raw_tokens.npz)
#   for S in 0 1 2; do sbatch cluster/probe_ladder_unfactorized.sbatch abl $S; done
#   columns: jepa_vanilla* = unfactorized{,_s2,_s3}, jepa_vanilla_smooth* = unfactorized_smooth{,_s2,_s3}
#   array: 0 catalog (teff,logg,feh)  1 age  2 activity  3 vsini
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=probe_ladder_unfactorized
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 48:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
LOGS="$FAME_OUT/multimodal_alignment/logs"
AGES="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"   # Kepler-gyro age label files used by the published probes
CONTROL=fame
SET="${1:?set: abl}"; SEED="${2:-0}"; EXTRA="${3:-}"   # EXTRA = --quick for a smoke run
case "$SEED" in ''|*[!0-9]*) echo "[fatal] seed must be an integer" >&2; exit 1;; esac
case "$SET" in
  abl) ABL=fame_no_smooth; TWIN=fame_s2
       NAIVE="jepa_vanilla=unfactorized,jepa_vanilla_s2=unfactorized_s2,jepa_vanilla_s3=unfactorized_s3,jepa_vanilla_smooth=unfactorized_smooth,jepa_vanilla_smooth_s2=unfactorized_smooth_s2,jepa_vanilla_smooth_s3=unfactorized_smooth_s3";;
  *) echo "[fatal] unknown set $SET" >&2; exit 1;;
esac
WRAP=""
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) TAG=catalog;    TARGETS="";         CATALOG="teff,logg,feh";;
  1) TAG=age;        TARGETS="age";      CATALOG="";;
  2) TAG=activity;   TARGETS="activity"; CATALOG="";;
  3) TAG=vsini;      TARGETS="vsini";    CATALOG="";;
  *) echo "[fatal] bad array index" >&2; exit 1;;
esac
OUT="${LOGS}/probe_leakfree/${SET}_astroall_pm2/${TAG}_seed${SEED}"
[ -n "$EXTRA" ] && OUT="${OUT}_smoke"   # a --quick run never lands in the real folder
echo "[probe_ladder_unfactorized] JOB=${SLURM_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-0} SET=${SET} TAG=${TAG} seed=${SEED} OUT=${OUT}_naive"
for X in "$CONTROL" "$ABL" "$TWIN" $(echo "${NAIVE}" | tr ',' '\n' | sed 's/^[^=]*=//'); do
  [ -f "${LOGS}/${X}/features_permod/DUMP_DONE" ] || { echo "[FAIL] no features_permod dump for ${X}" >&2; exit 1; }
done
[ -f "${LOGS}/${CONTROL}/probe_raw_tokens.npz" ] || { echo "[FAIL] no probe_raw_tokens.npz in ${CONTROL} (analysis/dump_probe_zi_tokens.py)" >&2; exit 1; }
fame_run bash -lc "cd $R && export FAME_AGES_DIR=${AGES} OMP_NUM_THREADS=16 && python evaluation/run_lc_probe.py --device cuda --zi-run ${CONTROL} --astrometry-view --encoder ablation=${ABL} --encoder seedtwin=${TWIN} ${WRAP} -- --control-run ${CONTROL} --add-encoders ${NAIVE} --targets=${TARGETS} --catalog-targets=${CATALOG} --views full_latent1536,full_latent1792 --seed ${SEED} --no-view-cap --out ${OUT}_naive --no-baselines ${EXTRA}"
RC=$?
echo "[probe_ladder_unfactorized] ${SET} ${TAG} seed ${SEED} exit ${RC} $(date -Is)"
exit "$RC"
