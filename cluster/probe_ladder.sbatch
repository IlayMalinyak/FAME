#!/bin/bash
# Frozen ridge probe ladders (paper ladder figure, ablation table) on the sky_v1 alignment runs, via evaluation/run_lc_probe.py
# (analysis/probe_lsmooth_learning_curve.py unchanged). Every dump star is sky-test, so the ridge trains and tests inside
# the test sky (no --exclude). Baselines: zi_pca from the control run's probe_raw_tokens.npz (analysis/dump_probe_zi_tokens.py)
# and catalog6 from the dump. Extra view full_latent1792 = the six surveys + the astrometry token.
#   Z=$(sbatch --parsable --array=0 --gres=none cluster/probe_ladder.sbatch zi)
#   for S in 0 1 2; do sbatch -d afterok:$Z cluster/probe_ladder.sbatch abl $S; done
#   sets: abl   control / seedtwin / control_s3 = FAME seeds 1-3; ablation / nosmooth_s2 / nosmooth_s3 = FAME without L_smooth
#         appx  same control / ablation / seedtwin (paired draws) plus permgraph, coordhead25, nores (= no_residual)
#         cka   same control / ablation / seedtwin plus cka10
#   The unfactorized arms are probed by cluster/probe_ladder_unfactorized.sbatch (same draws).
#   array: 0 catalog (teff,logg,feh)  1 age  2 activity  3 vsini  4 catalog 50k rung (full latent only; not needed with --no-view-cap)
# Every view runs to the largest n the labels allow (--no-view-cap).
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=probe_ladder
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
SET="${1:?set: zi | abl | appx | cka}"; SEED="${2:-0}"; EXTRA="${3:-}"   # EXTRA = --quick for a smoke run
case "$SEED" in ''|*[!0-9]*) echo "[fatal] seed must be an integer" >&2; exit 1;; esac
NAIVE=""
case "$SET" in
  abl)    ABL=fame_no_smooth; TWIN=fame_s2
          ADD="control_s3=fame_s3,nosmooth_s2=fame_no_smooth_s2,nosmooth_s3=fame_no_smooth_s3";;
  appx)   ABL=fame_no_smooth; TWIN=fame_s2
          ADD="permgraph=permgraph,coordhead25=coordhead25,nores=no_residual";;
  cka)    ABL=fame_no_smooth; TWIN=fame_s2
          ADD="cka10=cka10";;
  zi)     ZI="${LOGS}/${CONTROL}/probe_raw_tokens.npz"; [ -f "$ZI" ] && { echo "[skip] $ZI exists"; exit 0; }
          fame_run bash -lc "cd $R && export NUMPY_MADVISE_HUGEPAGE=0 && python analysis/dump_probe_zi_tokens.py --run-dir ${LOGS}/${CONTROL} --features ${LOGS}/${CONTROL}/features_permod/features_test.npz --out ${ZI}.part.npz && mv ${ZI}.part.npz ${ZI}"
          exit $?;;
  *) echo "[fatal] unknown set $SET" >&2; exit 1;;
esac
VIEWS=shared64,full_latent1536,full_latent1792; WRAP=""
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) TAG=catalog;    TARGETS="";         CATALOG="teff,logg,feh";;
  1) TAG=age;        TARGETS="age";      CATALOG="";;
  2) TAG=activity;   TARGETS="activity"; CATALOG="";;
  3) TAG=vsini;      TARGETS="vsini";    CATALOG="";;
  4) TAG=catalog50k; TARGETS="";         CATALOG="teff,logg,feh"; VIEWS=full_latent1536,full_latent1792; WRAP="--min-n 50000 --max-n 50000";;
  *) echo "[fatal] bad array index" >&2; exit 1;;
esac
OUT="${LOGS}/probe_leakfree/${SET}_astroall/${TAG}_seed${SEED}"
[ -n "$EXTRA" ] && OUT="${OUT}_smoke"   # a --quick run never lands in the real folder
echo "[probe_ladder] JOB=${SLURM_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-0} SET=${SET} TAG=${TAG} seed=${SEED} OUT=${OUT}"
echo "[probe_ladder] control=${CONTROL} ablation=${ABL} seedtwin=${TWIN} add=${ADD:-none} naive=${NAIVE:-none}"
for X in "$CONTROL" "$ABL" "$TWIN" $(echo "${ADD},${NAIVE}" | tr ',' '\n' | sed 's/^[^=]*=//'); do
  [ -f "${LOGS}/${X}/features_permod/DUMP_DONE" ] || { echo "[FAIL] no features_permod dump for ${X}" >&2; exit 1; }
done
[ -f "${LOGS}/${CONTROL}/probe_raw_tokens.npz" ] || { echo "[FAIL] no probe_raw_tokens.npz in ${CONTROL} (analysis/dump_probe_zi_tokens.py)" >&2; exit 1; }
run() {  # $1 = views, $2 = --add-encoders value, $3 = out dir, $4 = extra probe flags
  # NUMPY_MADVISE_HUGEPAGE=0: kernel huge-page compaction can make large NumPy allocations take minutes
  fame_run bash -lc "cd $R && export FAME_AGES_DIR=${AGES} OMP_NUM_THREADS=16 NUMPY_MADVISE_HUGEPAGE=0 && python evaluation/run_lc_probe.py --device cuda --zi-run ${CONTROL} --astrometry-view --encoder ablation=${ABL} --encoder seedtwin=${TWIN} ${WRAP} -- --control-run ${CONTROL} ${2:+--add-encoders $2} --targets=${TARGETS} --catalog-targets=${CATALOG} --views $1 --seed ${SEED} --no-view-cap --out $3 $4 ${EXTRA}"
}
run "$VIEWS" "$ADD" "$OUT" ""; RC=$?
echo "[probe_ladder] ${SET} ${TAG} seed ${SEED} exit ${RC} $(date -Is)"
exit "$RC"
