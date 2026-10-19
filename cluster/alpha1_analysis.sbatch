#!/bin/bash
# alpha=1 study — Task 5 geometry analyses for ONE arm (or the baseline harness),
# every measurement through the EXISTING code paths, unchanged:
#
#   sbatch cluster/alpha1_analysis.sbatch <ABS RUN_DIR> [ARM_LABEL]
#
#   RUN_DIR   = an arm's run dir (after scripts/alpha1_build_harness.py has
#               symlinked the three sample-defining s1 files into it), or the
#               baseline harness dir  ..._pat60_s1_alpha1_baseline_harness
#   ARM_LABEL = eps_a0 | eps_a1 | eps_a1_uni | baseline   (default: derived)
#
# Runs, in order (one GPU, ~40 min total; the suite alone is ~22 min):
#   1. analysis.fourier_suite.run_all  (all 7 tasks)  -> <RUN>/latent_geometry/fourier_suite/
#        Task 1 native R2_Toep(Teff) + nulls, Task 2 eigenmodes/nodes/eigenvalues
#        (quantization), Task 4 arclength reparametrisation, Task 7 [Fe/H].
#   2. analysis/plot_shared_money.py     -> <RUN>/latent_geometry/alpha1_figs/money_<arm>.png
#        (the headline native R2_Toep on the 46k clean-MS slice; value in the log)
#   3. analysis/plot_fourier_layers.py --coords teff,logg,feh
#        -> <RUN>/latent_geometry/alpha1_figs/fig_fourier_layers*.png + .csv
#        (per-survey-block raw / shared / residual R2_Toep + node ladders)
#   4. analysis.alpha1.gaussianity_arms  -> <STUDY_OUT>/summary_<arm>.csv
#        (PC1/PC2 excess kurtosis on the common tiers, unchanged analyse())
#   5. multimodal_alignment.scripts.dump_alignment_features --fold test
#        --save-per-modality -> <RUN>/features/ + features_permod/   (probe input)
#
# The baseline goes through the identical commands via its harness dir, so the
# study table never quotes a published number.
#SBATCH --job-name=alpha1_analysis
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:50:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail
MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
RUN_DIR="${1:-${RUN_DIR:-}}"
[ -n "$RUN_DIR" ] || { echo "[sbatch] FATAL: pass the run dir as \$1" >&2; exit 1; }
[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: no such dir $RUN_DIR" >&2; exit 1; }
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
REL="${RUN_DIR#${MULTIDESA_DIR}/}"
NAME="$(basename "$RUN_DIR")"
ARM="${2:-}"
if [ -z "$ARM" ]; then
  case "$NAME" in
    *_alpha1_baseline_harness) ARM=baseline;;
    *_alpha1_eps_a1_uni)       ARM=eps_a1_uni;;
    *_alpha1_eps_a1)           ARM=eps_a1;;
    *_alpha1_eps_a0)           ARM=eps_a0;;
    *) echo "[sbatch] FATAL: cannot derive ARM from $NAME; pass it as \$2" >&2; exit 1;;
  esac
fi
STUDY_OUT="${MULTIDESA_DIR}/multimodal_alignment/logs/alpha1_study"
FIGS="${RUN_DIR}/latent_geometry/alpha1_figs"
mkdir -p "$STUDY_OUT" "$FIGS"

# symlink the three sample-defining s1 files into an ARM run dir (no-op for
# the baseline harness / when already linked; never overwrites a real file)
if [ "$ARM" != "baseline" ]; then
  (cd "$MULTIDESA_DIR" && python3 scripts/alpha1_build_harness.py --arms "$ARM") | sed 's/^/[harness] /'
fi
for f in best_checkpoint.pt binarity_raw_tokens_v3.npz \
         binarity_unified_flex_sigbal/predictions/predictions_zi_xgb.csv \
         anomaly/overactive_wave1/candidates.csv; do
  [ -e "${RUN_DIR}/${f}" ] || { echo "[sbatch] FATAL: missing ${REL}/${f} (run scripts/alpha1_build_harness.py)" >&2; exit 1; }
done
if [ -f "${RUN_DIR}/latent_geometry/fourier_suite/results.md" ] && [ "${OVERWRITE:-0}" != "1" ]; then
  echo "[sbatch] FATAL: ${REL}/latent_geometry/fourier_suite/results.md exists; OVERWRITE=1 to redo" >&2; exit 1
fi

echo "[sbatch] JOB=${SLURM_JOB_ID:-none} ARM=${ARM} RUN_DIR=${REL} STUDY_OUT=${STUDY_OUT}"
echo "[sbatch] checkpoint: $(readlink -f "${RUN_DIR}/best_checkpoint.pt") ($(date -r "${RUN_DIR}/best_checkpoint.pt" -Is))"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}
    export PYTHONPATH='${MULTIDESA_DIR}'
    export FOURIER_RUN_DIR='${REL}'
    export FINAL_FIGS_DIR='${FIGS}'
    export GAUSSIANITY_OUT='${STUDY_OUT}/gaussianity'
    rc=0
    echo '[1/5] fourier suite'
    python -c \"import analysis.fourier_suite.config as c; assert str(c.RUN_DIR)=='${REL}', c.RUN_DIR; print('[check] FOURIER_RUN_DIR ->', c.RUN_DIR)\" || exit 1
    python -m analysis.fourier_suite.run_all --tasks 1,2,3,4,5,6,7; echo \"[fourier] exit: \$?\"
    echo '[2/5] money plot'
    python analysis/plot_shared_money.py --run-dir '${REL}' --out-name 'money_${ARM}.png' --title-suffix ' [${ARM}]' 2>&1 | tee '${FIGS}/money_${ARM}.log'; echo \"[money] exit: \${PIPESTATUS[0]}\"
    echo '[3/5] layer figures teff/logg/feh'
    python analysis/plot_fourier_layers.py --run-dir '${REL}' --coords teff,logg,feh --title-suffix ' [${ARM}]'; echo \"[layers] exit: \$?\"
    echo '[4/5] gaussianity (unchanged analyse())'
    python -m analysis.alpha1.gaussianity_arms --run-dir '${REL}' --arm '${ARM}'; echo \"[gauss] exit: \$?\"
    echo '[5/5] feature dump for the probe'
    python -m multimodal_alignment.scripts.dump_alignment_features --run-dir '${REL}' --fold test --num-workers 8 --no-umap --save-per-modality; echo \"[features] exit: \$?\"
  "
RC=$?
echo "[sbatch] exit code: ${RC}"
echo "[sbatch] outputs: ${REL}/latent_geometry/{fourier_suite,alpha1_figs}  ${STUDY_OUT}/gaussianity/summary_${ARM}.csv  ${REL}/features/"
exit "${RC}"
