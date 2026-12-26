#!/bin/bash
# Spectra generation (normalising flow conditioned on FAME tokens), after cluster/flow_tokens.sbatch.
#   sbatch cluster/flow.sbatch <run folder name> <apogee|galah> data          # once per survey (spectra + split do not depend on the arm)
#   sbatch cluster/flow.sbatch <run folder name> <apogee|galah> cond          # once per run, needs <run>/abundance_raw_tokens.npz
#   sbatch cluster/flow.sbatch <run folder name> <apogee|galah> train <full|both|params>
#   split = sky split (FAME_SKY_SPLIT), so "test" is sky-test; condition = cond_ladder.npy: concat [shared | residual] of
#   the 5 other surveys + the astrometry token (6 x 256); arms: full (latent only), both (latent + parameters), params.
#   min-medflux 0.90; GALAH parameters teff,logg,feh,alpha (APOGEE teff,logg,feh). Spectra arrays live once in
#   $FAME_DATA/flow_leakfree and are symlinked into each run. SMOKE=1: 20,000 stars, 1 epoch, separate data folder, tag _smoke.
# Figures: analysis/plot_flow_final_figs.py --only dust and multimodal_alignment/analysis/flow_plot_single.py --target galah|apogee
#   (FLOW_RUN_DIR=<run dir>, FINAL_FIGS_DIR=<output folder>).
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=flow
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
RUN="$FAME_OUT/multimodal_alignment/logs/${1:?run folder name}"; T="${2:?apogee|galah}"; STAGE="${3:?data|cond|train}"; MODE="${4:-}"
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then D=$FAME_DATA/flow_leakfree/smoke/flow_$T; NMAX=20000; EPOCHS=1; PFX=smoke_; else D=$FAME_DATA/flow_leakfree/flow_$T; NMAX=0; EPOCHS=60; PFX=; fi
[ "$T" = galah ] && { PCOLS=teff,logg,feh,alpha; S=a; } || { PCOLS=teff,logg,feh; S=k; }
F="$RUN/flow_$T"
case "$STAGE" in
  data)  CMD="mkdir -p $D && python -m multimodal_alignment.generative.build_flow_data --target $T --n-max $NMAX --out-dir $D" ;;
  cond)  CMD="mkdir -p $F && ln -sf $D/* $F/ && python -m multimodal_alignment.generative.build_flow_cond --target $T --layout ladder --out-name cond_ladder.npy" ;;
  train) CMD="python -m multimodal_alignment.generative.flow_apogee --target $T --tag _${PFX}${S}${MODE:?mode} --data-dir $F --cond-mode $MODE --cond-file cond_ladder.npy --min-medflux 0.90 --param-cols $PCOLS --epochs $EPOCHS --batch-size 64 --depth 8 --dim 384 --cal-val 800 --n-samples 32" ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "[flow] $(date -Is) run=$1 target=$T stage=$STAGE mode=$MODE smoke=$SMOKE"; echo "[flow] $CMD"
fame_run bash -lc "cd $R && export FAME_SKY_SPLIT=$FAME_OUT/cache_splits/sky_v1 FLOW_RUN_DIR=$RUN && $CMD"
RC=$?; echo "[flow] exit $RC $(date -Is)"; exit "$RC"
