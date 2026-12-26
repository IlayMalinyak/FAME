#!/bin/bash
# Leung & Bovy in its native setting: all five of its non-label inputs (bprp, jh, jk, g_fakemag, logebv; 29 BP + 29 RP
# coefficients + 5 inputs) on the sky_v1 test stars. Same star set, folds and draws as cluster/external_aion.sbatch; only
# the new L&B views are fitted (lb_tokens and fame_full repeat as a check). The L&B columns do not depend on FAME.
#   F=$(sbatch --parsable --gres=none -c 8 --mem=16G -t 4:00:00 cluster/leung_bovy.sbatch fetch)   internet, CPU
#   J=$(sbatch --parsable -d afterok:$F cluster/leung_bovy.sbatch embed)
#   sbatch -d afterok:$J --array=0-2 cluster/leung_bovy.sbatch probe [mlp]                                              array task = probe seed
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=lb_native
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
X=$FAME_DATA/fame_external_leakfree; E="$X/emb"; N="$E/lb_native5"
FAME="$FAME_OUT/multimodal_alignment/logs/fame/features_permod/features_test.npz"
if [ "${1:-}" != inner ]; then
  echo "[lb_native] JOB=${SLURM_JOB_ID:-none} step=${1:?fetch|embed|probe} task=${SLURM_ARRAY_TASK_ID:-0} $(date -Is)"
  fame_run bash "$R/cluster/leung_bovy.sbatch" inner "$1" "${SLURM_ARRAY_TASK_ID:-0}" "${2:-}"
  rc=$?; echo "[lb_native] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
cd "$R"; mkdir -p "$N"
export PYTHONPATH="$R" OMP_NUM_THREADS=15 DUST_DIR=$FAME_DATA/dust_maps
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
T="$X/aion_gaia_table.npz"
case "$2" in
fetch)
  [ -f "$X/lb_native_inputs.npz" ] || python3 analysis/fetch_lb_native_inputs.py --table "$T" --out "$X/lb_native_inputs.npz"
  [ -f "$X/lb_ebv.npz" ] || python3 analysis/fetch_lb_ebv.py --table "$T" --out "$X/lb_ebv.npz";;
embed)
  [ -f "$N/lb_tokens_emb.npz" ] || python3 analysis/run_leung_bovy_embeddings.py --table "$T" --fame "$FAME" --repo $FAME_DATA/astroNN_stars_foundation \
    --out-dir "$N" --device cuda --native "$X/lb_native_inputs.npz" --ebv "$X/lb_ebv.npz" --n-coeff 29;;
probe)
  SEED="$3"; PROBE="${4:-ridge}"; TAG=""; [ "$PROBE" = ridge ] || TAG="${PROBE}_"
  CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/table1_lbnative_${TAG}seed${SEED}.csv"
  [ -f "$CSV" ] && { echo "[skip] $CSV exists"; exit 0; }
  python3 evaluation/aion_table1.py --fame "$FAME" --aion-dir "$E" --probe "$PROBE" --seed "$SEED" --device cuda \
    --views fame_full,lb_tokens,lb5_mean,lb5_tokens \
    --extra-view lb_tokens="$E/lb_tokens_emb.npz" lb5_mean="$N/lb_mean_emb.npz" lb5_tokens="$N/lb_tokens_emb.npz" \
    --out "$CSV.part" && mv "$CSV.part" "$CSV";;
esac
