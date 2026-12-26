#!/bin/bash
# Label-free FAME twin of cluster/desa.sbatch. DESA vs FAME table: ridge, then MLP probes on the frozen DESA and FAME embeddings (analysis/probe_desa_vs_fame{,_mlp}.py).
# DESA inputs and embeddings are built with analysis/desa_leakfree_setup.py and the external DESA repo
# (src/lightspec_leakfree.py, nn/full_config_leakfree.yaml) into $FAME_DATA/fame_external_leakfree/desa. Array task = probe seed:
#   sbatch --array=0-2 cluster/desa_ssl.sbatch
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=desa_fame_ssl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
if [ "${1:-}" != inner ]; then
  fame_run bash "$R/cluster/desa_ssl.sbatch" inner "${SLURM_ARRAY_TASK_ID:?seed}"
  rc=$?; echo "[desa_fame_ssl] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
cd "$R"; S="$2"
export FAME_ASTROMETRY=1 OMP_NUM_THREADS=15
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
D=$FAME_DATA/fame_external_leakfree/desa; O=$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external; mkdir -p "$O"
A="--desa-dir $D/out/lightspec_2026-12-08 --fame $FAME_OUT/multimodal_alignment/logs/fame_ssl/features_permod/features_test.npz --keys $D/desa_meta_keys.csv --split $D/desa_split.npz --seed $S --device cuda"
C="$O/desa_vs_fame_nolabel_astroall_aircclabels_seed$S.csv"; [ -f "$C" ] || { python3 analysis/probe_desa_vs_fame.py $A --out "$C.part" && mv "$C.part" "$C"; }
C="$O/desa_vs_fame_nolabel_astroall_aircclabels_mlp_seed$S.csv"; [ -f "$C" ] || { python3 analysis/probe_desa_vs_fame_mlp.py $A --out "$C.part" && mv "$C.part" "$C"; }
