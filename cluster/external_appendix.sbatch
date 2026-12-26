#!/bin/bash
# Appendix blocks of the external comparison on the sky_v1 test stars (fair-comparison table, joint vs separate AION
# passes). Same stars, folds, draws and FAME view (fame_full with the astrometry token) as cluster/external_fame.sbatch.
#   sbatch cluster/external_appendix.sbatch lsonly                 AION large without Gaia tokens
#   sbatch --array=0-2 cluster/external_appendix.sbatch pca64      ridge after PCA to k=64, FAME vs AION Gaia-only x 3 sizes
#   sbatch --array=0-2 cluster/external_appendix.sbatch addlabels  catalogue labels as extra probe inputs, age and activity
#   sbatch --array=0-2 cluster/external_appendix.sbatch addlabels_mlp   the same with the MLP probe
#   sbatch --array=0-2 cluster/external_appendix.sbatch separate   AION large joint vs separate vs Gaia-only (after lsonly)
# Array task = probe seed (0 1 2, as in the main external table).
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=external_appx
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
X=$FAME_DATA/fame_external_leakfree; E="$X/emb"
FAME="$FAME_OUT/multimodal_alignment/logs/fame/features_permod/features_test.npz"
if [ "${1:-}" != inner ]; then
  echo "[external_appx] JOB=${SLURM_JOB_ID:-none} step=${1:?lsonly|pca64|addlabels|addlabels_mlp|separate} task=${SLURM_ARRAY_TASK_ID:-0} $(date -Is)"
  fame_run bash "$R/cluster/external_appendix.sbatch" inner "$1" "${SLURM_ARRAY_TASK_ID:-0}" "${2:-}"
  rc=$?; echo "[external_appx] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
cd "$R"
export PYTHONPATH="$FAME_DATA/pylibs/hfhub_lt2:$R:$FAME_DATA/pylibs/aion" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=15
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
SEED="$3"; OUT="${APPX_OUT:-$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/appendix}"; mkdir -p "$OUT"
GAIA3=aion_gaiablk_base,aion_gaiablk_large,aion_gaiablk_xlarge
probe() {  # $1 = csv tag, rest = extra flags of aion_table1.py
  CSV="$OUT/$1_seed${SEED}.csv"; shift
  [ -f "$CSV" ] && { echo "[skip] $CSV exists"; return 0; }
  python3 evaluation/aion_table1.py --fame "$FAME" --fame-astrometry --aion-dir "$E" --probe ridge \
    --seed "$SEED" --device cuda "$@" ${APPX_EXTRA:-} --out "$CSV.part" && mv "$CSV.part" "$CSV"
}
case "$2" in
lsonly)
  O="$E/aion_large_lsonly_blk_emb.npz"
  [ -f "$O" ] || python3 analysis/run_aion_embeddings.py --table "$X/aion_gaia_table.npz" --ls-match "$X/ls_dr10_match.npz" \
    --ls-cutouts "$X/ls_cutouts" --spectra "$X/aion_spectra.npz" --no-gaia --pool block --model polymathic-ai/aion-large --batch-size 32 --out "$O";;
pca64)     probe pca64 --pca 64 --views "fame_full,$GAIA3";;
addlabels) probe addlabels --add-labels --targets age,activity --views "fame_full,$GAIA3";;
addlabels_mlp) probe addlabels_mlp --add-labels --probe mlp --targets age,activity --views "fame_full,$GAIA3";;  # the later --probe wins
separate)  probe separate --views aion_mmblk_large,aion_sepblk_large,aion_gaiablk_large;;
*) echo "unknown step $2" >&2; exit 2;;
esac
