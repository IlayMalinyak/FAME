#!/bin/bash
# Label-free FAME twin of cluster/specclip.sbatch: SpecCLIP with LAMOST LRS + Gaia XP against label-free FAME, on the sky_v1 test stars that have a LAMOST spectrum
# (--restrict protocol: new folds, same draws for all columns). "both" = column-stacked LRS and XP embeddings of the
# same SpecCLIP head (enc, clip, split), plain and block-scaled. PYTHONPATH adds astropy-healpix, huggingface-hub < 2
# and aion from $FAME_DATA/pylibs.
#   1. J=$(sbatch --parsable cluster/specclip_ssl.sbatch embed)                    LRS embeddings of the test stars
#   2. sbatch -d afterok:$J --array=0-2 cluster/specclip_ssl.sbatch probe [mlp]    array task = probe seed
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=specclip_ssl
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
FAME="$FAME_OUT/multimodal_alignment/logs/fame_ssl/features_permod/features_test.npz"
if [ "${1:-}" != inner ]; then
  echo "[specclip_ssl] JOB=${SLURM_JOB_ID:-none} step=${1:?embed|probe} task=${SLURM_ARRAY_TASK_ID:-0} $(date -Is)"
  fame_run bash "$R/cluster/specclip_ssl.sbatch" inner "$1" "${SLURM_ARRAY_TASK_ID:-0}" "${2:-}"
  rc=$?; echo "[specclip_ssl] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
cd "$R"
export PYTHONPATH="$FAME_DATA/pylibs/ahp:$FAME_DATA/pylibs/hfhub_lt2:$R:$FAME_DATA/pylibs/aion" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=15
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
case "$2" in
embed)
  # master = the table the alignment run reads (configs/alignment/fame.yaml master_path): the same LAMOST obsid FAME sees
  [ -f "$E/specclip_lrs_split_emb.npz" ] || TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 analysis/run_specclip_lrs_embeddings.py \
    --table "$X/aion_gaia_table.npz" --master $FAME_DATA/multimodal/multimodal_df_min2.parquet \
    --repo $FAME_DATA/external/SpecCLIP --weights $FAME_DATA/specclip_weights --out-dir "$E"
  # --restrict file: every target limited to the stars that got an LRS embedding
  python3 -c "
import numpy as np, sys
z = np.load('$E/specclip_lrs_split_emb.npz'); ids = z['star_ids'][z['has_aion'].astype(bool)]
print('[restrict]', len(ids), 'of', len(z['star_ids']), 'test stars have a SpecCLIP LRS embedding')
np.savez('$E/restrict_has_lamost.npz', **{t: ids for t in 'teff logg feh age logprot activity vsini'.split()})";;
probe)
  SEED="$3"; PROBE="${4:-ridge}"; TAG=""; [ "$PROBE" = ridge ] || TAG="${PROBE}_"
  CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/table1_specclip_both_nolabel_astroall_${TAG}seed${SEED}.csv"
  [ -f "$CSV" ] && { echo "[skip] $CSV exists"; exit 0; }
  BV="specclip_both_enc,specclip_both_clip,specclip_both_split"; [ "$PROBE" = ridge ] && BV="$BV,specclip_both_enc_bs,specclip_both_clip_bs,specclip_both_split_bs"   # --views filters concat names too; _bs is a ridge-only arm
  XV=""; for a in xp lrs; do for h in enc clip split; do XV="$XV specclip_${a}_$h=$E/specclip_${a}_${h}_emb.npz"; done; done
  python3 evaluation/aion_table1.py --fame "$FAME" --fame-astrometry --aion-dir "$E" --probe "$PROBE" --seed "$SEED" --device cuda \
    --views aion_gaiablk_large,aion_mmblk_large,fame_full,fame_gaia,specclip_xp_enc,specclip_xp_clip,specclip_xp_split,specclip_lrs_enc,specclip_lrs_clip,specclip_lrs_split,$BV \
    --extra-view $XV --restrict "$E/restrict_has_lamost.npz" \
    --concat specclip_both_enc=specclip_lrs_enc+specclip_xp_enc specclip_both_clip=specclip_lrs_clip+specclip_xp_clip specclip_both_split=specclip_lrs_split+specclip_xp_split \
    --out "$CSV.part" && mv "$CSV.part" "$CSV";;
esac
