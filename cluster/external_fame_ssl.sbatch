#!/bin/bash
# Label-free FAME (configs/alignment/ablations/fame_ssl.yaml) rows of the external-model table and the attention-pooling probe,
# same as cluster/external_fame.sbatch. On the stars, folds and draws of
# cluster/external_aion.sbatch (run its inputs and embed steps first).
# FAME reads its astrometry token (--fame-astrometry): fame_full = 7 tokens, 1792-d.
#   sbatch --array=0-2 cluster/external_fame_ssl.sbatch probe [mlp]      one seed per task -> table1_full_nolabel_astroall_[mlp_]seed<S>.csv
#   sbatch --array=0-6 --mem=192G cluster/external_fame_ssl.sbatch attn <seed> gaia_large|mm_large|mm_base [labels]
#     one target per task, one AION token store per job; labels = also the catalogue-label arms (--add-labels)
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=external_fame_ssl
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
  echo "[external_fame_ssl] JOB=${SLURM_JOB_ID:-none} step=${1:?inputs|embed|probe} task=${SLURM_ARRAY_TASK_ID:-0} $(date -Is)"
  fame_run bash "$R/cluster/external_fame_ssl.sbatch" inner "$1" "${SLURM_ARRAY_TASK_ID:-0}" "${2:-}" "${3:-}" "${4:-}"
  rc=$?; echo "[external_fame_ssl] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
cd "$R"; mkdir -p "$E"
export PYTHONPATH="$FAME_DATA/pylibs/hfhub_lt2:$R:$FAME_DATA/pylibs/aion" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=15
# hfhub_lt2: huggingface-hub < 2 (SpecCLIP -> lightning -> transformers refuses 2.x)
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
T="$X/aion_gaia_table.npz"
case "$2" in
probe)
  for SEED in "$3"; do   # one seed per array task
    PROBE="${4:-ridge}"; TAG=""; [ "$PROBE" = ridge ] || TAG="${PROBE}_"
    CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/table1_full_nolabel_astroall_${TAG}seed${SEED}.csv"
    [ -f "$CSV" ] && { echo "[skip] $CSV exists"; continue; }
    python3 evaluation/aion_table1.py --fame "$FAME" --aion-dir "$E" --probe "$PROBE" --seed "$SEED" --device cuda \
      --views fame_full --fame-astrometry \
      --extra-view specclip_xp_enc="$E/specclip_xp_enc_emb.npz" specclip_xp_clip="$E/specclip_xp_clip_emb.npz" specclip_xp_split="$E/specclip_xp_split_emb.npz" \
        lb_mean="$E/lb_mean_emb.npz" lb_tokens="$E/lb_tokens_emb.npz" \
      --out "$CSV.part" && mv "$CSV.part" "$CSV"
  done;;
attn)
  # Learned attention pooling (analysis/b3_attnpool_probe.py), AION Gaia-only and multimodal vs FAME.
  # Array task = target, $4 = probe seed. The eleven --has-aion-from files give the star set of table1_full_seed<S>.csv,
  # so folds and draws are the same. No resume: non-preemptible partition.
  TARGETS=(activity logprot vsini feh age teff logg); TG=${TARGETS[$3]}; SEED="${4:?probe seed}"
  # $5 = one AION store per job (the three stores of the 20k-star targets do not fit in 192G together); FAME columns
  # repeat in every job (same seeds). $6 = labels -> --add-labels, CSVs to attn_astroall_labels/.
  TK=$FAME_DATA/fame_external_leakfree_tok
  case "${5:?gaia_large|mm_large|mm_base}" in gaia_large) TOKF="$X/tok/aion_large_gaia_tok.npz";; mm_large|mm_base) TOKF="$TK/aion_${5#mm_}_mm_tok.npz";; *) exit 2;; esac
  CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/attn_astroall${6:+_labels}/${TG}_${5}_seed${SEED}.csv"; mkdir -p "$(dirname "$CSV")"
  [ -f "$CSV" ] && { echo "[skip] $CSV exists"; exit 0; }
  python3 analysis/b3_attnpool_probe.py --aion aion_$5="$TOKF" \
    --has-aion-from "$E"/aion_{base,large,xlarge}_blk_emb.npz "$E"/aion_{base,large,xlarge}_mm_blk_emb.npz \
      "$E"/specclip_xp_{enc,clip,split}_emb.npz "$E"/lb_{mean,tokens}_emb.npz \
    --fame "$FAME" --fame-astrometry --targets "$TG" --seed "$SEED" --device cuda ${6:+--add-labels} --out "$CSV.part" && mv "$CSV.part" "$CSV";;
esac
