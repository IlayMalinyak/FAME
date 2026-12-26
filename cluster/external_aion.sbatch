#!/bin/bash
# External-model table on all 197,481 sky_v1 test stars: AION-1, SpecCLIP and Leung & Bovy are embedded for the
# test stars, then probed with seeds 0 1 2. --star-ids = the FAME test dump, so every file is already in dump order.
#
#   0. sbatch cluster/fetch_gaia_xp.sbatch                              Gaia XP coefficients (chain, CPU)
#   1. sbatch -c 8 --mem=16G -t 4:00:00 --gres=none cluster/external_aion.sbatch inputs
#        Gaia table, Legacy Survey DR10 match, image cutouts, DESI/SDSS spectra (internet; resumable, resubmit until DONE)
#   2. sbatch --array=0-7 cluster/external_aion.sbatch embed
#        0-2 AION base/large/xlarge Gaia-only, 3-5 the same multimodal, 6 SpecCLIP, 7 Leung & Bovy,
#        8-11 AION per-token stores for the attention probe (see the embed case below)
#   3. sbatch --array=0-2 cluster/external_aion.sbatch probe [mlp]      one seed per task -> table1_full_[mlp_]seed<S>.csv
#   4. sbatch --array=0-6 --mem=192G cluster/external_aion.sbatch attn <seed>   attention pooling, one target per task
# Needs the aion package (and huggingface-hub < 2 for SpecCLIP -> lightning -> transformers) under $FAME_DATA/pylibs,
# the SpecCLIP repo and weights and the astroNN_stars_foundation repo under $FAME_DATA.
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=external_aion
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
FAME="$FAME_OUT/multimodal_alignment/logs/fame/features_permod/features_test.npz"   # star list and order of every external file
if [ "${1:-}" != inner ]; then
  echo "[external_aion] JOB=${SLURM_JOB_ID:-none} step=${1:?inputs|embed|probe} task=${SLURM_ARRAY_TASK_ID:-0} $(date -Is)"
  fame_run bash "$R/cluster/external_aion.sbatch" inner "$1" "${SLURM_ARRAY_TASK_ID:-0}" "${2:-}"
  rc=$?; echo "[external_aion] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
cd "$R"; mkdir -p "$E"
export PYTHONPATH="$FAME_DATA/pylibs/hfhub_lt2:$R:$FAME_DATA/pylibs/aion" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=15
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
T="$X/aion_gaia_table.npz"
case "$2" in
inputs)
  [ -f "$X/gaia_xp_coefficients.npz" ] || { echo "[fatal] step 0 not finished: no $X/gaia_xp_coefficients.npz" >&2; exit 1; }
  [ -f "$T" ] || python3 analysis/build_aion_gaia_table.py --xp "$X/gaia_xp_coefficients.npz" --star-ids "$FAME" --out "$T"
  [ -f "$X/ls_dr10_match.npz" ] || python3 analysis/fetch_legacysurvey_dr10.py --table "$T" --out-dir "$X/ls_dr10_shards" --out "$X/ls_dr10_match.npz"
  python3 analysis/fetch_ls_cutouts.py --match "$X/ls_dr10_match.npz" --out-dir "$X/ls_cutouts" --workers 8 --block 500
  # spectra after the cutouts, so a SPARCL outage does not stop the cutout fetch; poll SPARCL every 10 min (3.5 h), fetch once it answers
  [ -f "$X/aion_spectra.npz" ] || python3 -c "
import requests,time,sys
for i in range(21):
    try: requests.get('https://astrosparcl.datalab.noirlab.edu/api/announcement/',timeout=20).raise_for_status(); print('[sparcl] up after',i*10,'min'); sys.exit(0)
    except Exception as e: print('[sparcl] down',i,type(e).__name__,flush=True); time.sleep(600)
sys.exit(1)"
  [ -f "$X/aion_spectra.npz" ] || python3 analysis/fetch_aion_spectra.py --table "$T" --out "$X/aion_spectra.npz"
  date -Is > "$X/INPUTS_DONE";;
embed)
  [ -f "$X/INPUTS_DONE" ] || { echo "[fatal] step 1 not finished: no $X/INPUTS_DONE" >&2; exit 1; }
  MM="--ls-match $X/ls_dr10_match.npz --ls-cutouts $X/ls_cutouts --spectra $X/aion_spectra.npz"
  SIZES=(base large xlarge)
  case "$3" in
    0|1|2) M=${SIZES[$3]}; O="$E/aion_${M}_blk_emb.npz"
           [ -f "$O" ] || python3 analysis/run_aion_embeddings.py --table "$T" --pool block --model polymathic-ai/aion-$M --batch-size 128 --out "$O";;
    3|4|5) M=${SIZES[$(($3 - 3))]}; O="$E/aion_${M}_mm_blk_emb.npz"
           [ -f "$O" ] || python3 analysis/run_aion_embeddings.py --table "$T" --pool block --model polymathic-ai/aion-$M --batch-size 32 $MM --out "$O";;
    6) TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 analysis/run_specclip_embeddings.py --table "$T" --repo $FAME_DATA/external/SpecCLIP \
         --weights $FAME_DATA/specclip_weights --out-dir "$E";;
    7) python3 analysis/run_leung_bovy_embeddings.py --table "$T" --fame "$FAME" --repo $FAME_DATA/astroNN_stars_foundation \
         --out-dir "$E" --device cuda;;
    # 8: AION-L Gaia-only per-token store for the attention probe. Not resumable: submit on a non-preemptible partition (~43 GB).
    8) O="$X/tok/aion_large_gaia_tok.npz"
       [ -f "$O" ] || python3 analysis/run_aion_embeddings.py --table "$T" --pool ragged --model polymathic-ai/aion-large --batch-size 128 --out "$O";;
    # 9/10/11: multimodal token stores, large, base and xlarge (~165 GB each for large). $4 = output folder (default $X/tok):
    #   sbatch --array=9,10 cluster/external_aion.sbatch embed $FAME_DATA/fame_external_leakfree_tok
    9|10|11) M=large; [ "$3" = 10 ] && M=base; [ "$3" = 11 ] && M=xlarge; O="${4:-$X/tok}/aion_${M}_mm_tok.npz"; mkdir -p "$(dirname "$O")"
       [ -f "$O" ] || python3 analysis/run_aion_embeddings.py --table "$T" --pool ragged --model polymathic-ai/aion-$M --batch-size 32 $MM --out "$O";;
  esac;;
probe)
  for SEED in "$3"; do   # one seed per array task
    PROBE="${4:-ridge}"; TAG=""; [ "$PROBE" = ridge ] || TAG="${PROBE}_"
    CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/table1_full_${TAG}seed${SEED}.csv"
    [ -f "$CSV" ] && { echo "[skip] $CSV exists"; continue; }
    python3 evaluation/aion_table1.py --fame "$FAME" --aion-dir "$E" --probe "$PROBE" --seed "$SEED" --device cuda \
      --views aion_mmblk_base,aion_gaiablk_base,aion_mmblk_large,aion_gaiablk_large,aion_mmblk_xlarge,aion_gaiablk_xlarge,fame_full,fame_gaia,specclip_xp_enc,specclip_xp_clip,specclip_xp_split,lb_mean,lb_tokens \
      --extra-view specclip_xp_enc="$E/specclip_xp_enc_emb.npz" specclip_xp_clip="$E/specclip_xp_clip_emb.npz" specclip_xp_split="$E/specclip_xp_split_emb.npz" \
        lb_mean="$E/lb_mean_emb.npz" lb_tokens="$E/lb_tokens_emb.npz" \
      --out "$CSV.part" && mv "$CSV.part" "$CSV"
  done;;
attn)
  # Learned attention pooling (analysis/b3_attnpool_probe.py), AION-L Gaia-only and multimodal vs FAME.
  # Array task = target, $4 = probe seed. The eleven --has-aion-from files give the star set of table1_full_seed<S>.csv,
  # so folds and draws are the same. No resume: non-preemptible partition.
  TARGETS=(activity logprot vsini feh age teff logg); TG=${TARGETS[$3]}; SEED="${4:?probe seed}"
  CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/attn/${TG}_seed${SEED}.csv"; mkdir -p "$(dirname "$CSV")"
  [ -f "$CSV" ] && { echo "[skip] $CSV exists"; exit 0; }
  python3 analysis/b3_attnpool_probe.py --aion aion_gaia_large="$X/tok/aion_large_gaia_tok.npz" aion_mm_large="$X/tok/aion_large_mm_tok.npz" \
    --has-aion-from "$E"/aion_{base,large,xlarge}_blk_emb.npz "$E"/aion_{base,large,xlarge}_mm_blk_emb.npz \
      "$E"/specclip_xp_{enc,clip,split}_emb.npz "$E"/lb_{mean,tokens}_emb.npz \
    --fame "$FAME" --targets "$TG" --seed "$SEED" --device cuda --out "$CSV.part" && mv "$CSV.part" "$CSV";;
esac
