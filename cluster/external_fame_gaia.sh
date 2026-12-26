#!/bin/bash
# FAME-gaia rows of the external table: fame_gaia (with the astrometry token) on the full external-table sample.
# Same call as the probe step of cluster/external_fame.sbatch, --views fame_gaia only (same stars, folds, draws).
#   bash cluster/external_fame_gaia.sh     (GPU node; FAME_CONTAINER honoured)
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"; E=$FAME_DATA/fame_external_leakfree/emb
FAME="$FAME_OUT/multimodal_alignment/logs/fame/features_permod/features_test.npz"
cd "$R"
export PYTHONPATH="$FAME_DATA/pylibs/hfhub_lt2:$R:$FAME_DATA/pylibs/aion" OMP_NUM_THREADS=8
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
for PROBE in ridge mlp; do for SEED in 0 1 2; do
  TAG=""; [ "$PROBE" = ridge ] || TAG="${PROBE}_"
  CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/table1_full_astroall_famegaia_${TAG}seed${SEED}.csv"
  [ -f "$CSV" ] && continue
  fame_run python3 evaluation/aion_table1.py --fame "$FAME" --aion-dir "$E" --probe "$PROBE" --seed "$SEED" --device cuda \
    --views fame_gaia --fame-astrometry \
    --extra-view specclip_xp_enc="$E/specclip_xp_enc_emb.npz" specclip_xp_clip="$E/specclip_xp_clip_emb.npz" specclip_xp_split="$E/specclip_xp_split_emb.npz" \
      lb_mean="$E/lb_mean_emb.npz" lb_tokens="$E/lb_tokens_emb.npz" \
    --out "$CSV.part" && mv "$CSV.part" "$CSV"
done; done
