#!/bin/bash
# Input-matched FAME rows of the external tables: FAME restricted to the largest modality set the baseline reads.
# fame_gaia_astro (vs AION Gaia block, L&B native) on the full external-table sample, fame_lamost_gaia (vs SpecCLIP
# LRS + XP) on the LAMOST-restricted sample; fame_full alongside, for the three FAME model seeds.
#   bash cluster/external_matched.sh <model seed tag: "" | _s2 | _s3> <full|lamost>     (GPU node; FAME_CONTAINER honoured)
set -euo pipefail
S="${1-}"; SET="${2:?full|lamost}"
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"; E=$FAME_DATA/fame_external_leakfree/emb
FAME="$FAME_OUT/multimodal_alignment/logs/fame${S}/features_permod/features_test.npz"
cd "$R"
export PYTHONPATH="$FAME_DATA/pylibs/hfhub_lt2:$R:$FAME_DATA/pylibs/aion" OMP_NUM_THREADS=8
export FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
XV="specclip_xp_enc=$E/specclip_xp_enc_emb.npz specclip_xp_clip=$E/specclip_xp_clip_emb.npz specclip_xp_split=$E/specclip_xp_split_emb.npz lb_mean=$E/lb_mean_emb.npz lb_tokens=$E/lb_tokens_emb.npz"
case "$SET" in
  full)   VIEW="fame_gaia_astro=gaia+astrometry"; EXTRA="";;
  lamost) VIEW="fame_lamost_gaia=lamost+gaia"; EXTRA="--restrict $E/restrict_has_lamost.npz";;
esac
for PROBE in ridge mlp; do for SEED in 0 1 2; do
  TAG=""; [ "$PROBE" = ridge ] || TAG="${PROBE}_"
  CSV="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/external/matched_${SET}_astroall${S}_${TAG}seed${SEED}.csv"
  [ -f "$CSV" ] && continue
  fame_run python3 evaluation/aion_table1.py --fame "$FAME" --fame-astrometry --fame-sub "$VIEW" --aion-dir "$E" \
    --probe "$PROBE" --seed "$SEED" --device cuda --views "${VIEW%%=*},fame_full" --extra-view $XV $EXTRA \
    --out "$CSV.part" && mv "$CSV.part" "$CSV"
done; done
