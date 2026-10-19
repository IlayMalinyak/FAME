#!/bin/bash
# Embed our stars with AION-1 using EVERY modality it has for them, all 3 sizes.
#
# WHY THIS EXISTS
#   The published AION-vs-FAME run fed AION Gaia only, justified by an SDSS
#   cross-match of 0.03%. That was a measurement error: SDSS is a SPECTROSCOPIC
#   survey, the Legacy Survey is an IMAGING survey, and the sample is all-sky
#   TESS (median dec +34.7) not the Kepler field. TRUE Legacy Survey DR10
#   coverage is 51.9% (75,237 stars). See analysis/fetch_legacysurvey_dr10.py.
#
# WHY SBATCH
#   The image modality is 576 tokens/star against 116 for the whole Gaia block,
#   so the xlarge (3.1B) pass over the image-covered stars is the one run here
#   that is genuinely long. The fetchers do NOT belong here — they need outbound
#   internet, which compute nodes may not have; run those on a login node.
#
# RESUMABILITY
#   Coarse but real: each size is skipped if its output npz already exists, so a
#   preempted+requeued job re-runs at most one size. spot_320 is preemptible and
#   PreemptExemptTime is 4h, which comfortably covers a single size.
#
#SBATCH --job-name=aion_mm_embed
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=/shared/cycle2_iit_perets_prj/logs/%x-%j.out
#SBATCH --error=/shared/cycle2_iit_perets_prj/logs/%x-%j.err
#SBATCH --open-mode=append
#SBATCH --container-image=docker://nvcr.io/nvidia/pytorch:25.10-py3
#SBATCH --container-mounts=/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/cycle2_iit_perets_prj

set -euo pipefail
cd /home/ilay.kamai/work/MultiDESA
A=multimodal_alignment/logs/aion_inputs

# Weights and codecs come from the HF cache under $HOME — no egress needed, and
# we assert that rather than discovering it 10 minutes in.
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cleanup() { echo "[$(date -Is)] SIGTERM -> $PID"; kill -TERM "$PID" 2>/dev/null; wait "$PID"; exit 0; }
trap cleanup SIGTERM

for M in base large xlarge; do
    OUT=$A/aion_${M}_mm_emb.npz
    if [ -f "$OUT" ]; then
        echo "[skip] $OUT already exists"
        continue
    fi
    echo "[$(date -Is)] === aion-$M ==="
    # batch 32: an image-bearing star carries 704 tokens (116 Gaia + 12 LS
    # scalars + 576 image), ~5.5x the Gaia-only budget.
    python3 analysis/run_aion_embeddings.py \
        --table $A/aion_gaia_table.npz \
        --ls-match $A/ls_dr10_match.npz \
        --ls-cutouts $A/ls_cutouts \
        --spectra $A/aion_spectra.npz \
        --model polymathic-ai/aion-$M \
        --batch-size 32 \
        --out "$OUT" &
    PID=$!
    wait $PID
done

echo "[$(date -Is)] all sizes done"
ls -la $A/aion_*_mm_emb.npz
