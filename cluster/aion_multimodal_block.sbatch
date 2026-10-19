#!/bin/bash
# BLOCK-POOLED AION embeddings + probes — the measurement that decides whether
# "extra modalities make AION worse" is real or a readout artifact.
#
# WHY THIS IS NOT OPTIONAL
#   Under --pool mean the multimodal embedding is dominated by whichever
#   modality has the most TOKENS, and the image has 576 against Gaia's 116:
#       gaia only        116 tokens, Gaia = 100%   median d  =  0
#       + LS scalars     128 tokens, Gaia =  90.6%          d = -0.023
#       + image          704 tokens, Gaia =  16.5%          d = -0.124
#       + image+spectrum 977 tokens, Gaia =  11.9%
#   The degradation tracks the Gaia token FRACTION almost exactly, which is the
#   signature of pooling dilution, not of a worse representation. --pool block
#   averages within each survey block and concatenates, so 576 image tokens
#   cannot swamp 116 Gaia ones. Only then is the comparison meaningful.
#   🚩 Do NOT publish the mean-pooled "images make AION worse" number without
#   this run.
#
# WHAT IT PRODUCES
#   Per size: a Gaia-only block embedding AND an all-modality block embedding,
#   so each size is its OWN paired control (same model, same stars, same
#   pooling — only the modality set differs).
#
# RESUMABLE: every embedding and every probe arm is skipped if its output
# exists, so resubmit freely after a spot preemption.
#
# Submit from a LOGIN node:
#   sbatch cluster/aion_multimodal_block.sbatch
#SBATCH --job-name=aion_mm_block
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err

set -uo pipefail
MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
A="${MULTIDESA_DIR}/multimodal_alignment/logs/aion_inputs"
R="${MULTIDESA_DIR}/multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"

echo "[sbatch] JOB=${SLURM_JOB_ID}  RESTART=${SLURM_RESTART_COUNT:-0}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

cleanup() { echo "[$(date -Is)] [sbatch] SIGTERM -> PID=$PID"; kill -TERM "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; exit 0; }
trap cleanup SIGTERM

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}
    A='${A}'; R='${R}'
    export TOKENIZERS_PARALLELISM=false

    # 🐞 NEVER set HF_HUB_OFFLINE=1 here. On the first run it was set on the
    # assumption weights were cached; only the Gaia and image codecs were, and
    # offline mode did not error on the missing SPECTRUM codec — it built a
    # malformed one and asserted at the LAST 0.1% of stars, discarding 26 min of
    # finished work. Pre-warm instead, so a missing codec fails in seconds.
    python3 - <<'PY' || echo '[warm] codec pre-warm FAILED'
import torch
from aion.codecs import CodecManager
from aion.modalities import DESISpectrum, SDSSSpectrum, LegacySurveyImage, GaiaXpBp
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
cm = CodecManager(device=dev)
w = torch.linspace(3600, 9800, 7781, device=dev).repeat(2, 1)
for cls in (DESISpectrum, SDSSSpectrum):
    cm.encode(cls(flux=torch.zeros(2, 7781, device=dev),
                  ivar=torch.ones(2, 7781, device=dev),
                  mask=torch.zeros(2, 7781, dtype=torch.bool, device=dev),
                  wavelength=w))
cm.encode(LegacySurveyImage(flux=torch.zeros(2, 3, 96, 96, device=dev),
                            bands=['DES-G', 'DES-R', 'DES-Z']))
cm.encode(GaiaXpBp(value=torch.zeros(2, 55, device=dev)))
print('[warm] all codecs ready')
PY

    # ---------- Gaia-only block embeddings (the paired control) --------------
    for M in base large xlarge; do
      OUT=\"\$A/aion_\${M}_blk_emb.npz\"
      [ -f \"\$OUT\" ] && { echo \"[gaia-blk] \$M exists - skip\"; continue; }
      echo \"[\$(date -Is)] === gaia-only block: aion-\$M ===\"
      python3 analysis/run_aion_embeddings.py --table \$A/aion_gaia_table.npz \
        --pool block --model polymathic-ai/aion-\$M --batch-size 128 \
        --out \"\$OUT\" || echo \"[gaia-blk] \$M FAILED\"
    done

    # ---------- All-modality block embeddings --------------------------------
    for M in base large xlarge; do
      OUT=\"\$A/aion_\${M}_mm_blk_emb.npz\"
      [ -f \"\$OUT\" ] && { echo \"[mm-blk] \$M exists - skip\"; continue; }
      echo \"[\$(date -Is)] === all-modality block: aion-\$M ===\"
      python3 analysis/run_aion_embeddings.py --table \$A/aion_gaia_table.npz \
        --ls-match \$A/ls_dr10_match.npz --ls-cutouts \$A/ls_cutouts \
        --spectra \$A/aion_spectra.npz --pool block \
        --model polymathic-ai/aion-\$M --batch-size 32 \
        --out \"\$OUT\" || echo \"[mm-blk] \$M FAILED\"
    done

    # ---------- Probes: each size is its own paired control ------------------
    V=''
    for M in base large xlarge; do
      [ -f \"\$A/aion_\${M}_mm_blk_emb.npz\" ] && V=\"\$V aion_mmblk_\${M}=\$A/aion_\${M}_mm_blk_emb.npz\"
      [ -f \"\$A/aion_\${M}_blk_emb.npz\" ]    && V=\"\$V aion_gaiablk_\${M}=\$A/aion_\${M}_blk_emb.npz\"
    done
    echo \"[probe] views:\$V\"
    [ -z \"\$V\" ] && { echo '[probe] no embeddings - abort'; exit 1; }

    if [ ! -f multimodal_alignment/logs/aion_vs_fame_blk_restricted/aion_vs_fame.csv ]; then
      echo \"[\$(date -Is)] === probe RESTRICTED (ls+img) ===\"
      python3 analysis/probe_aion_vs_fame.py --aion \$V \
        --fame \$R/features/features_test.npz --require ls img --device cuda \
        --out multimodal_alignment/logs/aion_vs_fame_blk_restricted
    fi
    if [ ! -f multimodal_alignment/logs/aion_vs_fame_blk_full/aion_vs_fame.csv ]; then
      echo \"[\$(date -Is)] === probe FULL ===\"
      python3 analysis/probe_aion_vs_fame.py --aion \$V \
        --fame \$R/features/features_test.npz --device cuda \
        --out multimodal_alignment/logs/aion_vs_fame_blk_full
    fi
    echo \"[\$(date -Is)] all done\"
  " &
PID=$!
wait "$PID"
RC=$?
echo "[sbatch] exit code: ${RC}"
ls -la "${A}"/aion_*blk*.npz 2>/dev/null
echo "[sbatch] resubmit to resume - finished embeddings/probes are skipped."
exit "${RC}"
