#!/bin/bash
# END-TO-END: fetch every AION modality we actually have, embed all 3 sizes,
# run both probe arms. ONE job, every stage resumable, safe to submit while a
# local run is already partway through.
#
# WHY
#   The published AION-vs-FAME run fed AION Gaia only, justified by an SDSS
#   cross-match of 0.03%. That was a measurement error: SDSS is a SPECTROSCOPIC
#   survey (sparse, colour-selected targets), the Legacy Survey is an IMAGING
#   survey that catalogues everything it detects, and the sample is all-sky TESS
#   (median dec +34.7, 46% below dec +32) not the Kepler field. TRUE Legacy
#   Survey DR10 coverage is 51.9% = 75,237 stars. AION had been running at
#   about half strength.
#
# RESUMABILITY — the whole point of this file
#   Stage 1 cutouts   one npz shard per 500 stars; existing shards are skipped.
#   Stage 2 spectra   skipped entirely if the output npz exists.
#   Stage 3 embed     skipped per model size if that size's npz exists.
#   Stage 4 probe     skipped per arm if that arm's csv exists.
#   So a preemption (spot_320, 4 h PreemptExemptTime) costs at most one in-flight
#   block, and this can be resubmitted freely. Contrast [[eval_fork_deadlock]],
#   where a non-resumable spot job became an infinite requeue loop.
#
# Submit from a LOGIN node (sbatch does not exist inside the container):
#   sbatch cluster/aion_multimodal_all.sbatch
#   sbatch cluster/aion_multimodal_all.sbatch 24        # more cutout workers
#SBATCH --job-name=aion_mm_all
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err

set -uo pipefail
MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
A="${MULTIDESA_DIR}/multimodal_alignment/logs/aion_inputs"
R="${MULTIDESA_DIR}/multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"
WORKERS="${1:-16}"

echo "[sbatch] JOB=${SLURM_JOB_ID}  RESTART=${SLURM_RESTART_COUNT:-0}"
echo "[sbatch] cutout shards already done: $(ls -1 "${A}/ls_cutouts"/cut_*.npz 2>/dev/null | wc -l)/151"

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

    # 🚩 PREFLIGHT: compute nodes do not necessarily have outbound internet.
    # Fail in seconds rather than discovering it hours in. Stages 3-4 are
    # offline, so a failure here is only fatal if stages 1-2 are incomplete.
    NET=0
    python3 - <<'PY' || NET=3
import sys, urllib.request
try:
    r = urllib.request.urlopen('https://www.legacysurvey.org/viewer/', timeout=60)
    print(f'[preflight] legacysurvey.org reachable (status {r.status})')
except Exception as e:
    print(f'[preflight] no egress: {type(e).__name__}: {e}', file=sys.stderr)
    sys.exit(3)
PY

    # ---------- Stage 1: Legacy Survey image cutouts --------------------------
    if [ \"\$NET\" -eq 0 ]; then
      echo \"[\$(date -Is)] === stage 1: cutouts (workers=${WORKERS}) ===\"
      python3 analysis/fetch_ls_cutouts.py --workers ${WORKERS} --block 500
    else
      echo '[stage1] SKIPPED - no egress. Cutouts must be fetched from a host with internet.'
    fi

    # ---------- Stage 2: DESI / SDSS spectra ----------------------------------
    if [ -f \"\$A/aion_spectra.npz\" ]; then
      echo '[stage2] spectra already fetched - skip'
    elif [ \"\$NET\" -eq 0 ]; then
      echo \"[\$(date -Is)] === stage 2: spectra ===\"
      python3 analysis/fetch_aion_spectra.py
    else
      echo '[stage2] SKIPPED - no egress.'
    fi

    # ---------- Stage 3: embeddings, all three sizes --------------------------
    # 🐞 DO NOT set HF_HUB_OFFLINE=1 here. It was set on the first run on the
    # assumption that 'weights are cached'. Only the Gaia and image codecs had
    # ever been downloaded; the SPECTRUM codec had not. Offline mode did not
    # error on the missing download — it built a malformed codec and tripped
    # 'AssertionError: Last encoder dim must match latent_channels' in
    # aion/codecs/spectrum.py, at the LAST 0.1% of stars, discarding 26 minutes
    # of finished image embedding. Codecs are small; let them download.
    export TOKENIZERS_PARALLELISM=false
    # Pre-warm every codec BEFORE the long loop, so a missing one fails in
    # seconds rather than after half an hour of wasted GPU.
    python3 - <<'PY' || echo '[stage3] codec pre-warm FAILED - spectra groups may be skipped'
import torch
from aion.codecs import CodecManager
from aion.modalities import (DESISpectrum, SDSSSpectrum, LegacySurveyImage,
                             GaiaXpBp)
cm = CodecManager(device='cuda' if torch.cuda.is_available() else 'cpu')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
w = torch.linspace(3600, 9800, 7781, device=dev).repeat(2, 1)
for cls in (DESISpectrum, SDSSSpectrum):
    cm.encode(cls(flux=torch.zeros(2, 7781, device=dev),
                  ivar=torch.ones(2, 7781, device=dev),
                  mask=torch.zeros(2, 7781, dtype=torch.bool, device=dev),
                  wavelength=w))
cm.encode(LegacySurveyImage(flux=torch.zeros(2, 3, 96, 96, device=dev),
                            bands=['DES-G', 'DES-R', 'DES-Z']))
cm.encode(GaiaXpBp(value=torch.zeros(2, 55, device=dev)))
print('[stage3] all codecs warm')
PY
    SPEC=''
    [ -f \"\$A/aion_spectra.npz\" ] && SPEC=\"--spectra \$A/aion_spectra.npz\"
    for M in base large xlarge; do
      OUT=\"\$A/aion_\${M}_mm_emb.npz\"
      if [ -f \"\$OUT\" ]; then echo \"[stage3] \$OUT exists - skip\"; continue; fi
      echo \"[\$(date -Is)] === stage 3: embed aion-\$M ===\"
      python3 analysis/run_aion_embeddings.py \
        --table \$A/aion_gaia_table.npz \
        --ls-match \$A/ls_dr10_match.npz \
        --ls-cutouts \$A/ls_cutouts \
        \$SPEC --model polymathic-ai/aion-\$M --batch-size 32 --out \"\$OUT\" \
        || { echo \"[stage3] aion-\$M FAILED\"; continue; }
    done

    # ---------- Stage 4: both probe arms --------------------------------------
    # RESTRICTED is the defensible headline: every arm sees identical stars AND
    # AION sees an identical modality set on all of them. FULL is AION's ceiling
    # on our sample, where 'which modalities were present' is a latent variable
    # correlated with sky position - report it as a ceiling, not a controlled test.
    AIONARGS=''
    for M in base large xlarge; do
      [ -f \"\$A/aion_\${M}_mm_emb.npz\" ] && AIONARGS=\"\$AIONARGS aion_mm_\${M}=\$A/aion_\${M}_mm_emb.npz\"
    done
    [ -f \"\$A/aion_base_emb.npz\" ]   && AIONARGS=\"\$AIONARGS aion_gaia_base=\$A/aion_base_emb.npz\"
    [ -f \"\$A/aion_large_emb.npz\" ]  && AIONARGS=\"\$AIONARGS aion_gaia_large=\$A/aion_large_emb.npz\"
    [ -f \"\$A/aion_xlarge_emb.npz\" ] && AIONARGS=\"\$AIONARGS aion_gaia_xlarge=\$A/aion_xlarge_emb.npz\"
    echo \"[stage4] views:\$AIONARGS\"

    if [ ! -f multimodal_alignment/logs/aion_vs_fame_mm_restricted/aion_vs_fame.csv ]; then
      echo \"[\$(date -Is)] === stage 4a: RESTRICTED (ls+img) ===\"
      python3 analysis/probe_aion_vs_fame.py --aion \$AIONARGS \
        --fame \$R/features/features_test.npz --require ls img --device cuda \
        --out multimodal_alignment/logs/aion_vs_fame_mm_restricted
    else echo '[stage4a] exists - skip'; fi

    if [ ! -f multimodal_alignment/logs/aion_vs_fame_mm_full/aion_vs_fame.csv ]; then
      echo \"[\$(date -Is)] === stage 4b: FULL sample ===\"
      python3 analysis/probe_aion_vs_fame.py --aion \$AIONARGS \
        --fame \$R/features/features_test.npz --device cuda \
        --out multimodal_alignment/logs/aion_vs_fame_mm_full
    else echo '[stage4b] exists - skip'; fi

    echo \"[\$(date -Is)] all stages done\"
  " &
PID=$!
wait "$PID"
RC=$?
echo "[sbatch] exit code: ${RC}"
echo "[sbatch] cutout shards now: $(ls -1 "${A}/ls_cutouts"/cut_*.npz 2>/dev/null | wc -l)/151"
echo "[sbatch] resubmit to resume - finished shards/embeddings/probes are skipped."
exit "${RC}"
