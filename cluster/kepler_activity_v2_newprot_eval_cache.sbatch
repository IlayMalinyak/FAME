#!/bin/bash
# Stage 2 for the new-labels Kepler encoder: full-catalog inference (eval) and
# adoption into the MultiLLM encoder cache. Chained after training:
#
#   TRAIN=$(sbatch --parsable cluster/kepler_activity_v2_newprot.sbatch)
#   sbatch --dependency=afterok:$TRAIN cluster/kepler_activity_v2_newprot_eval_cache.sbatch
#
# or standalone once training is done:
#   sbatch cluster/kepler_activity_v2_newprot_eval_cache.sbatch
#   CKPT=/abs/path/to/..._best.pth sbatch cluster/..._eval_cache.sbatch
#
# WHY THIS GENERATES ITS CONFIG. src/kepler.py:1110 stamps the run dir with the
# LAUNCH MINUTE, so the checkpoint path is unknowable at submit time. The stock
# configs/kepler_activity_v2_inference.yaml hardcodes the OLD 2026-05-12-14-24
# checkpoint in TWO places (lines 62 and 74 -- both must agree). This job
# discovers the new checkpoint and writes a derived config instead of editing
# the original, so the existing inference setup keeps working untouched.
#
# The inference config MUST reproduce the training channel layout exactly
# (dims 6, use_meta, meta_labels, same activity_proxy_catalog_path) or the
# features are not comparable.
#
# ── NOTHING IS OVERWRITTEN ────────────────────────────────────────────────────
# The cache dir is {modality}_{sha256(ckpt)[:12]}, and we set modality to
# `kepler_activity_v2_newprot`, so this cannot touch
# kepler_activity_v2_d72d38d4ab60 -- which ~30 alignment configs still point at.
# Repointing those is a separate, deliberate step.
#SBATCH --job-name=kepler_newprot_eval_cache
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA="/home/ilay.kamai/work/MultiDESA"
MULTILLM="/home/ilay.kamai/work/MultiLLM"
EXP="kepler_dualformer_dualvar_no_cov_activity_v2_newprot"
MODALITY="${MODALITY:-kepler_activity_v2_newprot}"
CACHE_ROOT="${CACHE_ROOT:-${MULTILLM}/data/encoder_cache}"

# ---- locate the checkpoint --------------------------------------------------
if [ -n "${CKPT:-}" ]; then
  echo "[eval] CKPT given: ${CKPT}"
else
  # The trainer saves the best checkpoint UNSUFFIXED (..._DoubleInputRegressor.pth);
  # a `_best.pth` is never written. Prefer `_best.pth` if one ever appears, else
  # fall back to the unsuffixed file. (ls -t → newest first.)
  CKPT=$(ls -t ${MULTIDESA}/logs/kepler/20*/${EXP}_DoubleInputRegressor_best.pth \
              ${MULTIDESA}/logs/kepler/20*/${EXP}_DoubleInputRegressor.pth 2>/dev/null | head -n1)
fi
if [ -z "${CKPT:-}" ] || [ ! -f "$CKPT" ]; then
  echo "[eval] FATAL: no ${EXP}_DoubleInputRegressor_best.pth found under ${MULTIDESA}/logs/kepler/20*/"
  echo "[eval]        pass CKPT=/abs/path/... explicitly."
  exit 1
fi
RUN_DIR=$(dirname "$CKPT")
echo "[eval] checkpoint : ${CKPT}"
echo "[eval] run dir    : ${RUN_DIR}"

# Guard: never let this resolve to the OLD encoder's checkpoint.
case "$CKPT" in
  *_newprot_*) : ;;
  *) echo "[eval] FATAL: checkpoint is not a _newprot run -- refusing to proceed"; exit 1 ;;
esac

# ---- derive the inference config -------------------------------------------
INFER_CFG="${RUN_DIR}/kepler_activity_v2_newprot_inference.yaml"
python3 - "$MULTIDESA" "$CKPT" "$INFER_CFG" <<'PY'
import re, sys
multidesa, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
src = f"{multidesa}/configs/kepler_activity_v2_inference.yaml"
s = open(src).read()
# Repoint EVERY checkpoint_path that currently names the old run (lines 62 & 74
# in the stock file -- both are read, and a mismatch silently loads the wrong
# weights for one of the two stages).
n = len(re.findall(r"checkpoint_path:\s*'[^']*2026-05-12-14-24[^']*'", s))
s = re.sub(r"checkpoint_path:\s*'[^']*2026-05-12-14-24[^']*'",
           f"checkpoint_path: '{ckpt}'", s)
s = s.replace("exp_name: 'kepler_dualformer_dualvar_no_cov_activity_v2_infer'",
              "exp_name: 'kepler_dualformer_dualvar_no_cov_activity_v2_newprot_infer'")
assert n >= 1, "no old checkpoint_path found to repoint"
open(out, "w").write(s)
print(f"[eval] wrote {out} (repointed {n} checkpoint_path entries)")
PY
[ -f "$INFER_CFG" ] || { echo "[eval] FATAL: config generation failed"; exit 1; }

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
export MASTER_ADDR=$(scontrol show node "$MASTER_HOST" | grep -oP 'NodeAddr=\K\S+')
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

# ---- STAGE A: full-catalog inference ---------------------------------------
echo; echo "[eval] === STAGE A: full-catalog inference ==="
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,NCCL_DEBUG=WARN \
  bash -lc "torchrun \
    --nnodes=${SLURM_NNODES} \
    --nproc_per_node=\${SLURM_GPUS_ON_NODE:-4} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    ${MULTIDESA}/src/kepler.py ${INFER_CFG} --full_dataset"
RC_A=$?
echo "[eval] stage A exit: ${RC_A}"
[ "$RC_A" -ne 0 ] && { echo "[eval] inference failed -- not adopting into cache"; exit "$RC_A"; }

FEATS=$(ls -t ${RUN_DIR}/*_full_features.npy 2>/dev/null | head -n1)
PREDS=$(ls -t ${RUN_DIR}/*_full_preds.csv 2>/dev/null | head -n1)
echo "[eval] features: ${FEATS:-<missing>}"
echo "[eval] preds   : ${PREDS:-<missing>}"
[ -f "${FEATS:-}" ] && [ -f "${PREDS:-}" ] || { echo "[eval] FATAL: inference outputs missing"; exit 1; }

# ---- STAGE B: adopt into the MultiLLM encoder cache ------------------------
# The stock adopt script hardcodes SRC_ROOT/FEATURES_NPY/PREDS_CSV/CKPT/modality
# (adopt_kepler_activity_v2_features.py:32-38), so it is driven here by env
# instead of being edited.
echo; echo "[eval] === STAGE B: adopt into encoder cache ==="
srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTILLM} && PYTHONPATH=${MULTILLM} python scripts/adopt_kepler_features_generic.py \
      --features '${FEATS}' \
      --preds '${PREDS}' \
      --checkpoint '${CKPT}' \
      --modality '${MODALITY}' \
      --cache-root '${CACHE_ROOT}'"
RC_B=$?
echo "[eval] stage B exit: ${RC_B}"

if [ "$RC_B" -eq 0 ]; then
  echo; echo "[eval] cache written under ${CACHE_ROOT}/${MODALITY}_<sha256[:12]>"
  ls -d ${CACHE_ROOT}/${MODALITY}_* 2>/dev/null
  echo "[eval] the OLD cache kepler_activity_v2_d72d38d4ab60 is untouched."
  echo "[eval] to use the new features, repoint kepler_lc: in an alignment config."
fi
exit "$RC_B"
