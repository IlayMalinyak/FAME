#!/bin/bash
# FAME alignment on the frozen encoder caches, sky_v1 split: density (once) -> train (auto-resume: resubmit after a
# timeout) -> test-fold feature dump -> scorecards.
#   sbatch cluster/train_fame.sbatch                  the adopted model (configs/alignment/fame.yaml)
#   sbatch cluster/train_fame.sbatch <stem>           fame_no_smooth, or any stem in configs/alignment/ablations/
#                                                     (fame_s2, fame_s3, fame_no_smooth_s2, fame_no_smooth_s3, permgraph,
#                                                     coordhead25, no_residual, cka10, fame_ssl, unfactorized{,_s2,_s3},
#                                                     unfactorized_smooth{,_s2,_s3})
#   sbatch cluster/train_fame.sbatch <stem> density   density + eps only, then print the train count and stop
#   sbatch cluster/train_fame.sbatch <stem> score     dump + scorecards only (training already finished)
#   multi-GPU: sbatch --gres=gpu:4 cluster/train_fame.sbatch <stem>   (one rank per GPU)
# Needs the six caches of cluster/encode_caches.sbatch (paths in the config). Run dir: $FAME_OUT/multimodal_alignment/logs/<stem>.
# Every arm has the same train stars, so all share one density file. Density as published: q with --eps-rule batch8nn,
# then the count-10 eps written by scripts/alpha1_density_set_eps.py.
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=train_fame
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=100G
#SBATCH -t 24:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
if [ "${1:-}" != inner ]; then
  echo "[train_fame] JOB=${SLURM_JOB_ID:-none} $(date -Is)"
  fame_run bash "$R/cluster/train_fame.sbatch" inner "${1:-fame}" "${2:-}"
  rc=$?; echo "[train_fame] exit ${rc} $(date -Is)"; exit $rc
fi
set -e
ARM="$2"
CFG="$R/configs/alignment/${ARM}.yaml"; [ -f "$CFG" ] || CFG="$R/configs/alignment/ablations/${ARM}.yaml"
[ -f "$CFG" ] || { echo "[fatal] no config for ${ARM} in configs/alignment/ or configs/alignment/ablations/" >&2; exit 1; }
EXP="${ARM}"; RD="$FAME_OUT/multimodal_alignment/logs/${EXP}"
D0="$FAME_OUT/multimodal_alignment/labeled_datasets/smooth_density_fame.npz"; D="${D0%.npz}_count10eps.npz"
mkdir -p "$(dirname "$D0")"
cd "$R"
export FAME_SKIP_POST_EVAL=1 FAME_SKY_SPLIT="$FAME_OUT/cache_splits/sky_v1"
[ -f "$D0" ] || python3 -m multimodal_alignment.scripts.precompute_smooth_density --config "$CFG" --out "$D0" --eps-rule batch8nn
[ -f "$D" ] || python3 scripts/alpha1_density_set_eps.py --src "$D0" --rule count10
mkdir -p "$RD"
python3 - "$CFG" "$D" "$RD/config_resolved.yaml" <<'PY'
import os, sys, json, yaml, numpy as np
c = yaml.safe_load(os.path.expandvars(open(sys.argv[1]).read())); m = json.load(open(sys.argv[2][:-4] + ".json"))
if "smooth_density_path" in c["alignment"]:   # absent in the unfactorized arm without L_smooth: no density
    assert c["alignment"]["smooth_density_path"].endswith(sys.argv[2].rsplit("/", 1)[1])
    c["alignment"]["smooth_eps"] = float(np.load(sys.argv[2])["eps"])
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
print(f"[eps] count-10 eps {c['alignment'].get('smooth_eps', float('nan')):.9f} (published run 0.013861418); train stars in the density {m['n_reference']:,} (published 290,360)")
PY
[ "${3:-}" = density ] && exit 0
CK="${RD}/latest_checkpoint.pt"
NG=$(nvidia-smi -L | wc -l); RUN="python3"   # more than one GPU: one rank per GPU, the trainer reads RANK / WORLD_SIZE
[ "$NG" -gt 1 ] && RUN="python3 -m torch.distributed.run --nproc_per_node=$NG --master_port=$((29500 + ${SLURM_JOB_ID:-0} % 1000))"
[ "${3:-}" = score ] || $RUN -m multimodal_alignment.training.train_alignment --option vicreg --config "${RD}/config_resolved.yaml" \
  --exp-name "${EXP}" $([ -f "$CK" ] && echo "--resume $CK")
python3 multimodal_alignment/scripts/dump_alignment_features.py --run-dir "${RD}" --fold test --save-per-modality \
  --no-umap --num-workers 0 --out-dir "${RD}/features_permod" && date -Is > "${RD}/features_permod/DUMP_DONE"
case "$ARM" in unfactorized*) exit 0;; esac   # no shared/residual split to score in the unfactorized arms
SC="$FAME_OUT/multimodal_alignment/logs/scorecards"; mkdir -p "$SC"
python3 evaluation/b_tokens.py --run "${EXP}" --out "${SC}/tokens_${ARM}.npz" --ids-from "${EXP}/features_permod/features_test.npz" \
  --exclude none --raw-out "${SC}/raw_features_${ARM}.npz"
python3 evaluation/scorecard.py --tokens "${SC}/tokens_${ARM}.npz" --raw "${SC}/raw_features_${ARM}.npz" --labels-from "${RD}/features_permod/features_test.npz" --name "${ARM}" --predictors "${RD}/best_checkpoint.pt"
python3 evaluation/scorecard.py --tokens "${SC}/tokens_${ARM}.npz" --raw "${SC}/raw_features_${ARM}.npz" --labels-from "${RD}/features_permod/features_test.npz" --name "${ARM}_rawtok"  # same tokens without the predictor
