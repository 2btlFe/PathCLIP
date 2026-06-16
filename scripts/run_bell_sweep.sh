#!/usr/bin/env bash
# Bell policy hyperparameter sweep across all datasets
# Usage:
#   GPU=0 bash scripts/run_bell_sweep.sh  # runs GPU-0 datasets
#   GPU=1 bash scripts/run_bell_sweep.sh  # runs GPU-1 datasets

set -euo pipefail

GPU=${GPU:-0}
BASE_DIR="policy_results_bell"

# Bell variants: "center sigma"
BELL_VARIANTS=(
  "0.4 0.3"
  "0.5 0.2"
  "0.5 0.3"
  "0.6 0.2"
  "0.6 0.3"
  "0.6 0.4"
  "0.7 0.3"
)

# Dataset split
if [ "$GPU" = "0" ]; then
  DATASETS=("voc21:cfg_voc21.py" "voc20:cfg_voc20.py" "context59:cfg_context59.py" "context60:cfg_context60.py")
else
  DATASETS=("ade20k:cfg_ade20k.py" "coco_stuff164k:cfg_coco_stuff164k.py" "coco_object:cfg_coco_object.py")
fi

for ds_cfg in "${DATASETS[@]}"; do
  DS="${ds_cfg%%:*}"
  CFG="${ds_cfg##*:}"
  for variant in "${BELL_VARIANTS[@]}"; do
    CENTER=$(echo $variant | awk '{print $1}')
    SIGMA=$(echo $variant | awk '{print $2}')
    TAG="bell_c${CENTER}_s${SIGMA}"
    OUT="${BASE_DIR}/openai/${DS}/${TAG}"
    mkdir -p "$OUT"
    if [ -f "${OUT}/results.txt" ]; then
      echo "SKIP  $DS/$TAG"
      continue
    fi
    echo "RUN   $DS/$TAG  [GPU $GPU]"
    CUDA_VISIBLE_DEVICES=$GPU python eval.py \
      --config "configs/${CFG}" \
      --weight-policy bell \
      --bell-center "$CENTER" \
      --bell-sigma  "$SIGMA" \
      --work-dir    "$OUT"
    echo "DONE  $DS/$TAG"
  done
done
