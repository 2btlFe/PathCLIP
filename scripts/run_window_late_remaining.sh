#!/bin/bash
cd "$(dirname "$0")/.."

WL_ARGS="--weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive"

DATASETS=(
  "ade20k:cfg_ade20k.py"
  "voc20:cfg_voc20.py"
  "coco_object:cfg_coco_object.py"
  "context59:cfg_context59.py"
  "context60:cfg_context60.py"
)

for entry in "${DATASETS[@]}"; do
  ds="${entry%%:*}"
  cfg="${entry##*:}"
  mkdir -p policy_results/openai/${ds}/window_late
  echo "=== launching window_late: $ds ==="
  python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/openai/${ds}/window_late \
    ${WL_ARGS} \
    > /tmp/${ds}_window_late.log 2>&1
  miou=$(python3 -c "
import json, glob
files = sorted(glob.glob('policy_results/openai/${ds}/window_late/*/*.json'))
if files:
    d = json.load(open(files[-1]))
    print(f\"{d['mIoU']:.2f}\")
else:
    print('N/A')
" 2>/dev/null)
  echo "  $ds window_late mIoU=$miou"
done
echo "ALL DONE"
