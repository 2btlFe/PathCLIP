#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A POLICIES
POLICIES[text_align]="text_align"
POLICIES[discriminability]="discriminability"
POLICIES[spatial_variance]="spatial_variance"
POLICIES[scale_adaptive]="scale_adaptive"

for name in "${!POLICIES[@]}"; do
  policy="${POLICIES[$name]}"
  mkdir -p policy_results/openai/voc21/adaptive_${name} policy_results/openai/cityscapes/adaptive_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/adaptive_${name} \
    --weight-policy $policy > /tmp/voc21_adaptive_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/adaptive_${name} \
    --weight-policy $policy > /tmp/cityscapes_adaptive_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
