#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
VARIANTS[text_align_add]="--weight-policy text_align --text-align-additive"
VARIANTS[discriminability_add]="--weight-policy discriminability --discriminability-additive"
VARIANTS[spatial_variance_add]="--weight-policy spatial_variance --spatial-variance-additive"
VARIANTS[locality_semantic_gap]="--weight-policy locality_semantic_gap"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/${name} policy_results/openai/cityscapes/${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/${name} \
    $args > /tmp/voc21_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/${name} \
    $args > /tmp/cityscapes_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
