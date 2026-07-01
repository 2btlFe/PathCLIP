#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
# A) true suppression (below uniform 1.0) on just the last 2 layers' attn
VARIANTS[attn_verylate_50]="--attn-region verylate --attn-region-scale 0.50"
VARIANTS[attn_verylate_30]="--attn-region verylate --attn-region-scale 0.30"
VARIANTS[attn_verylate_15]="--attn-region verylate --attn-region-scale 0.15"
VARIANTS[attn_verylate_00]="--attn-region verylate --attn-region-scale 0.0"
# B) same idea but over the last 3 layers instead of 2
VARIANTS[attn_verylate3_50]="--attn-region verylate3 --attn-region-scale 0.50"
VARIANTS[attn_verylate3_30]="--attn-region verylate3 --attn-region-scale 0.30"
VARIANTS[attn_verylate3_15]="--attn-region verylate3 --attn-region-scale 0.15"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r5_${name} policy_results/openai/cityscapes/r5_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r5_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r5_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r5_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r5_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
