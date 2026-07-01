#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
VARIANTS[a105_f095]="--attn-scale 1.05 --ffn-scale 0.95"
VARIANTS[a095_f105]="--attn-scale 0.95 --ffn-scale 1.05"
VARIANTS[a090_f110]="--attn-scale 0.9 --ffn-scale 1.1"
VARIANTS[a120_f080]="--attn-scale 1.2 --ffn-scale 0.8"
VARIANTS[a100_f110]="--attn-scale 1.0 --ffn-scale 1.1"
VARIANTS[a110_f100]="--attn-scale 1.1 --ffn-scale 1.0"
VARIANTS[a100_f090]="--attn-scale 1.0 --ffn-scale 0.9"
VARIANTS[a090_f100]="--attn-scale 0.9 --ffn-scale 1.0"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/wlscale_${name} policy_results/openai/cityscapes/wlscale_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/wlscale_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_wlscale_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/wlscale_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_wlscale_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
