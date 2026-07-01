#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
VARIANTS[window_early]="--start-layer 0 --end-layer 8 --fusion-additive"
VARIANTS[window_late]="--start-layer 6 --end-layer 11 --fusion-additive"
VARIANTS[attn_only]="--start-layer 4 --end-layer 10 --fusion-additive --fusion-apply-to attn"
VARIANTS[ffn_global_cut]="--fusion-additive --fusion-apply-to none --ffn-scale 0.7"
VARIANTS[ffn_early_cut]="--fusion-additive --fusion-apply-to none --ffn-early-cut 0.5 --ffn-early-cut-end 0.35"
VARIANTS[global_scale_up]="--start-layer 4 --end-layer 10 --fusion-additive --global-scale 1.2"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/sweep_${name} policy_results/openai/cityscapes/sweep_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/sweep_${name} \
    --weight-policy multi_layer_fusion $args > /tmp/voc21_sweep_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/sweep_${name} \
    --weight-policy multi_layer_fusion $args > /tmp/cityscapes_sweep_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
