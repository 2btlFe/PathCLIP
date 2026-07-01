#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
VARIANTS[attn_mid_ffn_late]="--attn-start-layer 4 --attn-end-layer 10 --ffn-start-layer 8 --ffn-end-layer 11 --fusion-additive"
VARIANTS[attn_late_ffn_verylate]="--attn-start-layer 6 --attn-end-layer 11 --ffn-start-layer 8 --ffn-end-layer 11 --fusion-additive"
VARIANTS[attn_late_ffn_narrow_verylate]="--attn-start-layer 6 --attn-end-layer 11 --ffn-start-layer 9 --ffn-end-layer 11 --fusion-additive"
VARIANTS[attn_wide_ffn_late]="--attn-start-layer 2 --attn-end-layer 11 --ffn-start-layer 8 --ffn-end-layer 11 --fusion-additive"
VARIANTS[attn_late_ffn_wide]="--attn-start-layer 6 --attn-end-layer 11 --ffn-start-layer 4 --ffn-end-layer 11 --fusion-additive"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/dualwin_${name} policy_results/openai/cityscapes/dualwin_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/dualwin_${name} \
    --weight-policy multi_layer_fusion $args > /tmp/voc21_dualwin_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/dualwin_${name} \
    --weight-policy multi_layer_fusion $args > /tmp/cityscapes_dualwin_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
