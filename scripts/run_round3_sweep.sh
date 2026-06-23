#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
# A) push attn_late further past 0.20
VARIANTS[attn_late_25]="--attn-region late --attn-region-scale 0.75"
VARIANTS[attn_late_30]="--attn-region late --attn-region-scale 0.70"
VARIANTS[attn_late_35]="--attn-region late --attn-region-scale 0.65"
# B) combined mid+late region scaled together (new 'midlate' region)
VARIANTS[attn_midlate_10]="--attn-region midlate --attn-region-scale 0.90"
VARIANTS[attn_midlate_15]="--attn-region midlate --attn-region-scale 0.85"
VARIANTS[attn_midlate_20]="--attn-region midlate --attn-region-scale 0.80"
# C) combine best attn-region tweak with best ffn-region tweak together
VARIANTS[combo_alate20_fmid20]="--attn-region late --attn-region-scale 0.80 --ffn-region mid --ffn-region-scale 1.20"
VARIANTS[combo_alate20_fmid15]="--attn-region late --attn-region-scale 0.80 --ffn-region mid --ffn-region-scale 1.15"
VARIANTS[combo_alate15_fmid20]="--attn-region late --attn-region-scale 0.85 --ffn-region mid --ffn-region-scale 1.20"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r3_${name} policy_results/openai/cityscapes/r3_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r3_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r3_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r3_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r3_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
