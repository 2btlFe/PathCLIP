#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
# A) push attn_midlate scale further past 0.80
VARIANTS[attn_midlate_25]="--attn-region midlate --attn-region-scale 0.75"
VARIANTS[attn_midlate_30]="--attn-region midlate --attn-region-scale 0.70"
VARIANTS[attn_midlate_35]="--attn-region midlate --attn-region-scale 0.65"
# B) attn_midlate_20 + ffn_mid boost stacked on top
VARIANTS[combo_amidlate20_fmid10]="--attn-region midlate --attn-region-scale 0.80 --ffn-region mid --ffn-region-scale 1.10"
VARIANTS[combo_amidlate20_fmid15]="--attn-region midlate --attn-region-scale 0.80 --ffn-region mid --ffn-region-scale 1.15"
VARIANTS[combo_amidlate20_fmid20]="--attn-region midlate --attn-region-scale 0.80 --ffn-region mid --ffn-region-scale 1.20"
# C) push midlate scale further while also adding ffn_mid boost
VARIANTS[combo_amidlate25_fmid10]="--attn-region midlate --attn-region-scale 0.75 --ffn-region mid --ffn-region-scale 1.10"
# D) ffn boosted on the SAME midlate band instead of mid alone
VARIANTS[ffn_midlate_10]="--ffn-region midlate --ffn-region-scale 1.10"
VARIANTS[combo_amidlate20_fmidlate10]="--attn-region midlate --attn-region-scale 0.80 --ffn-region midlate --ffn-region-scale 1.10"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r4_${name} policy_results/openai/cityscapes/r4_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r4_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r4_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r4_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r4_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
