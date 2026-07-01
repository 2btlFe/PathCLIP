#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
# A) ffn verylate SUPPRESSION (mirror of what we did for attn)
VARIANTS[ffn_verylate_30]="--ffn-region verylate --ffn-region-scale 0.30"
VARIANTS[ffn_verylate_15]="--ffn-region verylate --ffn-region-scale 0.15"
VARIANTS[ffn_verylate_00]="--ffn-region verylate --ffn-region-scale 0.0"
# B) ffn verylate BOOST (opposite theory: ffn late carries semantic signal, boost it)
VARIANTS[ffn_verylate_150]="--ffn-region verylate --ffn-region-scale 1.50"
VARIANTS[ffn_verylate_200]="--ffn-region verylate --ffn-region-scale 2.00"
# C) both attn AND ffn verylate suppressed together
VARIANTS[both_verylate_30]="--attn-region verylate --attn-region-scale 0.30 --ffn-region verylate --ffn-region-scale 0.30"
VARIANTS[both_verylate_15]="--attn-region verylate --attn-region-scale 0.15 --ffn-region verylate --ffn-region-scale 0.15"
# D) best attn suppress + ffn boost (theory-optimal: attn↓ + ffn↑ in last 2 layers)
VARIANTS[attn_verylate_15_ffn_boost150]="--attn-region verylate --attn-region-scale 0.15 --ffn-region verylate --ffn-region-scale 1.50"
VARIANTS[attn_verylate_15_ffn_boost200]="--attn-region verylate --attn-region-scale 0.15 --ffn-region verylate --ffn-region-scale 2.00"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r6_${name} policy_results/openai/cityscapes/r6_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r6_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r6_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r6_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r6_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
