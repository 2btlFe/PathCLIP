#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
VARIANTS[sharp_separated]="--attn-center 0.4 --attn-sigma 0.25 --ffn-center 0.75 --ffn-sigma 0.25"
VARIANTS[wide]="--attn-center 0.5 --attn-sigma 0.4 --ffn-center 0.7 --ffn-sigma 0.35"
VARIANTS[very_separated]="--attn-center 0.3 --attn-sigma 0.3 --ffn-center 0.9 --ffn-sigma 0.3"
VARIANTS[narrow_default]="--attn-center 0.5 --attn-sigma 0.2 --ffn-center 0.6 --ffn-sigma 0.2"
VARIANTS[shift_later]="--attn-center 0.55 --attn-sigma 0.3 --ffn-center 0.85 --ffn-sigma 0.3"
VARIANTS[shift_earlier_attn]="--attn-center 0.35 --attn-sigma 0.3 --ffn-center 0.6 --ffn-sigma 0.3"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/dual_bell_${name} policy_results/openai/cityscapes/dual_bell_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/dual_bell_${name} \
    --weight-policy dual_bell $args > /tmp/voc21_dual_bell_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/dual_bell_${name} \
    --weight-policy dual_bell $args > /tmp/cityscapes_dual_bell_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
