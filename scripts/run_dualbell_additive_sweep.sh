#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A VARIANTS
VARIANTS[default_additive]="--dual-bell-additive --attn-center 0.5 --attn-sigma 0.3 --ffn-center 0.6 --ffn-sigma 0.3 --dual-bell-attn-boost 1.0 --dual-bell-ffn-boost 1.0"
VARIANTS[narrow_separated]="--dual-bell-additive --attn-center 0.4 --attn-sigma 0.2 --ffn-center 0.8 --ffn-sigma 0.2 --dual-bell-attn-boost 1.5 --dual-bell-ffn-boost 1.5"
VARIANTS[strong_boost]="--dual-bell-additive --attn-center 0.5 --attn-sigma 0.3 --ffn-center 0.7 --ffn-sigma 0.3 --dual-bell-attn-boost 2.0 --dual-bell-ffn-boost 2.0"
VARIANTS[ffn_late_narrow]="--dual-bell-additive --attn-center 0.5 --attn-sigma 0.3 --ffn-center 0.9 --ffn-sigma 0.2 --dual-bell-attn-boost 1.0 --dual-bell-ffn-boost 2.0"
VARIANTS[window_late_like]="--dual-bell-additive --attn-center 0.7 --attn-sigma 0.35 --ffn-center 0.8 --ffn-sigma 0.3 --dual-bell-attn-boost 1.5 --dual-bell-ffn-boost 1.5"
VARIANTS[asym_ffn_boost]="--dual-bell-additive --attn-center 0.6 --attn-sigma 0.3 --ffn-center 0.6 --ffn-sigma 0.3 --dual-bell-attn-boost 1.0 --dual-bell-ffn-boost 2.0"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/dbadd_${name} policy_results/openai/cityscapes/dbadd_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/dbadd_${name} \
    --weight-policy dual_bell $args > /tmp/voc21_dbadd_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/dbadd_${name} \
    --weight-policy dual_bell $args > /tmp/cityscapes_dbadd_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
