#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -A PUSH
PUSH[a085_f100]="--attn-scale 0.85 --ffn-scale 1.0"
PUSH[a080_f100]="--attn-scale 0.80 --ffn-scale 1.0"
PUSH[a100_f115]="--attn-scale 1.0 --ffn-scale 1.15"
PUSH[a100_f120]="--attn-scale 1.0 --ffn-scale 1.20"
PUSH[a090_f105]="--attn-scale 0.90 --ffn-scale 1.05"
PUSH[a085_f110]="--attn-scale 0.85 --ffn-scale 1.10"

declare -A REGION
for region in early mid late; do
  for mag in 05 10 15 20; do
    mag_dec="0.${mag}"
    attn_scale=$(python3 -c "print(1.0 - $mag_dec)")
    ffn_scale=$(python3 -c "print(1.0 + $mag_dec)")
    REGION[attn_${region}_${mag}]="--attn-region ${region} --attn-region-scale ${attn_scale}"
    REGION[ffn_${region}_${mag}]="--ffn-region ${region} --ffn-region-scale ${ffn_scale}"
  done
done

run_one() {
  local name="$1" args="$2"
  mkdir -p policy_results/openai/voc21/wlx_${name} policy_results/openai/cityscapes/wlx_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/wlx_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_wlx_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/wlx_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_wlx_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
}

for name in "${!PUSH[@]}"; do
  run_one "$name" "${PUSH[$name]}"
done
for name in "${!REGION[@]}"; do
  run_one "$name" "${REGION[$name]}"
done
echo "ALL DONE"
