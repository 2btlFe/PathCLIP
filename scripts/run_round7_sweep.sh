#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# verylate region: layers 9,10
# window_late weight: layer9=3.0, layer10=2.0
# scale >=0.5 keeps ffn >=1.0 (no deletion)
# scale 0.60 -> layer9=1.80, layer10=1.20  (above baseline, mild reduce)
# scale 0.70 -> layer9=2.10, layer10=1.40
# scale 0.80 -> layer9=2.40, layer10=1.60

declare -A VARIANTS
# A) ffn verylate gentle suppression alone (above 1.0 -- safe range)
VARIANTS[ffn_verylate_80]="--ffn-region verylate --ffn-region-scale 0.80"
VARIANTS[ffn_verylate_70]="--ffn-region verylate --ffn-region-scale 0.70"
VARIANTS[ffn_verylate_60]="--ffn-region verylate --ffn-region-scale 0.60"
# B) symmetric: both attn AND ffn reduced together (same scale, all above 1.0)
VARIANTS[both_verylate_80]="--attn-region verylate --attn-region-scale 0.80 --ffn-region verylate --ffn-region-scale 0.80"
VARIANTS[both_verylate_70]="--attn-region verylate --attn-region-scale 0.70 --ffn-region verylate --ffn-region-scale 0.70"
VARIANTS[both_verylate_60]="--attn-region verylate --attn-region-scale 0.60 --ffn-region verylate --ffn-region-scale 0.60"
# C) best attn suppress (0.15) + ffn gentle reduce (asks if mild ffn cut adds anything on top)
VARIANTS[attn15_ffn80]="--attn-region verylate --attn-region-scale 0.15 --ffn-region verylate --ffn-region-scale 0.80"
VARIANTS[attn15_ffn70]="--attn-region verylate --attn-region-scale 0.15 --ffn-region verylate --ffn-region-scale 0.70"
VARIANTS[attn15_ffn60]="--attn-region verylate --attn-region-scale 0.15 --ffn-region verylate --ffn-region-scale 0.60"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r7_${name} policy_results/openai/cityscapes/r7_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r7_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r7_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r7_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r7_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
