#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# Key hypothesis: attn window should end EARLIER than ffn window.
# Currently both use end_layer=11 (window_late). We test what happens
# when attn's boost window ends at layer 8/9/10 while ffn stays at 11.
# attn_end_layer=9 -> attn at layers 9,10 naturally drop to c_j=0 -> weight=1.0 (baseline)
# attn_end_layer=8 -> attn at layers 8,9,10 drop to c_j=0 -> weight=1.0

declare -A VARIANTS
# A) attn window ends earlier, ffn stays at 11 (asymmetric depth decay)
VARIANTS[attn_end9]="--attn-end-layer 9"
VARIANTS[attn_end8]="--attn-end-layer 8"
VARIANTS[attn_end7]="--attn-end-layer 7"
# B) attn ends early + ffn window also shortened (test if ffn late matters as much as we think)
VARIANTS[attn_end9_ffn9]="--attn-end-layer 9 --ffn-end-layer 9"
# C) combine asymmetric window with explicit verylate suppression
#    attn_end_layer=9 naturally gets layer9,10 to weight=1.0;
#    add small scale to push them below 1.0 (hybrid: cleaner window + deeper cut)
VARIANTS[attn_end9_vl15]="--attn-end-layer 9 --attn-region verylate --attn-region-scale 0.15"
VARIANTS[attn_end8_vl30]="--attn-end-layer 8 --attn-region verylate --attn-region-scale 0.30"
# D) compare with original verylate_15 + now try attn_start also adjusted
#    to test if earlier layer attn should also differ
VARIANTS[attn_end9_start5]="--attn-start-layer 5 --attn-end-layer 9"
VARIANTS[attn_end9_start7]="--attn-start-layer 7 --attn-end-layer 9"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r8_${name} policy_results/openai/cityscapes/r8_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r8_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r8_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r8_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r8_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
