#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# dual_stream policy: attn and ffn have INDEPENDENT depth profiles.
# Defaults: attn=[6,11] + tail2 x0.15, ffn=[6,11]  <-- matches attn_verylate_15
# Now explore the independent axes unavailable before:

declare -A VARIANTS
# A) sanity check: default dual_stream == attn_verylate_15 (should give 64.09/41.50)
VARIANTS[ds_default]=""

# B) vary attn tail depth (how many final layers to suppress)
VARIANTS[ds_tail1]="--ds-attn-tail 1 --ds-attn-tail-scale 0.15"
VARIANTS[ds_tail3]="--ds-attn-tail 3 --ds-attn-tail-scale 0.15"

# C) vary attn window start (wider attn boost before the tail suppression)
VARIANTS[ds_attn_start4]="--ds-attn-start 4"
VARIANTS[ds_attn_start8]="--ds-attn-start 8"

# D) vary ffn window independently (this was impossible in multi_layer_fusion + region_scale)
VARIANTS[ds_ffn_start4]="--ds-ffn-start 4"   # ffn gets wider early boost
VARIANTS[ds_ffn_end9]="--ds-ffn-end 9"       # ffn window ends earlier (ffn layer10 drops to baseline)

# E) asymmetric window shapes: attn narrow+suppressed, ffn wide
VARIANTS[ds_attn_start8_ffn_start4]="--ds-attn-start 8 --ds-ffn-start 4"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r9_${name} policy_results/openai/cityscapes/r9_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r9_${name} \
    --weight-policy dual_stream $args > /tmp/voc21_r9_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r9_${name} \
    --weight-policy dual_stream $args > /tmp/cityscapes_r9_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
