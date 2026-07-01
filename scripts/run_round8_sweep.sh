#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

declare -A VARIANTS
# ── Experiment 1: early plateau(0-3)=10 + steep falloff ─────────────────────
# User hypothesis: early layers carry the key signal; boost them high,
# then cut late layers (high L1 norm but poor text-alignment) aggressively.
# attn-start-layer=3 (plateau covers j=0-3), attn-end-layer=12 (window=9 → 1+9=10).
# FFN stays at default window_late (6-11).
#
# v1: midlate(j=4-10)×0.30 → cliff at j=4: 10→2.7, gradual to j=10=0.9
VARIANTS[early_steep_v1]="--attn-start-layer 3 --attn-end-layer 12 --attn-region midlate --attn-region-scale 0.30"
# v3: late(j=7-10)×0.33 → j=4-6 ramp 9→7, cliff at j=7: 7→2.0, j=10=1.0
VARIANTS[early_steep_v3]="--attn-start-layer 3 --attn-end-layer 12 --attn-region late --attn-region-scale 0.33"

# ── Experiment 2: LN normalization before path aggregation ───────────────────
# Normalize each path delta with the last block's LN before weighted sum,
# then re-normalize the aggregated sum. This directly addresses the L1-norm
# imbalance: late-layer paths are larger in magnitude but lower in text-alignment,
# so normalizing to equal scale before combining removes the spurious norm bias.
# Tested in three settings:
#   (a) uniform policy + LN normalize: baseline test of LN normalization alone
#   (b) window_late + LN normalize: does LN help on top of our best depth shape?
#   (c) attn_midlate_20 + LN normalize: combine region scale + LN normalization
VARIANTS[ln_norm_uniform]="--path-ln-normalize"
VARIANTS[ln_norm_wlate]="--path-ln-normalize"
VARIANTS[ln_norm_amidlate20]="--path-ln-normalize --attn-region midlate --attn-region-scale 0.80"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  # ln_norm_wlate uses window_late base; ln_norm_uniform has no weight policy
  if [ "$name" = "ln_norm_uniform" ]; then
    policy_args=""
  else
    policy_args="--weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive"
  fi
  mkdir -p policy_results/openai/voc21/r8_${name} policy_results/openai/cityscapes/r8_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r8_${name} \
    $policy_args $args > /tmp/voc21_r8_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r8_${name} \
    $policy_args $args > /tmp/cityscapes_r8_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
