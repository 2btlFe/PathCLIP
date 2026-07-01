#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

declare -A VARIANTS
# A) Base window boundary sweep (no region scale) -- find optimal early/late trade-off
#    from the depth-shape alone. Current best: 6-11. Testing wider (include more mid)
#    and narrower (concentrate on very late) windows.
VARIANTS[base_win_4_11]="--start-layer 4 --end-layer 11"
VARIANTS[base_win_5_11]="--start-layer 5 --end-layer 11"
VARIANTS[base_win_7_11]="--start-layer 7 --end-layer 11"
VARIANTS[base_win_8_11]="--start-layer 8 --end-layer 11"
# B) attn_midlate_20 combined with different base window -- tests whether the best
#    region scale (0.80) is robust to changing the depth-shape floor it sits on top of.
VARIANTS[amidlate20_base_4_11]="--start-layer 4 --end-layer 11 --attn-region midlate --attn-region-scale 0.80"
VARIANTS[amidlate20_base_8_11]="--start-layer 8 --end-layer 11 --attn-region midlate --attn-region-scale 0.80"
# C) Explicit early-region attn control on window_late (6-11) base -- directly adjusting
#    the early/late weight ratio without touching the midlate band.
#    attn_early_sup: suppress early attn → push weight further toward late layers.
#    attn_early_boost: lift early attn → more balanced depth curve.
VARIANTS[attn_early_sup20]="--attn-region early --attn-region-scale 0.80"
VARIANTS[attn_early_boost20]="--attn-region early --attn-region-scale 1.20"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r6_${name} policy_results/openai/cityscapes/r6_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r6_${name} \
    --weight-policy multi_layer_fusion --fusion-additive $args > /tmp/voc21_r6_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r6_${name} \
    --weight-policy multi_layer_fusion --fusion-additive $args > /tmp/cityscapes_r6_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
