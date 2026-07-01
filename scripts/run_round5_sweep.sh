#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

declare -A VARIANTS
# A) ffn suppression (scale<1.0) in late/midlate band, on top of attn_midlate_20 -- opposite
#    direction from round4's ffn boosts, which all hurt. Tests whether ffn's late-band signal
#    is actively competing with attn's and suppressing it helps attn_midlate dominate cleaner.
VARIANTS[combo_amidlate20_flate_sup10]="--attn-region midlate --attn-region-scale 0.80 --ffn-region late --ffn-region-scale 0.90"
VARIANTS[combo_amidlate20_flate_sup20]="--attn-region midlate --attn-region-scale 0.80 --ffn-region late --ffn-region-scale 0.80"
VARIANTS[combo_amidlate20_fmidlate_sup10]="--attn-region midlate --attn-region-scale 0.80 --ffn-region midlate --ffn-region-scale 0.90"
VARIANTS[combo_amidlate20_fmidlate_sup20]="--attn-region midlate --attn-region-scale 0.80 --ffn-region midlate --ffn-region-scale 0.80"
# B) independently shift the attn base window (depth-shape floor) earlier/later while keeping
#    ffn base window fixed at 6-11, attn_midlate_20 region scale on top.
VARIANTS[amidlate20_attnwin_5_11]="--attn-region midlate --attn-region-scale 0.80 --attn-start-layer 5 --attn-end-layer 11"
VARIANTS[amidlate20_attnwin_7_11]="--attn-region midlate --attn-region-scale 0.80 --attn-start-layer 7 --attn-end-layer 11"
# C) independently shift the ffn base window earlier/later while keeping attn base window
#    fixed at 6-11, attn_midlate_20 region scale on top.
VARIANTS[amidlate20_ffnwin_4_10]="--attn-region midlate --attn-region-scale 0.80 --ffn-start-layer 4 --ffn-end-layer 10"
VARIANTS[amidlate20_ffnwin_8_11]="--attn-region midlate --attn-region-scale 0.80 --ffn-start-layer 8 --ffn-end-layer 11"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/r5_${name} policy_results/openai/cityscapes/r5_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py --work-dir ./policy_results/openai/voc21/r5_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/voc21_r5_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py --work-dir ./policy_results/openai/cityscapes/r5_${name} \
    --weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive $args > /tmp/cityscapes_r5_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name ==="
done
echo "ALL DONE"
