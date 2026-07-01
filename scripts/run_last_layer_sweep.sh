#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

BASE="--weight-policy dual_stream --attn-start-layer 6 --attn-end-layer 11 --ffn-start-layer 6 --ffn-end-layer 11"

declare -A VARIANTS

# 마지막 1개 layer(j=10)만 억제
VARIANTS[last1_90]="$BASE --attn-tail-start 10 --attn-tail-scale 0.90"
VARIANTS[last1_80]="$BASE --attn-tail-start 10 --attn-tail-scale 0.80"
# 마지막 2개 layer(j=9-10)만 억제
VARIANTS[last2_90]="$BASE --attn-tail-start 9  --attn-tail-scale 0.90"
VARIANTS[last2_80]="$BASE --attn-tail-start 9  --attn-tail-scale 0.80"
# 마지막 3개 layer(j=8-10)만 억제
VARIANTS[last3_90]="$BASE --attn-tail-start 8  --attn-tail-scale 0.90"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/ll_${name} policy_results/openai/cityscapes/ll_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py \
    --work-dir ./policy_results/openai/voc21/ll_${name} \
    $args > /tmp/voc21_ll_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py \
    --work-dir ./policy_results/openai/cityscapes/ll_${name} \
    $args > /tmp/cityscapes_ll_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name: VOC=$(grep mIoU policy_results/openai/voc21/ll_${name}/results.txt 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1) City=$(grep mIoU policy_results/openai/cityscapes/ll_${name}/results.txt 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1) ==="
done
echo "ALL DONE"
