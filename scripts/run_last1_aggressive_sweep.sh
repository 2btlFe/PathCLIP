#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

BASE="--weight-policy dual_stream --attn-start-layer 6 --attn-end-layer 11 --ffn-start-layer 6 --ffn-end-layer 11"

declare -A VARIANTS

# ── j=10 attn만 억제, 강도 스윕 ────────────────────────────────────────────
# j=10 attn: 2.0 × scale,  j=10 ffn: 2.0 (정상)
# j=0-9: 정상 window shape
VARIANTS[last1_10]="$BASE --attn-tail-start 10 --attn-tail-scale 0.10"   # j10_attn=0.20
VARIANTS[last1_15]="$BASE --attn-tail-start 10 --attn-tail-scale 0.15"   # j10_attn=0.30 ← 제안된 프로필
VARIANTS[last1_20]="$BASE --attn-tail-start 10 --attn-tail-scale 0.20"   # j10_attn=0.40
VARIANTS[last1_30]="$BASE --attn-tail-start 10 --attn-tail-scale 0.30"   # j10_attn=0.60

# ── j=9-10 attn 모두 ×0.15 ─────────────────────────────────────────────────
# j9_attn=0.45, j10_attn=0.30
VARIANTS[last2_15]="$BASE --attn-tail-start 9 --attn-tail-scale 0.15"

# ── A0(midlate×0.80) 기반 위에 j=10만 추가 억제 ───────────────────────────
# attn_last_scale은 tail_scale에 스택됨
# j=4-9: ×0.80,  j=10: ×0.80×(last_scale)
# last_scale=0.1875 → j10_attn = 2.0×0.80×0.1875 = 0.30 (제안 프로필과 동일한 j10)
VARIANTS[mid80_last_19]="$BASE --attn-tail-start 4 --attn-tail-scale 0.80 --attn-last-scale 0.1875"
# last_scale=0.375 → j10_attn = 2.0×0.80×0.375 = 0.60
VARIANTS[mid80_last_37]="$BASE --attn-tail-start 4 --attn-tail-scale 0.80 --attn-last-scale 0.375"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/la_${name} policy_results/openai/cityscapes/la_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py \
    --work-dir ./policy_results/openai/voc21/la_${name} \
    $args > /tmp/voc21_la_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py \
    --work-dir ./policy_results/openai/cityscapes/la_${name} \
    $args > /tmp/cityscapes_la_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name: VOC=$(grep mIoU policy_results/openai/voc21/la_${name}/results.txt 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1) City=$(grep mIoU policy_results/openai/cityscapes/la_${name}/results.txt 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1) ==="
done
echo "ALL DONE"
