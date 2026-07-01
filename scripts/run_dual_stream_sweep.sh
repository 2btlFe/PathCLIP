#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

BASE="--weight-policy dual_stream --attn-start-layer 6 --attn-end-layer 11 --ffn-start-layer 6 --ffn-end-layer 11"

declare -A VARIANTS

# A0: baseline = attn_midlate_20 equivalent
#   attn j=0-3=6.0, j=4-6=4.8, j=7-10: 4.0→1.6  |  ffn j=0-6=6.0, j=7-10: 5→2
VARIANTS[A0_baseline]="$BASE --attn-tail-start 4 --attn-tail-scale 0.80"

# A1: late-only attn suppress (j>=7 × 0.70)
#   attn j=0-6=6.0 (early/mid 완전 보존), j=7-10: 3.5→1.4  |  ffn 동일
VARIANTS[A1_tail7_70]="$BASE --attn-tail-start 7 --attn-tail-scale 0.70"

# A2: midlate attn 더 강하게 (× 0.60)
#   attn j=0-3=6.0, j=4-6=3.6, j=7-10: 3.0→1.2  |  ffn 동일
VARIANTS[A2_tail4_60]="$BASE --attn-tail-start 4 --attn-tail-scale 0.60"

# F1: A0 attn + early FFN (j<4) × 0.50
#   attn A0 그대로  |  ffn j=0-3=3.0, j=4-6=6.0, j=7-10: 5→2
VARIANTS[F1_ffn_head4_50]="$BASE --attn-tail-start 4 --attn-tail-scale 0.80 --ffn-head-end 4 --ffn-head-scale 0.50"

# F2: A0 attn + early+mid FFN (j<7) × 0.50
#   ffn j=0-6=3.0, j=7-10: 5→2
VARIANTS[F2_ffn_head7_50]="$BASE --attn-tail-start 4 --attn-tail-scale 0.80 --ffn-head-end 7 --ffn-head-scale 0.50"

# F3: A0 attn + FFN 좁은 window (ffn_start=8)
#   ffn j=0-8=4.0 (flat low), j=9=3.0, j=10=2.0
VARIANTS[F3_ffn_win_8_11]="$BASE --attn-tail-start 4 --attn-tail-scale 0.80 --ffn-start-layer 8"

# C1: late attn suppress + early FFN suppress (가장 clean한 분리)
#   attn j=0-6=6.0, j=7-10: 3.5→1.4  |  ffn j=0-3=3.0, j=4-10: 6→2
VARIANTS[C1_late_attn_early_ffn]="$BASE --attn-tail-start 7 --attn-tail-scale 0.70 --ffn-head-end 4 --ffn-head-scale 0.50"

# C2: midlate attn 강억제 + early FFN suppress
#   attn j=0-3=6.0, j=4-6=3.6, j=7-10: 3.0→1.2  |  ffn j=0-3=3.0, j=4-10: 6→2
VARIANTS[C2_mid_attn_early_ffn]="$BASE --attn-tail-start 4 --attn-tail-scale 0.60 --ffn-head-end 4 --ffn-head-scale 0.50"

for name in "${!VARIANTS[@]}"; do
  args="${VARIANTS[$name]}"
  mkdir -p policy_results/openai/voc21/ds_${name} policy_results/openai/cityscapes/ds_${name}
  echo "=== launching $name ==="
  python3 eval.py --config ./configs/cfg_voc21.py \
    --work-dir ./policy_results/openai/voc21/ds_${name} \
    $args > /tmp/voc21_ds_${name}.log 2>&1 &
  pid1=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_city_scapes.py \
    --work-dir ./policy_results/openai/cityscapes/ds_${name} \
    $args > /tmp/cityscapes_ds_${name}.log 2>&1 &
  pid2=$!
  wait $pid1 $pid2
  echo "=== done $name: VOC=$(grep mIoU policy_results/openai/voc21/ds_${name}/results.txt 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1) City=$(grep mIoU policy_results/openai/cityscapes/ds_${name}/results.txt 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1) ==="
done
echo "ALL DONE"
