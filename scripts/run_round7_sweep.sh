#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

declare -A VARIANTS
# attn early=10, late=1 실험 — 사용자 가설:
# "후반부 attn의 L1 norm은 높지만 text-alignment가 부족하므로 더 줄이는 것이 유리"
# 현재 attn_midlate_20: early=6.0, j10=1.6 (비율 3.75x)
# 목표: early=10.0, j10=1.0 (비율 10x)

# v1: attn_scale × 5/3 으로 전체 attn 확대 + midlate 0.30으로 후반 억제
# attn: j0-3=10, j4-6=3.0, j7=2.5, j8=2.0, j9=1.5, j10=1.0 | FFN: 6→2 그대로
VARIANTS[contrast_v1_amp]="--attn-scale 1.667 --attn-region midlate --attn-region-scale 0.30"

# v2: attn window를 start=0, end=9로 바꿔서 순수 선형 ramp 10→1
# attn: j0=10, j1=9, ..., j8=2, j9-10=1.0 | FFN: window_late(6-11) 6→2 그대로
VARIANTS[contrast_v2_ramp]="--attn-start-layer 0 --attn-end-layer 9"

# v3: 중간 강도 — attn_scale × 1.25, midlate 0.50 (early~7.5, late~1.25)
# attn_midlate_20(6→1.6)과 v1(10→1.0) 사이 지점
VARIANTS[contrast_v3_mid]="--attn-scale 1.25 --attn-region midlate --attn-region-scale 0.50"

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
