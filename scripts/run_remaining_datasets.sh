#!/bin/bash
cd "$(dirname "$0")/.."

DS_ARGS="--weight-policy dual_stream --ds-attn-tail 1 --ds-attn-tail-scale 0.15"

DS_CONFIGS=(
  "ade20k:cfg_ade20k.py"
  "voc20:cfg_voc20.py"
  "coco_object:cfg_coco_object.py"
  "coco_stuff164k:cfg_coco_stuff164k.py"
  "context59:cfg_context59.py"
  "context60:cfg_context60.py"
)

for entry in "${DS_CONFIGS[@]}"; do
  ds="${entry%%:*}"
  cfg="${entry##*:}"

  mkdir -p policy_results/openai/${ds}/uniform
  mkdir -p policy_results/openai/${ds}/ds_tail1

  echo "=== launching $ds ==="

  python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/openai/${ds}/uniform \
    > /tmp/${ds}_uniform.log 2>&1 &
  pid1=$!

  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/openai/${ds}/ds_tail1 \
    ${DS_ARGS} \
    > /tmp/${ds}_ds_tail1.log 2>&1 &
  pid2=$!

  wait $pid1 $pid2
  echo "=== done $ds ==="

  u=$(grep -i miou policy_results/openai/${ds}/uniform/results.txt 2>/dev/null | tail -1 || echo "N/A")
  d=$(grep -i miou policy_results/openai/${ds}/ds_tail1/results.txt 2>/dev/null | tail -1 || echo "N/A")
  echo "  uniform:   $u"
  echo "  ds_tail1:  $d"
done

echo "ALL DONE"
