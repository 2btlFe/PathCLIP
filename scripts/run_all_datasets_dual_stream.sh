#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# dual_stream tail=1 vs uniform baseline across all 6 remaining datasets
# GPU0: uniform baseline, GPU1: dual_stream tail=1
# Run sequentially per dataset (2 configs in parallel per dataset)

DS_CONFIGS=(
  "ade20k:cfg_ade20k.py"
  "ade847:cfg_ade847.py"
  "coco_object:cfg_coco_object.py"
  "coco_stuff164k:cfg_coco_stuff164k.py"
  "context59:cfg_context59.py"
  "context459:cfg_context459.py"
)

DS_ARGS="--weight-policy dual_stream --ds-attn-tail 1 --ds-attn-tail-scale 0.15"

for entry in "${DS_CONFIGS[@]}"; do
  ds="${entry%%:*}"
  cfg="${entry##*:}"

  mkdir -p policy_results/openai/${ds}/uniform
  mkdir -p policy_results/openai/${ds}/ds_tail1

  echo "=== launching $ds ==="

  # GPU0: uniform baseline
  python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/openai/${ds}/uniform \
    > /tmp/${ds}_uniform.log 2>&1 &
  pid1=$!

  # GPU1: dual_stream tail=1
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/openai/${ds}/ds_tail1 \
    ${DS_ARGS} \
    > /tmp/${ds}_ds_tail1.log 2>&1 &
  pid2=$!

  wait $pid1 $pid2
  echo "=== done $ds ==="

  # report immediately after each dataset finishes
  v_unif=$(grep -i miou policy_results/openai/${ds}/uniform/results.txt 2>/dev/null | tail -1 || echo "N/A")
  v_ds=$(grep -i miou policy_results/openai/${ds}/ds_tail1/results.txt 2>/dev/null | tail -1 || echo "N/A")
  echo "  uniform:   $v_unif"
  echo "  ds_tail1:  $v_ds"
done

echo "ALL DONE"
