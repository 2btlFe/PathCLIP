#!/bin/bash
cd "$(dirname "$0")/.."

WL_ARGS="--weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --fusion-additive"
DS_ARGS="--weight-policy dual_stream --ds-attn-tail 1 --ds-attn-tail-scale 0.15"

DATASETS=(
  "voc21:clearclip_config/cfg_voc21.py"
  "cityscapes:clearclip_config/cfg_city_scapes.py"
  "ade20k:clearclip_config/cfg_ade20k.py"
  "voc20:clearclip_config/cfg_voc20.py"
  "coco_object:clearclip_config/cfg_coco_object.py"
  "context59:clearclip_config/cfg_context59.py"
  "context60:clearclip_config/cfg_context60.py"
  "coco_stuff164k:clearclip_config/cfg_coco_stuff164k.py"
)

for entry in "${DATASETS[@]}"; do
  ds="${entry%%:*}"
  cfg="${entry##*:}"

  mkdir -p policy_results/clearclip/${ds}/baseline
  mkdir -p policy_results/clearclip/${ds}/window_late
  mkdir -p policy_results/clearclip/${ds}/ds_tail1

  echo "=== $ds ==="

  # GPU0: baseline (ClearCLIP, no weight policy)
  python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/clearclip/${ds}/baseline \
    > /tmp/cc_${ds}_baseline.log 2>&1 &
  pid0=$!

  # GPU1: window_late
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/clearclip/${ds}/window_late \
    ${WL_ARGS} \
    > /tmp/cc_${ds}_window_late.log 2>&1 &
  pid1=$!

  wait $pid0 $pid1

  # GPU0: ds_tail1 (sequential after baseline frees GPU)
  python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/clearclip/${ds}/ds_tail1 \
    ${DS_ARGS} \
    > /tmp/cc_${ds}_ds_tail1.log 2>&1

  python3 -c "
import json, glob
base = 'policy_results/clearclip/${ds}'
for pol in ['baseline', 'window_late', 'ds_tail1']:
    files = sorted(glob.glob(f'{base}/{pol}/*/*.json'))
    if files:
        d = json.load(open(files[-1]))
        print(f'  {pol:12s}: mIoU={d[\"mIoU\"]:.2f}')
    else:
        print(f'  {pol:12s}: N/A')
" 2>/dev/null
  echo ""
done

echo "ALL DONE"
