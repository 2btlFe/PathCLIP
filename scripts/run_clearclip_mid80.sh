#!/bin/bash
cd "$(dirname "$0")/.."

MID_ARGS="--weight-policy dual_stream --ds-attn-tail 1 --ds-attn-tail-scale 0.15 --ds-attn-mid-scale 0.80"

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
  mkdir -p policy_results/clearclip/${ds}/ds_mid80
  echo "=== $ds ==="
  python3 eval.py --config ./configs/${cfg} \
    --work-dir ./policy_results/clearclip/${ds}/ds_mid80 \
    ${MID_ARGS} \
    > /tmp/cc_${ds}_mid80.log 2>&1
  python3 -c "
import json, glob
files = sorted(glob.glob('policy_results/clearclip/${ds}/ds_mid80/*/*.json'))
if files:
    d = json.load(open(files[-1]))
    print('  ds_mid80: mIoU=%.2f' % d['mIoU'])
else:
    print('  ds_mid80: N/A')
" 2>/dev/null
done
echo "ALL DONE"
