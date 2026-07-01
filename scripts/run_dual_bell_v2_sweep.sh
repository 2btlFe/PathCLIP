#!/usr/bin/env bash
# Dual-bell v2: AP-guided design
#   - attn peaks LATE (center 0.7~0.8): late_attn has highest AP (0.749)
#   - ffn  peaks MID-LATE (center 0.6~0.7): late_ffn second among FFN
#   - conv suppressed (weight 0.3~0.5): AP=0.401, lowest overall
#   - early_ffn suppressed via high center + narrow sigma
#
# Usage: GPU=0 bash scripts/run_dual_bell_v2_sweep.sh
#        GPU=1 bash scripts/run_dual_bell_v2_sweep.sh

set -euo pipefail

GPU=${GPU:-0}
BASE_DIR="exp_results/policy_results_dual_bell_v2"

# tag                              ac    as    fc    fs    cw
VARIANTS=(
  "ac0.7_as0.3_fc0.6_fs0.3_cw0.5  0.7   0.3   0.6   0.3   0.5"
  "ac0.7_as0.3_fc0.7_fs0.3_cw0.5  0.7   0.3   0.7   0.3   0.5"
  "ac0.8_as0.3_fc0.6_fs0.3_cw0.5  0.8   0.3   0.6   0.3   0.5"
  "ac0.8_as0.25_fc0.6_fs0.3_cw0.5 0.8   0.25  0.6   0.3   0.5"
  "ac0.7_as0.25_fc0.6_fs0.3_cw0.3 0.7   0.25  0.6   0.3   0.3"
  "ac0.7_as0.3_fc0.7_fs0.3_cw0.3  0.7   0.3   0.7   0.3   0.3"
  "ac0.8_as0.3_fc0.7_fs0.3_cw0.3  0.8   0.3   0.7   0.3   0.3"
  "ac0.7_as0.2_fc0.6_fs0.3_cw0.5  0.7   0.2   0.6   0.3   0.5"
)

if [ "$GPU" = "0" ]; then
  DATASETS=("voc21:cfg_voc21.py" "voc20:cfg_voc20.py" "context59:cfg_context59.py" "context60:cfg_context60.py")
else
  DATASETS=("ade20k:cfg_ade20k.py" "coco_stuff164k:cfg_coco_stuff164k.py" "coco_object:cfg_coco_object.py")
fi

for ds_cfg in "${DATASETS[@]}"; do
  DS="${ds_cfg%%:*}"
  CFG="${ds_cfg##*:}"
  for row in "${VARIANTS[@]}"; do
    TAG=$(echo $row | awk '{print $1}')
    AC=$(echo $row  | awk '{print $2}')
    AS=$(echo $row  | awk '{print $3}')
    FC=$(echo $row  | awk '{print $4}')
    FS=$(echo $row  | awk '{print $5}')
    CW=$(echo $row  | awk '{print $6}')

    OUT="${BASE_DIR}/openai/${DS}/${TAG}"
    mkdir -p "$OUT"
    if [ -f "${OUT}/results.txt" ]; then
      echo "SKIP  $DS/$TAG"
      continue
    fi
    echo "RUN   $DS/$TAG  [GPU $GPU]"
    CUDA_VISIBLE_DEVICES=$GPU python eval.py \
      --config    "configs/${CFG}" \
      --weight-policy dual_bell \
      --attn-center "$AC" --attn-sigma "$AS" \
      --ffn-center  "$FC" --ffn-sigma  "$FS" \
      --conv-weight "$CW" \
      --work-dir    "$OUT"
    echo "DONE  $DS/$TAG"
  done
done
