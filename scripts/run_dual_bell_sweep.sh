#!/usr/bin/env bash
# Dual-bell sweep: separate Gaussian curves for attn and ffn paths
# Usage: GPU=0 bash scripts/run_dual_bell_sweep.sh
#        GPU=1 bash scripts/run_dual_bell_sweep.sh

set -euo pipefail

GPU=${GPU:-0}
BASE_DIR="policy_results_dual_bell"

# Variants: "attn_center attn_sigma ffn_center ffn_sigma conv_weight"
# Rationale:
#   - attn peaks EARLIER (late attn degrades in CLIP)
#   - ffn peaks LATER   (FFN stays informative / higher spatial variance)
#   - conv_weight=0.5   (conv is noisy; slightly suppress)
VARIANTS=(
  # tag                              ac   as   fc   fs   cw
  "ac0.4_as0.3_fc0.6_fs0.3_cw1.0   0.4  0.3  0.6  0.3  1.0"
  "ac0.4_as0.3_fc0.6_fs0.4_cw1.0   0.4  0.3  0.6  0.4  1.0"
  "ac0.4_as0.2_fc0.6_fs0.3_cw1.0   0.4  0.2  0.6  0.3  1.0"
  "ac0.5_as0.3_fc0.6_fs0.3_cw1.0   0.5  0.3  0.6  0.3  1.0"
  "ac0.5_as0.3_fc0.7_fs0.3_cw1.0   0.5  0.3  0.7  0.3  1.0"
  "ac0.4_as0.3_fc0.7_fs0.3_cw1.0   0.4  0.3  0.7  0.3  1.0"
  "ac0.5_as0.2_fc0.6_fs0.3_cw0.5   0.5  0.2  0.6  0.3  0.5"
  "ac0.4_as0.3_fc0.6_fs0.3_cw0.5   0.4  0.3  0.6  0.3  0.5"
  "ac0.5_as0.3_fc0.6_fs0.3_cw0.5   0.5  0.3  0.6  0.3  0.5"
  "ac0.5_as0.3_fc0.7_fs0.3_cw0.5   0.5  0.3  0.7  0.3  0.5"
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
