#!/usr/bin/env bash
# CLS Attention Routing (cls_attn_routing) sweep on ClearCLIP
# Tests: attn_layer 4, 5, 6 × car_alpha 0.2, 0.3 on VOC21 + Cityscapes
# GPU 0: VOC21 all combos + Cityscapes layer 4,5
# GPU 1: Cityscapes layer 6, all alpha combos

set -e
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

BASE_ARGS="--weight-policy cls_attn_routing"

run() {
    local GPU=$1; local CFG=$2; local LAYER=$3; local ALPHA=$4
    local TAG="car_L${LAYER}_a${ALPHA}"
    CUDA_VISIBLE_DEVICES=$GPU python eval.py \
        --config "$CFG" \
        --work-dir "./work_logs/${TAG}/" \
        $BASE_ARGS \
        --car-attn-layer $LAYER \
        --car-late-start 8 \
        --car-alpha $ALPHA \
        2>&1 | tee "./work_logs/${TAG}/$(basename $CFG .py)_eval.log"
}

mkdir -p work_logs

# GPU 0: VOC21 (3 layers × 2 alphas = 6 runs)
(
  run 0 configs/clearclip_config/cfg_voc21.py 4 0.2
  run 0 configs/clearclip_config/cfg_voc21.py 4 0.3
  run 0 configs/clearclip_config/cfg_voc21.py 5 0.2
  run 0 configs/clearclip_config/cfg_voc21.py 5 0.3
  run 0 configs/clearclip_config/cfg_voc21.py 6 0.2
  run 0 configs/clearclip_config/cfg_voc21.py 6 0.3
) &

# GPU 1: Cityscapes (3 layers × 2 alphas = 6 runs)
(
  run 1 configs/clearclip_config/cfg_city_scapes.py 4 0.2
  run 1 configs/clearclip_config/cfg_city_scapes.py 4 0.3
  run 1 configs/clearclip_config/cfg_city_scapes.py 5 0.2
  run 1 configs/clearclip_config/cfg_city_scapes.py 5 0.3
  run 1 configs/clearclip_config/cfg_city_scapes.py 6 0.2
  run 1 configs/clearclip_config/cfg_city_scapes.py 6 0.3
) &

wait
echo "=== All CAR sweep runs done ==="
