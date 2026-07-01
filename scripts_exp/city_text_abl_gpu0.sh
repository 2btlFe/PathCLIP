#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

CONFIG=configs/cfg_city_scapes.py
LOG_DIR=logs/text_path_abl_city
mkdir -p $LOG_DIR

run_exp() {
    local tag=$1
    local text_paths=$2
    echo "=== [GPU0] Running: $tag ==="
    python eval.py --config $CONFIG --text-active-paths "$text_paths" 2>&1 \
        | tee $LOG_DIR/${tag}.log \
        | grep "Iter(test)" | tail -1
    echo "Done: $tag"
}

ALL_ATTN="embed,Layer_0_attn,Layer_1_attn,Layer_2_attn,Layer_3_attn,Layer_4_attn,Layer_5_attn,Layer_6_attn,Layer_7_attn,Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_11_attn"
ALL_FFN="embed,Layer_0_ffn,Layer_1_ffn,Layer_2_ffn,Layer_3_ffn,Layer_4_ffn,Layer_5_ffn,Layer_6_ffn,Layer_7_ffn,Layer_8_ffn,Layer_9_ffn,Layer_10_ffn,Layer_11_ffn"
EARLY_ATTN="embed,Layer_0_attn,Layer_1_attn,Layer_2_attn,Layer_3_attn,Layer_4_attn,Layer_5_attn"
LATE_ATTN="embed,Layer_6_attn,Layer_7_attn,Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_11_attn"
EARLY_FFN="embed,Layer_0_ffn,Layer_1_ffn,Layer_2_ffn,Layer_3_ffn,Layer_4_ffn,Layer_5_ffn"
LATE_FFN="embed,Layer_6_ffn,Layer_7_ffn,Layer_8_ffn,Layer_9_ffn,Layer_10_ffn,Layer_11_ffn"
run_exp "all_attn"   "$ALL_ATTN"
run_exp "all_ffn"    "$ALL_FFN"
run_exp "early_attn" "$EARLY_ATTN"
run_exp "late_attn"  "$LATE_ATTN"
run_exp "early_ffn"  "$EARLY_FFN"
run_exp "late_ffn"   "$LATE_FFN"
run_exp "L0_attn" "embed,Layer_0_attn"
run_exp "L1_attn" "embed,Layer_1_attn"
run_exp "L2_attn" "embed,Layer_2_attn"
run_exp "L3_attn" "embed,Layer_3_attn"
run_exp "L4_attn" "embed,Layer_4_attn"
run_exp "L5_attn" "embed,Layer_5_attn"
run_exp "L6_attn" "embed,Layer_6_attn"
run_exp "L7_attn" "embed,Layer_7_attn"
run_exp "L8_attn" "embed,Layer_8_attn"
run_exp "L9_attn" "embed,Layer_9_attn"
run_exp "L10_attn" "embed,Layer_10_attn"
run_exp "L11_attn" "embed,Layer_11_attn"
run_exp "drop_L0_attn" "embed,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L1_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L2_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L3_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L4_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L5_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L6_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L7_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L8_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L9_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L10_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L11_attn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_ffn"

echo "=== GPU0 done ==="
