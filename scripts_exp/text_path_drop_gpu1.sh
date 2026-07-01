#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

CONFIG=configs/cfg_voc21.py
LOG_DIR=logs/text_path_ablation_v2
mkdir -p $LOG_DIR

run_exp() {
    local tag=$1
    local text_paths=$2
    echo "=== [GPU1] Running: $tag ==="
    python eval.py --config $CONFIG --text-active-paths "$text_paths" 2>&1 \
        | tee $LOG_DIR/${tag}.log \
        | grep "Iter(test)" | tail -1
    echo "Done: $tag"
}
run_exp "drop_L0_ffn" "embed,Layer_0_attn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L1_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L2_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L3_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L4_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L5_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L6_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L7_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L8_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L9_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L10_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_11_attn,Layer_11_ffn"
run_exp "drop_L11_ffn" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn"

echo "=== GPU1 drop done ==="
