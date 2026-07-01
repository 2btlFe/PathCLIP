#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

LOG_DIR=logs/clearclip_text_abl
mkdir -p $LOG_DIR

run_exp() {
    local tag=$1
    local config=$2
    local text_paths=$3
    echo "=== [GPU1] Running: $tag ==="
    python eval.py --config $config --text-active-paths "$text_paths" 2>&1 \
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

VOC=configs/clearclip_config/cfg_voc21.py
CITY=configs/clearclip_config/cfg_city_scapes.py

# --- VOC single ffn ---
run_exp "voc_L0_ffn" $VOC "embed,Layer_0_ffn"
run_exp "voc_L1_ffn" $VOC "embed,Layer_1_ffn"
run_exp "voc_L2_ffn" $VOC "embed,Layer_2_ffn"
run_exp "voc_L3_ffn" $VOC "embed,Layer_3_ffn"
run_exp "voc_L4_ffn" $VOC "embed,Layer_4_ffn"
run_exp "voc_L5_ffn" $VOC "embed,Layer_5_ffn"
run_exp "voc_L6_ffn" $VOC "embed,Layer_6_ffn"
run_exp "voc_L7_ffn" $VOC "embed,Layer_7_ffn"
run_exp "voc_L8_ffn" $VOC "embed,Layer_8_ffn"
run_exp "voc_L9_ffn" $VOC "embed,Layer_9_ffn"
run_exp "voc_L10_ffn" $VOC "embed,Layer_10_ffn"
run_exp "voc_L11_ffn" $VOC "embed,Layer_11_ffn"

# --- VOC drop ffn ---
run_exp "voc_drop_L0_ffn" $VOC "embed,Layer_0_attn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L1_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L2_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L3_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L4_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L5_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L6_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L7_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L8_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L9_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L10_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L11_ffn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn"

# --- CITY single ffn ---
run_exp "city_L0_ffn" $CITY "embed,Layer_0_ffn"
run_exp "city_L1_ffn" $CITY "embed,Layer_1_ffn"
run_exp "city_L2_ffn" $CITY "embed,Layer_2_ffn"
run_exp "city_L3_ffn" $CITY "embed,Layer_3_ffn"
run_exp "city_L4_ffn" $CITY "embed,Layer_4_ffn"
run_exp "city_L5_ffn" $CITY "embed,Layer_5_ffn"
run_exp "city_L6_ffn" $CITY "embed,Layer_6_ffn"
run_exp "city_L7_ffn" $CITY "embed,Layer_7_ffn"
run_exp "city_L8_ffn" $CITY "embed,Layer_8_ffn"
run_exp "city_L9_ffn" $CITY "embed,Layer_9_ffn"
run_exp "city_L10_ffn" $CITY "embed,Layer_10_ffn"
run_exp "city_L11_ffn" $CITY "embed,Layer_11_ffn"

# --- CITY drop ffn ---
run_exp "city_drop_L0_ffn" $CITY "embed,Layer_0_attn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L1_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L2_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L3_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L4_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L5_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L6_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L7_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L8_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L9_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L10_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L11_ffn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn"

echo "=== GPU1 done ==="
