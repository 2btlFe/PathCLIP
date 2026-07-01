#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

LOG_DIR=logs/clearclip_text_abl
mkdir -p $LOG_DIR

run_exp() {
    local tag=$1
    local config=$2
    local text_paths=$3
    echo "=== [GPU0] Running: $tag ==="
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

# --- VOC group ---
run_exp "voc_all_attn"   $VOC "$ALL_ATTN"
run_exp "voc_all_ffn"    $VOC "$ALL_FFN"
run_exp "voc_early_attn" $VOC "$EARLY_ATTN"
run_exp "voc_late_attn"  $VOC "$LATE_ATTN"
run_exp "voc_early_ffn"  $VOC "$EARLY_FFN"
run_exp "voc_late_ffn"   $VOC "$LATE_FFN"

# --- VOC single attn ---
run_exp "voc_L0_attn" $VOC "embed,Layer_0_attn"
run_exp "voc_L1_attn" $VOC "embed,Layer_1_attn"
run_exp "voc_L2_attn" $VOC "embed,Layer_2_attn"
run_exp "voc_L3_attn" $VOC "embed,Layer_3_attn"
run_exp "voc_L4_attn" $VOC "embed,Layer_4_attn"
run_exp "voc_L5_attn" $VOC "embed,Layer_5_attn"
run_exp "voc_L6_attn" $VOC "embed,Layer_6_attn"
run_exp "voc_L7_attn" $VOC "embed,Layer_7_attn"
run_exp "voc_L8_attn" $VOC "embed,Layer_8_attn"
run_exp "voc_L9_attn" $VOC "embed,Layer_9_attn"
run_exp "voc_L10_attn" $VOC "embed,Layer_10_attn"
run_exp "voc_L11_attn" $VOC "embed,Layer_11_attn"

# --- VOC drop attn ---
run_exp "voc_drop_L0_attn" $VOC "embed,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L1_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L2_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L3_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L4_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L5_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L6_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L7_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L8_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L9_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L10_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "voc_drop_L11_attn" $VOC "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_ffn"

# --- CITY group ---
run_exp "city_all_attn"   $CITY "$ALL_ATTN"
run_exp "city_all_ffn"    $CITY "$ALL_FFN"
run_exp "city_early_attn" $CITY "$EARLY_ATTN"
run_exp "city_late_attn"  $CITY "$LATE_ATTN"
run_exp "city_early_ffn"  $CITY "$EARLY_FFN"
run_exp "city_late_ffn"   $CITY "$LATE_FFN"

# --- CITY single attn ---
run_exp "city_L0_attn" $CITY "embed,Layer_0_attn"
run_exp "city_L1_attn" $CITY "embed,Layer_1_attn"
run_exp "city_L2_attn" $CITY "embed,Layer_2_attn"
run_exp "city_L3_attn" $CITY "embed,Layer_3_attn"
run_exp "city_L4_attn" $CITY "embed,Layer_4_attn"
run_exp "city_L5_attn" $CITY "embed,Layer_5_attn"
run_exp "city_L6_attn" $CITY "embed,Layer_6_attn"
run_exp "city_L7_attn" $CITY "embed,Layer_7_attn"
run_exp "city_L8_attn" $CITY "embed,Layer_8_attn"
run_exp "city_L9_attn" $CITY "embed,Layer_9_attn"
run_exp "city_L10_attn" $CITY "embed,Layer_10_attn"
run_exp "city_L11_attn" $CITY "embed,Layer_11_attn"

# --- CITY drop attn ---
run_exp "city_drop_L0_attn" $CITY "embed,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L1_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L2_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L3_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L4_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L5_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L6_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L7_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L8_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L9_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L10_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"
run_exp "city_drop_L11_attn" $CITY "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_ffn"

echo "=== GPU0 done ==="
