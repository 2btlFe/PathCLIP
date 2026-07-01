#!/bin/bash
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

CONFIG=configs/cfg_voc21.py
LOG_DIR=logs/text_path_ablation_v2
mkdir -p $LOG_DIR

run_exp() {
    local tag=$1
    local text_paths=$2
    echo "=== Running: $tag ==="
    python eval.py --config $CONFIG --text-active-paths "$text_paths" 2>&1 \
        | tee $LOG_DIR/${tag}.log \
        | grep "Iter(test)" | tail -1
    echo "Done: $tag"
}

# --- Group level ---
ALL_ATTN="embed,Layer_0_attn,Layer_1_attn,Layer_2_attn,Layer_3_attn,Layer_4_attn,Layer_5_attn,Layer_6_attn,Layer_7_attn,Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_11_attn"
ALL_FFN="embed,Layer_0_ffn,Layer_1_ffn,Layer_2_ffn,Layer_3_ffn,Layer_4_ffn,Layer_5_ffn,Layer_6_ffn,Layer_7_ffn,Layer_8_ffn,Layer_9_ffn,Layer_10_ffn,Layer_11_ffn"
EARLY_ATTN="embed,Layer_0_attn,Layer_1_attn,Layer_2_attn,Layer_3_attn,Layer_4_attn,Layer_5_attn"
LATE_ATTN="embed,Layer_6_attn,Layer_7_attn,Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_11_attn"
EARLY_FFN="embed,Layer_0_ffn,Layer_1_ffn,Layer_2_ffn,Layer_3_ffn,Layer_4_ffn,Layer_5_ffn"
LATE_FFN="embed,Layer_6_ffn,Layer_7_ffn,Layer_8_ffn,Layer_9_ffn,Layer_10_ffn,Layer_11_ffn"

run_exp "all_attn"    "$ALL_ATTN"
run_exp "all_ffn"     "$ALL_FFN"
run_exp "early_attn"  "$EARLY_ATTN"
run_exp "late_attn"   "$LATE_ATTN"
run_exp "early_ffn"   "$EARLY_FFN"
run_exp "late_ffn"    "$LATE_FFN"

# --- Single path per layer ---
for i in $(seq 0 11); do
    run_exp "L${i}_attn" "embed,Layer_${i}_attn"
    run_exp "L${i}_ffn"  "embed,Layer_${i}_ffn"
done

echo "=== All done ==="
