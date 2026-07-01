#!/bin/bash
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP

CONFIG=configs/cfg_voc21.py
LOG_DIR=logs/text_path_ablation
mkdir -p $LOG_DIR

run_exp() {
    local tag=$1
    local text_paths=$2
    echo "=== Running: $tag ==="
    if [ -z "$text_paths" ]; then
        python eval.py --config $CONFIG 2>&1 | tee $LOG_DIR/${tag}.log | grep "Iter(test)\|mIoU" | tail -1
    else
        python eval.py --config $CONFIG --text-active-paths "$text_paths" 2>&1 | tee $LOG_DIR/${tag}.log | grep "Iter(test)\|mIoU" | tail -1
    fi
    echo "Done: $tag"
}

# Baseline (all paths)
run_exp "baseline_all" ""

# Early half: Layer 0-5
run_exp "early_half_0to5" "embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn"

# Late half: Layer 6-11
run_exp "late_half_6to11" "embed,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn"

# Single layer ablation
for i in $(seq 0 11); do
    run_exp "single_layer_${i}" "embed,Layer_${i}_attn,Layer_${i}_ffn"
done

echo "=== All experiments done ==="
