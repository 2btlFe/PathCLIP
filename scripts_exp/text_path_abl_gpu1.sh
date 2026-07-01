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

# Single ffn paths (all layers)
for i in $(seq 0 11); do
    run_exp "L${i}_ffn" "embed,Layer_${i}_ffn"
done

echo "=== GPU1 done ==="
