#!/bin/bash
# Only-one-path ablation on GPU 1.
# Run this alongside ablation_drop_gpu0.sh in a separate terminal.
set -e
cd "$(dirname "$0")/.."

CONFIG=${1:-configs/cfg_coco_stuff164k.py}
N_LAYERS=${2:-11}

echo "=== ONLY ablation | GPU 1 | config: ${CONFIG} | n_layers: ${N_LAYERS} ==="
python scripts/run_ablation.py \
    --mode only \
    --gpu 1 \
    --config "${CONFIG}" \
    --output-dir ablation \
    --n-layers "${N_LAYERS}"
echo "=== ONLY ablation done ==="
