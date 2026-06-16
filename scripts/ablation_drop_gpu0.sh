#!/bin/bash
# Drop-one-path ablation on GPU 0.
# Run this alongside ablation_only_gpu1.sh in a separate terminal.
set -e
cd "$(dirname "$0")/.."

CONFIG=${1:-configs/cfg_coco_stuff164k.py}
N_LAYERS=${2:-11}

echo "=== DROP ablation | GPU 0 | config: ${CONFIG} | n_layers: ${N_LAYERS} ==="
python scripts/run_ablation.py \
    --mode drop \
    --gpu 0 \
    --config "${CONFIG}" \
    --output-dir ablation \
    --n-layers "${N_LAYERS}"
echo "=== DROP ablation done ==="
