#!/bin/bash
# Only-one-path ablation for EVA02-B-16 on GPU 1.
set -e
cd "$(dirname "$0")/.."

CONFIG=configs/cfg_voc21_eva02b.py
N_LAYERS=11

echo "=== EVA02 ONLY ablation | GPU 1 | config: ${CONFIG} ==="
python scripts/run_ablation.py \
    --mode only \
    --gpu 1 \
    --config "${CONFIG}" \
    --output-dir ablation_eva02 \
    --n-layers "${N_LAYERS}"
echo "=== EVA02 ONLY ablation done ==="
