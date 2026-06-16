#!/bin/bash
# Drop-one-path ablation for EVA02-B-16 on GPU 0.
set -e
cd "$(dirname "$0")/.."

CONFIG=configs/cfg_voc21_eva02b.py
N_LAYERS=11

echo "=== EVA02 DROP ablation | GPU 0 | config: ${CONFIG} ==="
python scripts/run_ablation.py \
    --mode drop \
    --gpu 0 \
    --config "${CONFIG}" \
    --output-dir ablation_eva02 \
    --n-layers "${N_LAYERS}"
echo "=== EVA02 DROP ablation done ==="
