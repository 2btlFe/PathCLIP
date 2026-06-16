#!/bin/bash
# Path ablation for EVA02-B-16 on Cityscapes — GPU 1 (drop + only).
set -e
cd "$(dirname "$0")/.."

CONFIG=configs/cfg_cityscapes_eva02b.py
N_LAYERS=11
OUTDIR=ablation_cityscapes_eva02

echo "=== EVA02 Cityscapes DROP ablation | GPU 1 ==="
python scripts/run_ablation.py \
    --mode drop \
    --gpu 1 \
    --config "${CONFIG}" \
    --output-dir "${OUTDIR}" \
    --n-layers "${N_LAYERS}"

echo "=== EVA02 Cityscapes ONLY ablation | GPU 1 ==="
python scripts/run_ablation.py \
    --mode only \
    --gpu 1 \
    --config "${CONFIG}" \
    --output-dir "${OUTDIR}" \
    --n-layers "${N_LAYERS}"

echo "=== EVA02 Cityscapes ablation DONE ==="
