#!/bin/bash
# Path ablation for ViT-B/16 on Cityscapes — GPU 0 (drop + only).
set -e
cd "$(dirname "$0")/.."

CONFIG=configs/cfg_city_scapes.py
N_LAYERS=11
OUTDIR=ablation_cityscapes

echo "=== ViT-B/16 Cityscapes DROP ablation | GPU 0 ==="
python scripts/run_ablation.py \
    --mode drop \
    --gpu 0 \
    --config "${CONFIG}" \
    --output-dir "${OUTDIR}" \
    --n-layers "${N_LAYERS}"

echo "=== ViT-B/16 Cityscapes ONLY ablation | GPU 0 ==="
python scripts/run_ablation.py \
    --mode only \
    --gpu 0 \
    --config "${CONFIG}" \
    --output-dir "${OUTDIR}" \
    --n-layers "${N_LAYERS}"

echo "=== ViT-B/16 Cityscapes ablation DONE ==="
