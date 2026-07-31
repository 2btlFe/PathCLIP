#!/usr/bin/env bash
cd "$(dirname "$0")"

GPU=0
MODEL=vitb16
CROP_SIZES=224,336,448
WARMUP=10
N_RUNS=100

VIS_WEIGHTS_B16=path_analysis_results/path_weight_search_unsup_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json
TEXT_WEIGHTS_B16=path_analysis_results/path_weight_search_unsup_text_vitb16_k5_L34_r5_anneal7-5-0-0-0_n150.json

VIS_WEIGHTS_L14=path_analysis_results/path_weight_search_unsup_vitl14_k5_L34_r5_anneal5-3-0-0-0_n50.json

# ── ViT-B/16 ─────────────────────────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=${GPU} python benchmark_path_weight.py \
    --model vitb16 \
    --gpu 0 \
    --crop-sizes ${CROP_SIZES} \
    --vis-weights-json  ${VIS_WEIGHTS_B16} \
    --text-weights-json ${TEXT_WEIGHTS_B16} \
    --asset-dir assets \
    --warmup ${WARMUP} \
    --n-runs  ${N_RUNS}

# ── ViT-L/14 ─────────────────────────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=${GPU} python benchmark_path_weight.py \
    --model vitl14 \
    --gpu 0 \
    --crop-sizes ${CROP_SIZES} \
    --vis-weights-json  ${VIS_WEIGHTS_L14} \
    --asset-dir assets \
    --warmup ${WARMUP} \
    --n-runs  ${N_RUNS}
