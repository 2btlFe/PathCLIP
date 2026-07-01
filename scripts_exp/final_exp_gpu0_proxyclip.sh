#!/bin/bash
# GPU0: ProxyCLIP - Final experiments
# 1) Baseline (no modification)
# 2) V_only: multi_layer_fusion window[6,11] + verylate3 FFN×0.3
# 3) V+T: V_only + text FFN decay (start=8, min=0.2)
export CUDA_VISIBLE_DEVICES=0
BASEDIR=/workspace/ssd0/byeongcheol/pathclip/PathCLIP
cd $BASEDIR

CFGDIR=configs
DATASETS=(voc21 voc20 city_scapes ade20k context60 context59 coco_object coco_stuff164k)

VISION_ARGS="--weight-policy multi_layer_fusion --start-layer 6 --end-layer 11 --ffn-region verylate3 --ffn-region-scale 0.3"
TEXT_ARGS="--text-ffn-decay --text-ffn-decay-start 8 --text-ffn-decay-min 0.2"

# ── Baseline ─────────────────────────────────────────────────────────────────
echo "====== [GPU0 ProxyCLIP] Baseline ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- baseline | $DS ---"
    python eval.py --config $CFG
    echo "Done: baseline $DS"
done
echo "====== ProxyCLIP Baseline DONE ======"

# ── V_only ────────────────────────────────────────────────────────────────────
echo "====== [GPU0 ProxyCLIP] V_only: window[6,11] + verylate3 FFN×0.3 ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- V_only | $DS ---"
    python eval.py --config $CFG $VISION_ARGS
    echo "Done: V_only $DS"
done
echo "====== ProxyCLIP V_only DONE ======"

# ── V+T ──────────────────────────────────────────────────────────────────────
echo "====== [GPU0 ProxyCLIP] V+T: vision + text FFN decay ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- V+T | $DS ---"
    python eval.py --config $CFG $VISION_ARGS $TEXT_ARGS
    echo "Done: V+T $DS"
done
echo "====== ProxyCLIP V+T DONE ======"

echo "====== ALL GPU0 ProxyCLIP FINAL DONE ======"
