#!/bin/bash
# Baseline: no text/vision modification
# GPU: controlled by CUDA_VISIBLE_DEVICES before calling this script
# CFGDIR: set before calling (configs or configs/clearclip_config)
BASEDIR=/workspace/ssd0/byeongcheol/pathclip/PathCLIP
cd $BASEDIR

DATASETS=(voc21 voc20 city_scapes ade20k context60 context59 coco_object coco_stuff164k)

MODEL_TAG=${MODEL_TAG:-"ProxyCLIP"}
echo "====== Baseline: $MODEL_TAG ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- baseline | $DS ---"
    python eval.py --config $CFG
    echo "Done: baseline $DS"
done
echo "====== $MODEL_TAG Baseline DONE ======"
