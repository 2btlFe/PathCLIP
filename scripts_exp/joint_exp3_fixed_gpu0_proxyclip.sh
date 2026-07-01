#!/bin/bash
# GPU0: ProxyCLIP - Fixed Joint-1 (text=E + gentle vision FFN cut)
export CUDA_VISIBLE_DEVICES=0
BASEDIR=/workspace/ssd0/byeongcheol/pathclip/PathCLIP
cd $BASEDIR

CFGDIR=configs
DATASETS=(voc21 voc20 city_scapes ade20k context60 context59 coco_object coco_stuff164k)

VISION_ARGS="--weight-policy multi_layer_fusion --fusion-additive --fusion-apply-to none --ffn-region verylate3 --ffn-region-scale 0.5"

echo "====== [GPU0 ProxyCLIP] Joint-1-FIX: text=E + vision=gentle_FFN_cut ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- Joint1fix | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay --text-ffn-decay-start 8 --text-ffn-decay-min 0.2 \
        $VISION_ARGS
    echo "Done: Joint1fix $DS"
done

echo "====== GPU0 ProxyCLIP Joint-1-FIX DONE ======"
