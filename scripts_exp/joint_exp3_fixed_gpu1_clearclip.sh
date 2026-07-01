#!/bin/bash
# GPU1: ClearCLIP - Fixed Joint-1 (text=E + gentle vision FFN cut)
# Vision fix: no attn boost, just cut verylate3 FFN to 0.5x
export CUDA_VISIBLE_DEVICES=1
BASEDIR=/workspace/ssd0/byeongcheol/pathclip/PathCLIP
cd $BASEDIR

CFGDIR=configs/clearclip_config
DATASETS=(voc21 voc20 city_scapes ade20k context60 context59 coco_object coco_stuff164k)

# Fixed vision: additive baseline (all paths=1.0), no fusion boost,
# only verylate3 FFN (L8,L9,L10) cut to 0.5x
VISION_ARGS="--weight-policy multi_layer_fusion --fusion-additive --fusion-apply-to none --ffn-region verylate3 --ffn-region-scale 0.5"

# ── Fixed Joint-1: text=E + vision gentle FFN cut ───────────────────────────
echo "====== [GPU1 ClearCLIP] Joint-1-FIX: text=E + vision=gentle_FFN_cut ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- Joint1fix | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay --text-ffn-decay-start 8 --text-ffn-decay-min 0.2 \
        $VISION_ARGS
    echo "Done: Joint1fix $DS"
done

echo "====== GPU1 ClearCLIP Joint-1-FIX DONE ======"
