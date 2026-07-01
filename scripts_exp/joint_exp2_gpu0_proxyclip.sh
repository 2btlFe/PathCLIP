#!/bin/bash
# GPU0: ProxyCLIP × 8 datasets
#   Joint-1: Text=Exp-E + Vision=MLF(additive, attn-boost, verylate3 FFN×0.1)
#   Text-Ea: decay_start=6, min=0.2
#   Text-Eb: decay_start=8, min=0.0
#   Text-Ec: decay_start=6, min=0.0
export CUDA_VISIBLE_DEVICES=0
BASEDIR=/workspace/ssd0/byeongcheol/pathclip/PathCLIP
cd $BASEDIR

CFGDIR=configs
DATASETS=(voc21 voc20 city_scapes ade20k context60 context59 coco_object coco_stuff164k)

# Vision: multi_layer_fusion additive + attn-only boost + verylate3 FFN drastically cut
VISION_ARGS="--weight-policy multi_layer_fusion --fusion-additive --fusion-apply-to attn \
  --start-layer 4 --end-layer 10 \
  --ffn-region verylate3 --ffn-region-scale 0.1"

# ── Joint-1: Text=E (start=8,min=0.2) + Vision=MLF+FFN_cut ─────────────────
echo "====== [GPU0 ProxyCLIP] Joint-1: text=E + vision=MLF_FFN_cut ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- Joint1 | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay --text-ffn-decay-start 8 --text-ffn-decay-min 0.2 \
        $VISION_ARGS
    echo "Done: Joint1 $DS"
done

# ── Text-Ea: decay_start=6, min_weight=0.2 (vision=default) ─────────────────
echo "====== [GPU0 ProxyCLIP] Text-Ea: decay_start=6, min=0.2 ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- Ea | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay --text-ffn-decay-start 6 --text-ffn-decay-min 0.2
    echo "Done: Ea $DS"
done

# ── Text-Eb: decay_start=8, min_weight=0.0 (L11 FFN → 0) ───────────────────
echo "====== [GPU0 ProxyCLIP] Text-Eb: decay_start=8, min=0.0 ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- Eb | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay --text-ffn-decay-start 8 --text-ffn-decay-min 0.0
    echo "Done: Eb $DS"
done

# ── Text-Ec: decay_start=6, min_weight=0.0 (wider+deeper decay) ─────────────
echo "====== [GPU0 ProxyCLIP] Text-Ec: decay_start=6, min=0.0 ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- Ec | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay --text-ffn-decay-start 6 --text-ffn-decay-min 0.0
    echo "Done: Ec $DS"
done

echo "====== GPU0 ProxyCLIP EXP2 ALL DONE ======"
