#!/bin/bash
# GPU1: ClearCLIP × all 8 datasets × Exp B, C, A, D, E
export CUDA_VISIBLE_DEVICES=1
BASEDIR=/workspace/ssd0/byeongcheol/pathclip/PathCLIP
cd $BASEDIR

CFGDIR=configs/clearclip_config

DATASETS=(voc21 voc20 city_scapes ade20k context60 context59 coco_object coco_stuff164k)

PATHS_B="embed,Layer_9_attn,Layer_10_attn,Layer_11_attn"
PATHS_C="embed,Layer_0_attn,Layer_0_ffn,Layer_1_attn,Layer_1_ffn,Layer_2_attn,Layer_2_ffn,Layer_3_attn,Layer_3_ffn,Layer_4_attn,Layer_4_ffn,Layer_5_attn,Layer_5_ffn,Layer_6_attn,Layer_6_ffn,Layer_7_attn,Layer_7_ffn,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_11_attn,Layer_11_ffn"
PATHS_A="embed,Layer_0_attn,Layer_1_attn,Layer_2_attn,Layer_3_attn,Layer_4_attn,Layer_5_attn,Layer_6_attn,Layer_7_attn,Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_11_attn"

# ── Experiment B: text = last-3 attn only ────────────────────────────────────
echo "====== [GPU1 ClearCLIP] Exp B: text=late3_attn ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- B | $DS ---"
    python eval.py --config $CFG --text-active-paths "$PATHS_B"
    echo "Done: B $DS"
done

# ── Experiment C: text = drop L10 ffn ────────────────────────────────────────
echo "====== [GPU1 ClearCLIP] Exp C: text=drop_L10_ffn ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- C | $DS ---"
    python eval.py --config $CFG --text-active-paths "$PATHS_C"
    echo "Done: C $DS"
done

# ── Experiment A: text = all attn (no FFN) ───────────────────────────────────
echo "====== [GPU1 ClearCLIP] Exp A: text=all_attn ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- A | $DS ---"
    python eval.py --config $CFG --text-active-paths "$PATHS_A"
    echo "Done: A $DS"
done

# ── Experiment D: text=all_attn + vision=cls_attn_routing(ffn,L2) ────────────
echo "====== [GPU1 ClearCLIP] Exp D: text=all_attn + vision=CAR_ffn ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- D | $DS ---"
    python eval.py --config $CFG \
        --text-active-paths "$PATHS_A" \
        --weight-policy cls_attn_routing \
        --car-attn-layer 2 --car-target ffn \
        --car-late-start 8 --car-alpha 0.3
    echo "Done: D $DS"
done

# ── Experiment E: text = gradual FFN decay (L8×0.8, L9×0.6, L10×0.4, L11×0.2)
echo "====== [GPU1 ClearCLIP] Exp E: text=ffn_decay(start=8,min=0.2) ======"
for DS in "${DATASETS[@]}"; do
    CFG="${CFGDIR}/cfg_${DS}.py"
    echo "--- E | $DS ---"
    python eval.py --config $CFG \
        --text-ffn-decay \
        --text-ffn-decay-start 8 \
        --text-ffn-decay-min 0.2
    echo "Done: E $DS"
done

echo "====== GPU1 ClearCLIP ALL DONE ======"
