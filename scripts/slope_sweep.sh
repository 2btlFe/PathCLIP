#!/bin/bash
# ============================================================
# slope_sweep.sh — Start × Tail 2D weight sweep
#
# Usage:
#   bash slope_sweep.sh <GPU_ID> <MODEL> <CONFIG_SUFFIX> <OUTPUT_TAG>
#
# Arguments:
#   GPU_ID        : CUDA device index (0, 1, ...)
#   MODEL         : output directory name (e.g. openai, openclip, metaclip)
#   CONFIG_SUFFIX : suffix appended to cfg_{DATASET}{SUFFIX}.py
#                   - OpenAI     : ""  (uses cfg_voc21.py, etc.)
#                   - OpenCLIP   : "_openclip_b16"
#                   - MetaCLIP   : "_metaclip_b16"
#   OUTPUT_TAG    : subdirectory under outputs/slope_sweep/ (defaults to MODEL)
#
# Examples:
#   bash slope_sweep.sh 0 openai ""              openai
#   bash slope_sweep.sh 1 openclip _openclip_b16 openclip
#   bash slope_sweep.sh 0 metaclip _metaclip_b16 metaclip
#
# Weight design (per layer j = 0..10, SAME weight applied to attn_j and ffn_j):
#   j <= START          : weight = 1.0   (plateau)
#   START < j <= 10     : linear from 1.0 (at START) down to TAIL (at L10)
#   TAIL = 1.0          : uniform (all ones)
# conv is fixed at 1.0.
#
# Applied via eval.py's --weight-policy custom --visual-custom-weights, which
# takes a flat positional array [conv, Layer_0_attn, Layer_0_ffn, Layer_1_attn, ...].
#
# Grid:
#   START in {0, 2, 4, 6, 8}
#   TAIL  in {0.10, 0.20, 0.33, 0.50, 0.67, 1.00}
#   => 30 variants x 8 datasets = 240 runs per model
# ============================================================

GPU_ID="${1:-0}"
MODEL="${2:-openai}"
CONFIG_SUFFIX="${3:-}"
OUTPUT_TAG="${4:-$MODEL}"

export CUDA_VISIBLE_DEVICES=$GPU_ID
PATHCLIP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PATHCLIP_DIR"

DATASETS=(voc21 voc20 city_scapes coco_object context59 context60 ade20k coco_stuff164k)
STARTS=(0 2 4 6 8)
TAILS=(0.10 0.20 0.33 0.50 0.67 1.00)

declare -A TAIL_LABEL
TAIL_LABEL[0.10]="010"
TAIL_LABEL[0.20]="020"
TAIL_LABEL[0.33]="033"
TAIL_LABEL[0.50]="050"
TAIL_LABEL[0.67]="067"
TAIL_LABEL[1.00]="100"

# Builds the FULL positional array for --visual-custom-weights:
# [conv=1.0, Layer_0_attn, Layer_0_ffn, Layer_1_attn, Layer_1_ffn, ...]
# with attn_j == ffn_j == the slope value at layer j (per the plateau+ramp design above).
make_weights() {
    python3 -c "
S, T = $1, $2
w = []
for j in range(11):
    if j <= S or T >= 1.0:
        w.append(1.0)
    else:
        t = (j - S) / (10 - S)
        w.append(round(1.0 - (1.0 - T) * t, 4))
full = [1.0]
for wj in w:
    full += [wj, wj]
print(full)
"
}

echo "============================================================"
echo "slope_sweep: GPU=${GPU_ID}  model=${MODEL}  config_suffix=${CONFIG_SUFFIX}"
echo "output: outputs/slope_sweep/${OUTPUT_TAG}"
echo "total runs: $((${#STARTS[@]} * ${#TAILS[@]} * ${#DATASETS[@]}))"
echo "============================================================"

for S in "${STARTS[@]}"; do
    for T in "${TAILS[@]}"; do
        TLABEL="${TAIL_LABEL[$T]}"
        name="s${S}_t${TLABEL}"
        W=$(make_weights $S $T)
        for DS in "${DATASETS[@]}"; do
            wd="outputs/slope_sweep/${OUTPUT_TAG}/${name}/${DS}"
            # skip if already done
            if find "$wd" -name "*.json" 2>/dev/null | grep -q .; then
                echo "[SKIP] ${OUTPUT_TAG} | ${name} | ${DS}"
                continue
            fi
            mkdir -p "$wd"
            echo "--- ${OUTPUT_TAG} | ${name} | ${DS} | w=${W} ---"
            python eval.py \
                --config "configs/cfg_${DS}${CONFIG_SUFFIX}.py" \
                --attn-type maskedclip \
                --weight-policy custom \
                --visual-custom-weights "$W" \
                --work-dir "$wd"
        done
    done
done

echo "=== slope_sweep DONE: ${OUTPUT_TAG} ==="
