#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

VIS="--weight-policy dual_stream --attn-start-layer 6 --attn-end-layer 11 \
  --attn-tail-start 4 --attn-tail-scale 0.80 --attn-last-scale 0.1875 \
  --ffn-start-layer 6 --ffn-end-layer 11"
RGN="--text-ffn-region-suppress"

run_pair() {
  local n0=$1 a0=$2 n1=$3 a1=$4
  mkdir -p policy_results/openai/voc21/tv_${n0} policy_results/openai/voc21/tv_${n1}
  echo "=== GPU0: ${n0}  /  GPU1: ${n1} ==="
  python3 eval.py --config ./configs/cfg_voc21.py \
    --work-dir ./policy_results/openai/voc21/tv_${n0} $VIS $a0 > /tmp/tv_${n0}.log 2>&1 &
  p0=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_voc21.py \
    --work-dir ./policy_results/openai/voc21/tv_${n1} $VIS $a1 > /tmp/tv_${n1}.log 2>&1 &
  p1=$!
  wait $p0 $p1
  for n in "$n0" "$n1"; do
    r="policy_results/openai/voc21/tv_${n}/results.txt"
    [ -f "$r" ] \
      && echo "  ${n}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" \
      || echo "  ${n}: FAILED ($(tail -1 /tmp/tv_${n}.log))"
  done
}

# ── 축1: 억제 강도 (j=4-7 고정, scale만 변경) ─────────────────────────
echo "====== 축1: 억제 강도 (j=4-7) ======"
run_pair \
  "S1_j47_x01" "$RGN --text-ffn-region-start 4 --text-ffn-region-end 8 --text-ffn-region-scale 0.1" \
  "S2_j47_x03" "$RGN --text-ffn-region-start 4 --text-ffn-region-end 8 --text-ffn-region-scale 0.3"
# x05 = F_mid47 (이미 64.64)
run_pair \
  "S3_j47_x07" "$RGN --text-ffn-region-start 4 --text-ffn-region-end 8 --text-ffn-region-scale 0.7" \
  "S4_j47_x09" "$RGN --text-ffn-region-start 4 --text-ffn-region-end 8 --text-ffn-region-scale 0.9"

# ── 축2: 억제 구역 (scale=0.5 고정, 윈도우 이동) ──────────────────────
echo "====== 축2: 억제 구역 (×0.5, 4레이어 창) ======"
run_pair \
  "R1_j02_x05" "$RGN --text-ffn-region-start 0 --text-ffn-region-end 4 --text-ffn-region-scale 0.5" \
  "R2_j25_x05" "$RGN --text-ffn-region-start 2 --text-ffn-region-end 6 --text-ffn-region-scale 0.5"
# j4-7 = F_mid47 (이미 64.64)
run_pair \
  "R3_j58_x05" "$RGN --text-ffn-region-start 5 --text-ffn-region-end 9 --text-ffn-region-scale 0.5" \
  "R4_j79_x05" "$RGN --text-ffn-region-start 7 --text-ffn-region-end 11 --text-ffn-region-scale 0.5"

# ── 축3: 억제 범위 (j 중심 고정, 폭 변경) ─────────────────────────────
echo "====== 축3: 억제 범위 (scale=0.5) ======"
# narrow: j=5-6 (2개)
# medium: j=4-7 (4개, 이미 64.64)
# wide: j=3-8 (6개)
# full: j=0-11 (12개)
run_pair \
  "W1_j56_x05"   "$RGN --text-ffn-region-start 5 --text-ffn-region-end 7 --text-ffn-region-scale 0.5" \
  "W2_j38_x05"   "$RGN --text-ffn-region-start 3 --text-ffn-region-end 9 --text-ffn-region-scale 0.5"
run_pair \
  "W3_j2A_x05"   "$RGN --text-ffn-region-start 2 --text-ffn-region-end 10 --text-ffn-region-scale 0.5" \
  "W4_all_x05"   "$RGN --text-ffn-region-start 0 --text-ffn-region-end 12 --text-ffn-region-scale 0.5"

echo ""
echo "=== FINAL RESULTS (baseline=64.09, F_mid47=64.64) ==="
printf "%-18s  %8s  %s\n" "variant" "VOC21" "description"
printf "%-18s  %8s  %s\n" "baseline"   "64.09" "no text modification"
printf "%-18s  %8s  %s\n" "F_mid47_05" "64.64" "j=4-7 ×0.5 (reference)"

declare -A DESCS
DESCS[S1_j47_x01]="j=4-7 ×0.1 (extreme)"
DESCS[S2_j47_x03]="j=4-7 ×0.3"
DESCS[S3_j47_x07]="j=4-7 ×0.7"
DESCS[S4_j47_x09]="j=4-7 ×0.9 (lightest)"
DESCS[R1_j02_x05]="j=0-3 ×0.5 (early)"
DESCS[R2_j25_x05]="j=2-5 ×0.5"
DESCS[R3_j58_x05]="j=5-8 ×0.5"
DESCS[R4_j79_x05]="j=7-10 ×0.5 (late)"
DESCS[W1_j56_x05]="j=5-6 ×0.5 (narrow)"
DESCS[W2_j38_x05]="j=3-8 ×0.5 (wide)"
DESCS[W3_j2A_x05]="j=2-9 ×0.5 (wider)"
DESCS[W4_all_x05]="j=0-11 ×0.5 (all)"

for n in S1_j47_x01 S2_j47_x03 S3_j47_x07 S4_j47_x09 \
         R1_j02_x05 R2_j25_x05 R3_j58_x05 R4_j79_x05 \
         W1_j56_x05 W2_j38_x05 W3_j2A_x05 W4_all_x05; do
  r="policy_results/openai/voc21/tv_${n}/results.txt"
  m=$([ -f "$r" ] && grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1 || echo "N/A")
  printf "%-18s  %8s  %s\n" "$n" "$m" "${DESCS[$n]}"
done
echo "ALL DONE"
