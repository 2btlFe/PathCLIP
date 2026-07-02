#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

VIS="--weight-policy dual_stream --attn-start-layer 6 --attn-end-layer 11 \
  --attn-tail-start 4 --attn-tail-scale 0.80 --attn-last-scale 0.1875 \
  --ffn-start-layer 6 --ffn-end-layer 11"
RGN="--text-ffn-region-suppress --text-ffn-region-start 2 --text-ffn-region-end 10"

DATASETS=(cfg_voc21 cfg_city_scapes cfg_ade20k cfg_coco_stuff164k cfg_coco_object cfg_context59 cfg_context60 cfg_voc20)

# GPU0=ProxyCLIP, GPU1=ClearCLIP for same (dataset, variant) pair
run_pair_attn() {
  local dir0=$1 dir1=$2 extra_args=$3
  mkdir -p "$dir0" "$dir1"
  python3 eval.py --config "${dir0%/*}"/../../../configs/$(basename $(dirname $dir0)).py \
    --work-dir "$dir0" $VIS $extra_args > "${dir0}/run.log" 2>&1 &
  p0=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config "${dir1%/*}"/../../../configs/$(basename $(dirname $dir1)).py \
    --work-dir "$dir1" $VIS --attn-type clearclip $extra_args > "${dir1}/run.log" 2>&1 &
  p1=$!
  wait $p0 $p1
}

# Simpler: explicit loop
run_dataset_pair() {
  local cfg=$1 scale=$2 tag=$3
  local txt_args="$RGN --text-ffn-region-scale ${scale}"
  local dv="policy_results/openai/${cfg}/W3_${tag}_proxyclip"
  local dc="policy_results/openai/${cfg}/W3_${tag}_clearclip"
  mkdir -p "$dv" "$dc"

  python3 eval.py --config ./configs/${cfg}.py \
    --work-dir "$dv" $VIS $txt_args \
    > /tmp/w3_${tag}_${cfg}_proxy.log 2>&1 &
  p0=$!

  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/${cfg}.py \
    --work-dir "$dc" $VIS --attn-type clearclip $txt_args \
    > /tmp/w3_${tag}_${cfg}_clear.log 2>&1 &
  p1=$!

  wait $p0 $p1

  vp=$(grep mIoU "$dv/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  vc=$(grep mIoU "$dc/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  echo "  [${tag}] ${cfg}: ProxyCLIP=${vp:-FAIL}  ClearCLIP=${vc:-FAIL}"
}

# ClearCLIP baseline (no text modification)
run_clearclip_base() {
  local cfg=$1
  local d="policy_results/openai/${cfg}/clearclip_base"
  mkdir -p "$d"
  python3 eval.py --config ./configs/${cfg}.py \
    --work-dir "$d" --attn-type clearclip \
    > /tmp/clearbase_${cfg}.log 2>&1
  m=$(grep mIoU "$d/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  echo "  [clearclip_base] ${cfg}: ${m:-FAIL}"
}

echo "====== Phase 0: ClearCLIP baseline (4 datasets/GPU pair) ======"
for i in 0 1 2 3; do
  cfg0="${DATASETS[$((i*2))]}"
  cfg1="${DATASETS[$((i*2+1))]}"
  mkdir -p "policy_results/openai/${cfg0}/clearclip_base" "policy_results/openai/${cfg1}/clearclip_base"
  python3 eval.py --config ./configs/${cfg0}.py \
    --work-dir "policy_results/openai/${cfg0}/clearclip_base" --attn-type clearclip \
    > /tmp/clearbase_${cfg0}.log 2>&1 &
  p0=$!
  CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/${cfg1}.py \
    --work-dir "policy_results/openai/${cfg1}/clearclip_base" --attn-type clearclip \
    > /tmp/clearbase_${cfg1}.log 2>&1 &
  p1=$!
  wait $p0 $p1
  for cfg in "$cfg0" "$cfg1"; do
    m=$(grep mIoU "policy_results/openai/${cfg}/clearclip_base/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
    echo "  [clearclip_base] ${cfg}: ${m:-FAIL}"
  done
done

for scale_tag in "0.1:x01" "0.3:x03" "0.5:x05"; do
  scale="${scale_tag%%:*}"
  tag="${scale_tag##*:}"
  echo "====== W3_${tag} (j=2-9 ×${scale}): ProxyCLIP + ClearCLIP ======"
  for cfg in "${DATASETS[@]}"; do
    run_dataset_pair "$cfg" "$scale" "$tag"
  done
done

echo ""
echo "====== FINAL RESULTS ======"
printf "%-26s  %8s  %8s  %8s  %8s  %8s  %8s  %8s  %8s\n" \
  "config" "base_P" "base_C" "x01_P" "x01_C" "x03_P" "x03_C" "x05_P" "x05_C"

for cfg in "${DATASETS[@]}"; do
  bp=$(grep mIoU "policy_results/openai/${cfg}/mid80_last19/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  bc=$(grep mIoU "policy_results/openai/${cfg}/clearclip_base/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  x01p=$(grep mIoU "policy_results/openai/${cfg}/W3_x01_proxyclip/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  x01c=$(grep mIoU "policy_results/openai/${cfg}/W3_x01_clearclip/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  x03p=$(grep mIoU "policy_results/openai/${cfg}/W3_x03_proxyclip/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  x03c=$(grep mIoU "policy_results/openai/${cfg}/W3_x03_clearclip/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  x05p=$(grep mIoU "policy_results/openai/${cfg}/W3_x05_proxyclip/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  x05c=$(grep mIoU "policy_results/openai/${cfg}/W3_x05_clearclip/results.txt" 2>/dev/null | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)
  printf "%-26s  %8s  %8s  %8s  %8s  %8s  %8s  %8s  %8s\n" \
    "$cfg" "${bp:--}" "${bc:--}" "${x01p:--}" "${x01c:--}" "${x03p:--}" "${x03c:--}" "${x05p:--}" "${x05c:--}"
done
echo "ALL DONE"
