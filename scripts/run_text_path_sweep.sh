#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

# 고정: vision encoder = mid80_last_19
VIS="--weight-policy dual_stream --attn-start-layer 6 --attn-end-layer 11 --attn-tail-start 4 --attn-tail-scale 0.80 --attn-last-scale 0.1875 --ffn-start-layer 6 --ffn-end-layer 11"

run_voc() {
  local name=$1; shift
  local text_args="$@"
  mkdir -p policy_results/openai/voc21/txt_${name}
  python3 eval.py --config ./configs/cfg_voc21.py \
    --work-dir ./policy_results/openai/voc21/txt_${name} \
    $VIS $text_args > /tmp/text_${name}.log 2>&1
  r="policy_results/openai/voc21/txt_${name}/results.txt"
  [ -f "$r" ] \
    && echo "  ${name}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" \
    || echo "  ${name}: FAILED -- $(tail -2 /tmp/text_${name}.log | tr '\n' ' ')"
}

# === Pair 1: GPU0 = t0_baseline, GPU1 = t1_ffn_decay8_02 ===
echo "=== Pair 1 ==="
mkdir -p policy_results/openai/voc21/txt_t0_baseline
python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t0_baseline \
  $VIS > /tmp/text_t0_baseline.log 2>&1 &
p0=$!

mkdir -p policy_results/openai/voc21/txt_t1_ffn8_02
CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t1_ffn8_02 \
  $VIS --text-ffn-decay --text-ffn-decay-start 8 --text-ffn-decay-min 0.2 > /tmp/text_t1_ffn8_02.log 2>&1 &
p1=$!
wait $p0 $p1

for n in t0_baseline t1_ffn8_02; do
  r="policy_results/openai/voc21/txt_${n}/results.txt"
  [ -f "$r" ] && echo "  ${n}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" || echo "  ${n}: FAILED ($(tail -1 /tmp/text_${n}.log))"
done

# === Pair 2: GPU0 = t2_ffn9_02, GPU1 = t3_ffn10_01 ===
echo "=== Pair 2 ==="
mkdir -p policy_results/openai/voc21/txt_t2_ffn9_02
python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t2_ffn9_02 \
  $VIS --text-ffn-decay --text-ffn-decay-start 9 --text-ffn-decay-min 0.2 > /tmp/text_t2_ffn9_02.log 2>&1 &
p0=$!

mkdir -p policy_results/openai/voc21/txt_t3_ffn10_01
CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t3_ffn10_01 \
  $VIS --text-ffn-decay --text-ffn-decay-start 10 --text-ffn-decay-min 0.1 > /tmp/text_t3_ffn10_01.log 2>&1 &
p1=$!
wait $p0 $p1

for n in t2_ffn9_02 t3_ffn10_01; do
  r="policy_results/openai/voc21/txt_${n}/results.txt"
  [ -f "$r" ] && echo "  ${n}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" || echo "  ${n}: FAILED ($(tail -1 /tmp/text_${n}.log))"
done

# === Pair 3: GPU0 = t4_late8_05, GPU1 = t5_late10_05 ===
echo "=== Pair 3 ==="
mkdir -p policy_results/openai/voc21/txt_t4_late8_05
python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t4_late8_05 \
  $VIS --text-late-emphasis --text-late-start 8 --text-early-scale 0.5 > /tmp/text_t4_late8_05.log 2>&1 &
p0=$!

mkdir -p policy_results/openai/voc21/txt_t5_late10_05
CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t5_late10_05 \
  $VIS --text-late-emphasis --text-late-start 10 --text-early-scale 0.5 > /tmp/text_t5_late10_05.log 2>&1 &
p1=$!
wait $p0 $p1

for n in t4_late8_05 t5_late10_05; do
  r="policy_results/openai/voc21/txt_${n}/results.txt"
  [ -f "$r" ] && echo "  ${n}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" || echo "  ${n}: FAILED ($(tail -1 /tmp/text_${n}.log))"
done

# === Pair 4: GPU0 = t6_attn_only, GPU1 = t7_late_only ===
echo "=== Pair 4 ==="
mkdir -p policy_results/openai/voc21/txt_t6_attn_only
python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t6_attn_only \
  $VIS \
  --text-active-paths "embed,Layer_0_attn,Layer_1_attn,Layer_2_attn,Layer_3_attn,Layer_4_attn,Layer_5_attn,Layer_6_attn,Layer_7_attn,Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_11_attn" \
  > /tmp/text_t6_attn_only.log 2>&1 &
p0=$!

mkdir -p policy_results/openai/voc21/txt_t7_late_only
CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/cfg_voc21.py \
  --work-dir ./policy_results/openai/voc21/txt_t7_late_only \
  $VIS \
  --text-active-paths "embed,Layer_8_attn,Layer_8_ffn,Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn,Layer_11_attn,Layer_11_ffn" \
  > /tmp/text_t7_late_only.log 2>&1 &
p1=$!
wait $p0 $p1

for n in t6_attn_only t7_late_only; do
  r="policy_results/openai/voc21/txt_${n}/results.txt"
  [ -f "$r" ] && echo "  ${n}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" || echo "  ${n}: FAILED ($(tail -1 /tmp/text_${n}.log))"
done

echo ""
echo "=== FINAL RESULTS (text path sweep on VOC21, vision=mid80_last_19) ==="
for n in t0_baseline t1_ffn8_02 t2_ffn9_02 t3_ffn10_01 t4_late8_05 t5_late10_05 t6_attn_only t7_late_only; do
  r="policy_results/openai/voc21/txt_${n}/results.txt"
  [ -f "$r" ] && echo "  ${n}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)" || echo "  ${n}: NOT DONE"
done
echo "ALL DONE"
