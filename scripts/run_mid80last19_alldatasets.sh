#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER_SITE="/workspace/hdd0/docker/rootfs/overlayfs/f5694c6e8d8997ec7dc59a7d481c9d1dcaa5e24979b3d76dda9b518eb679bdb6/opt/conda/lib/python3.10/site-packages"
export PYTHONPATH="$DOCKER_SITE${PYTHONPATH:+:$PYTHONPATH}"

ARGS="--weight-policy dual_stream \
  --attn-start-layer 6 --attn-end-layer 11 \
  --attn-tail-start 4 --attn-tail-scale 0.80 --attn-last-scale 0.1875 \
  --ffn-start-layer 6 --ffn-end-layer 11"

# GPU 0/1 쌍으로 실행
run_pair() {
  local cfg0=$1 cfg1=$2
  mkdir -p policy_results/openai/${cfg0}/mid80_last19
  echo "=== GPU0: ${cfg0} ==="
  python3 eval.py --config ./configs/${cfg0}.py \
    --work-dir ./policy_results/openai/${cfg0}/mid80_last19 \
    $ARGS > /tmp/mid80last19_${cfg0}.log 2>&1 &
  pid0=$!

  if [ -n "$cfg1" ]; then
    mkdir -p policy_results/openai/${cfg1}/mid80_last19
    echo "=== GPU1: ${cfg1} ==="
    CUDA_VISIBLE_DEVICES=1 python3 eval.py --config ./configs/${cfg1}.py \
      --work-dir ./policy_results/openai/${cfg1}/mid80_last19 \
      $ARGS > /tmp/mid80last19_${cfg1}.log 2>&1 &
    pid1=$!
    wait $pid0 $pid1
  else
    wait $pid0
  fi

  for cfg in "$cfg0" "$cfg1"; do
    [ -z "$cfg" ] && continue
    r="policy_results/openai/${cfg}/mid80_last19/results.txt"
    [ -f "$r" ] && echo "  -> ${cfg}: mIoU=$(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)"
  done
}

run_pair cfg_voc21         cfg_city_scapes
run_pair cfg_ade20k        cfg_ade847
run_pair cfg_coco_stuff164k cfg_coco_object
run_pair cfg_context59     cfg_context60
run_pair cfg_context459    cfg_voc20

echo ""
echo "=== FINAL RESULTS ==="
for cfg in cfg_voc21 cfg_city_scapes cfg_ade20k cfg_ade847 cfg_coco_stuff164k cfg_coco_object cfg_context59 cfg_context60 cfg_context459 cfg_voc20; do
  r="policy_results/openai/${cfg}/mid80_last19/results.txt"
  [ -f "$r" ] && echo "${cfg}: $(grep mIoU $r | tail -1 | grep -oP '[0-9]+\.[0-9]+' | tail -1)"
done
echo "ALL DONE"
