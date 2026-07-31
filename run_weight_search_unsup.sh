#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════
# Two-stage unsupervised "clust+loc" weight search pipeline:
#   1) search on ImageNet-S (no labels used, see path_weight_search_unsup.py)
#      -> per-path weight vector saved to path_analysis_results/*.json
#   2) evaluate that SAME weight vector on real benchmarks via
#      eval.py --weight-policy custom --visual-custom-weights '{...}'
#
# Usage:
#   bash run_weight_search_unsup.sh                 # run stage 1 + stage 2
#   bash run_weight_search_unsup.sh --skip-search    # reuse the most recent
#                                                     # stage-1 JSON, only run stage 2
# ════════════════════════════════════════════════════════════════
set -e
cd "$(dirname "$0")"

GPU=${GPU:-0}
MODEL=vitb16
N_IMAGES=150
N_CLUSTERS=5
ATTN_LAYERS=3,4
N_ROUNDS=5
ANNEAL_FLOORS=0.5,0.3,0.0,0.0,0.0
PAIR_DELTA=0.2
OUT_DIR=path_analysis_results

if [ "$1" != "--skip-search" ]; then
  echo "== Stage 1: unsupervised clust+loc weight search (ImageNet-S, GPU ${GPU}) =="
  LOGFILE=$(mktemp)
  CUDA_VISIBLE_DEVICES=${GPU} python3 path_weight_search_unsup.py \
      --model "${MODEL}" --n-images "${N_IMAGES}" --n-clusters "${N_CLUSTERS}" \
      --attn-layers "${ATTN_LAYERS}" --n-rounds "${N_ROUNDS}" \
      --anneal-floors "${ANNEAL_FLOORS}" --pair-delta "${PAIR_DELTA}" \
      --out-dir "${OUT_DIR}" | tee "${LOGFILE}"
  WEIGHTS_JSON=$(grep '^Saved ->' "${LOGFILE}" | sed 's/^Saved -> //')
  rm -f "${LOGFILE}"
else
  WEIGHTS_JSON=$(ls -t "${OUT_DIR}"/path_weight_search_unsup_${MODEL}_*.json | head -1)
  echo "== Stage 1 skipped, reusing ${WEIGHTS_JSON} =="
fi

if [ -z "${WEIGHTS_JSON}" ] || [ ! -f "${WEIGHTS_JSON}" ]; then
  echo "Could not find the stage-1 weights JSON, aborting." >&2
  exit 1
fi
echo ""
echo "Weights JSON: ${WEIGHTS_JSON}"
WEIGHTS_STR=$(python3 -c "import json; print(json.dumps(json.load(open('${WEIGHTS_JSON}'))['weights']))")
echo "Weights: ${WEIGHTS_STR}"

# ════════════════════════════════════════════════════════════════
# Stage 2: evaluate the SAME weight vector across CLIP backbones/datasets
# (matches the original sweep_mask_clust_full.py scope; add rows to
#  reuse this weight vector on more datasets/backbones)
# ════════════════════════════════════════════════════════════════
echo ""
echo "== Stage 2: evaluating on real benchmarks =="
mkdir -p work_logs
RESULTS_TSV=work_logs/weight_search_unsup_results.tsv

CONFIGS=(
  "vitb16          voc21      configs/cfg_voc21.py"
  "vitb16_metaclip voc21      configs/cfg_voc21_metaclip_b16.py"
  "vitb16          cityscapes configs/cfg_city_scapes.py"
  "vitb16_metaclip cityscapes configs/cfg_city_scapes_metaclip_b16.py"
)

for entry in "${CONFIGS[@]}"; do
  read -r backbone dataset cfg <<< "${entry}"
  wd="work_logs/weight_search_unsup/${backbone}/${dataset}"
  mkdir -p "${wd}"

  if [ -f "${wd}/results.txt" ]; then
    miou=$(grep '^mIoU:' "${wd}/results.txt" | tail -1 | awk '{print $2}')
    echo "[SKIP] ${backbone} / ${dataset}: mIoU=${miou} (already exists)"
  else
    echo "[RUN]  ${backbone} / ${dataset}"
    CUDA_VISIBLE_DEVICES=${GPU} python3 eval.py --config "${cfg}" --work-dir "${wd}" \
        --weight-policy custom --visual-custom-weights "${WEIGHTS_STR}"
    miou=$(grep '^mIoU:' "${wd}/results.txt" | tail -1 | awk '{print $2}')
    echo "[DONE] ${backbone} / ${dataset}: mIoU=${miou}"
  fi
  printf '%s\t%s\t%s\n' "${backbone}" "${dataset}" "${miou}" >> "${RESULTS_TSV}"
done

echo ""
echo "== Results (${RESULTS_TSV}) =="
cat "${RESULTS_TSV}"
