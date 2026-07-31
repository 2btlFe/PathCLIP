cd "$(dirname "$0")"

GPU=0
MODEL=vitb16
N_IMAGES=150
N_CLUSTERS=5
ATTN_LAYERS=3,4
N_ROUNDS=5
ANNEAL_FLOORS=0.5,0.3,0.0,0.0,0.0
PAIR_DELTA=0.2
OUT_DIR=path_analysis_results


# 1. Weights Search
LOGFILE=$(mktemp)
CUDA_VISIBLE_DEVICES=${GPU} python path_weight_search_unsup.py \
    --model "${MODEL}" --n-images "${N_IMAGES}" --n-clusters "${N_CLUSTERS}" \
    --attn-layers "${ATTN_LAYERS}" --n-rounds "${N_ROUNDS}" \
    --anneal-floors "${ANNEAL_FLOORS}" --pair-delta "${PAIR_DELTA}" \
    --out-dir "${OUT_DIR}" | tee "${LOGFILE}"
WEIGHTS_JSON=$(grep '^Saved ->' "${LOGFILE}" | sed 's/^Saved -> //')
rm -f "${LOGFILE}"


# 2. Eval Dataset
mkdir -p work_logs
for dataset in voc21
do
  configs=configs/cfg_${dataset}.py
  wd="work_logs/weight_search_unsup/${MODEL}/${dataset}"
  mkdir -p "${wd}"

  CUDA_VISIBLE_DEVICES=${GPU} python3 eval.py --config "${cfg}" --work-dir "${wd}" \
      --weight-policy custom --visual-custom-weights "${WEIGHTS_STR}"
done

