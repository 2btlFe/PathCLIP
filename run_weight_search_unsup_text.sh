cd "$(dirname "$0")"

GPU=0
MODEL=vitb16
N_IMAGES=150
N_CLUSTERS=5
TEMP=15
N_ROUNDS=5
CANDIDATES=0.5,0.6,0.7,0.8,0.9,1.0
ANNEAL_FLOORS=0.7,0.5,0.0,0.0,0.0
OUT_DIR=path_analysis_results


# 1. Weights Search
LOGFILE=$(mktemp)
CUDA_VISIBLE_DEVICES=${GPU} python path_weight_search_unsup_text.py \
    --model "${MODEL}" --anchor maskclip --score-mode cluster_mi \
    --n-clusters "${N_CLUSTERS}" --n-images "${N_IMAGES}" --temp "${TEMP}" \
    --n-rounds "${N_ROUNDS}" --candidates "${CANDIDATES}" --anneal-floors "${ANNEAL_FLOORS}" \
    --out-dir "${OUT_DIR}" | tee "${LOGFILE}"
WEIGHTS_JSON=$(grep '^Saved ->' "${LOGFILE}" | sed 's/^Saved -> //')
WEIGHTS_STR=$(python -c "import json; print(json.dumps(json.load(open('${WEIGHTS_JSON}'))['weights']))")
rm -f "${LOGFILE}"


# 2. Eval Dataset
mkdir -p work_logs
for dataset in voc21 #city_scapes
do
  cfg=configs/cfg_${dataset}.py
  wd="work_logs/weight_search_unsup_text/${MODEL}/${dataset}"
  mkdir -p "${wd}"

  CUDA_VISIBLE_DEVICES=${GPU} python eval.py --config "${cfg}" --work-dir "${wd}" \
      --text-custom-weights "${WEIGHTS_STR}"
done
