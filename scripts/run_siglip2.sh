#!/bin/bash
# Usage:
#   bash scripts/run_siglip2.sh                        # proxyclip (default)
#   bash scripts/run_siglip2.sh --attn-type csa        # csa mode
#   GPU=1 bash scripts/run_siglip2.sh --attn-type csa  # on GPU 1
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=${GPU:-0} python eval.py --config configs/cfg_voc21_siglip2b.py "$@"
