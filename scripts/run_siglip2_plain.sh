#!/bin/bash
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=${GPU:-0} python eval.py --config configs/cfg_voc21_siglip2b.py --attn-type plain "$@"
