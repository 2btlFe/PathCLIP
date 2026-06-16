#!/bin/bash
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=${GPU:-0} python eval.py --config configs/cfg_voc21_eva02b.py --attn-type csa "$@"
