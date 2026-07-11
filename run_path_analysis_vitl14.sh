#!/bin/bash
cd /workspace/ssd0/byeongcheol/pathclip/PathCLIP
until ! ps aux | grep -q "[p]ath_analysis.*vitb16"; do sleep 30; done
echo "vitb16 done, starting vitl14"
CUDA_VISIBLE_DEVICES=0 python -u path_analysis.py --model vitl14 --n-images 500 > logs/path_analysis_vitl14.log 2>&1
echo "vitl14 done"
