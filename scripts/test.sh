#!/bin/bash
host='115.145.135.148'

Dataset=voc21
config=configs/cfg_${Dataset}.py
project_name="Default"  
work_dir="${project_name}/${Dataset}"

CUDA_VISIBLE_DEVICES=0 python eval.py \
        --config ${config} \
        --work-dir ${work_dir} \
        --show_dir ${work_dir}/visualize
