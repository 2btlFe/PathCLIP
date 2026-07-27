#!/usr/bin/env python3
"""
run_margin_uniform_eval.py

Apply vitb16 unsup_margin weights (OpenAI CLIP) uniformly to all 6 ProxyCLIP configs:
  models  × vitb16, vitb16_openclip, vitb16_metaclip
  datasets × voc21, cityscapes

Compares: uniform (all=1.0) vs margin_vitb16 for each (model, dataset).
"""
import json, os, sys, torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')

MODELS   = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip']
DATASETS = ['voc21', 'cityscapes']
N_IMAGES = 150

RESULTS_DIR = '/workspace/ssd0/byeongcheol/AAAI2027/PathCLIP_Analysis/PathCLIP/path_analysis_results'
MARGIN_JSON = os.path.join(
    RESULTS_DIR,
    'path_greedy_autoregressive_margin_k5_aw5_r5_imagenet_s300_vitb16.json')

# ── load vitb16 margin weights ────────────────────────────────────────────────
with open(MARGIN_JSON) as f:
    _d = json.load(f)
MARGIN_W = _d['autoregressive_final']['weights']

print('Loaded margin weights (vitb16):')
print('  conv:', MARGIN_W.get('conv', 1.0))
print('  attn:', [round(MARGIN_W.get(f'Layer_{i}_attn', 1.0), 2) for i in range(11)])
print('  ffn: ', [round(MARGIN_W.get(f'Layer_{i}_ffn',  1.0), 2) for i in range(11)])

# ── eval ──────────────────────────────────────────────────────────────────────
from path_realdata_proxyclip import setup_proxyclip

all_results = {}

for model_key in MODELS:
    for dataset_key in DATASETS:
        print(f'\n{"="*60}')
        print(f'  EVAL  {model_key} / {dataset_key}')
        print(f'{"="*60}')
        path_keys, gpu_paths, base_sum, evaluate = setup_proxyclip(
            model_key, dataset_key, N_IMAGES)
        deltas = {k: gpu_paths[k].float() for k in path_keys}

        def eval_w(w):
            cumsum = base_sum.clone()
            for k in path_keys:
                wk = w.get(k, 1.0)
                if wk != 1.0:
                    cumsum = cumsum - (1.0 - wk) * deltas[k]
            return evaluate(cumsum)

        # uniform baseline
        v_uni = eval_w({k: 1.0 for k in path_keys})
        print(f'  uniform     : mIoU={v_uni[0]:.3f}  align={v_uni[1]:.4f}')

        # margin (vitb16 weights applied to all models)
        margin_w = {k: MARGIN_W.get(k, 1.0) for k in path_keys}
        v_mar = eval_w(margin_w)
        delta = v_mar[0] - v_uni[0]
        print(f'  margin_vitb16: mIoU={v_mar[0]:.3f}  align={v_mar[1]:.4f}  delta={delta:+.3f}')

        all_results[(model_key, dataset_key)] = {
            'uniform': v_uni[0], 'margin_vitb16': v_mar[0]}
        torch.cuda.empty_cache()

# ── summary ───────────────────────────────────────────────────────────────────
print(f'\n\n{"="*70}')
print('  SUMMARY  (mIoU,  delta vs uniform in parens)')
print(f'{"="*70}')
print(f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}  {"margin_vitb16":>18s}')
print('-' * 70)
for model_key in MODELS:
    for dataset_key in DATASETS:
        r = all_results[(model_key, dataset_key)]
        u = r['uniform']
        m = r['margin_vitb16']
        print(f'{model_key:22s}  {dataset_key:12s}  {u:8.2f}  {m:8.2f}({m-u:+.2f})')

# save
out_path = os.path.join(RESULTS_DIR, 'margin_vitb16_uniform_proxyclip_results.json')
with open(out_path, 'w') as f:
    json.dump({f'{m}_{d}': v for (m, d), v in all_results.items()}, f, indent=2)
print(f'\nSaved → {out_path}')
