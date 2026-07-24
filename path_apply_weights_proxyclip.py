#!/usr/bin/env python3
"""
path_apply_weights_proxyclip.py

Applies the weight vectors already discovered under maskedclip-mode analysis
(Phase 2 shared core, Phase 3 shared+residual) directly under the REAL
ProxyCLIP method (attn_type=proxyclip, DINO proxy attention) via
path_realdata_proxyclip.setup_proxyclip, to see whether they transfer.

No search here -- just three evaluations per (backbone, dataset) context:
  uniform (all=1.0), shared-only (Phase 2), shared+residual (Phase 3).

Usage:
  python path_apply_weights_proxyclip.py --model vitb16 --dataset voc21 --n-images 150
"""
import argparse
import json
import os

from path_realdata_proxyclip import setup_proxyclip

MODELS = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip']
DATASETS = ['voc21', 'cityscapes']


def run(model_key, dataset_key, n_images, out_dir='path_analysis_results'):
    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | applying discovered weights under TRUE ProxyCLIP\n{"="*65}')
    path_keys, gpu_paths, base_sum, evaluate = setup_proxyclip(model_key, dataset_key, n_images)
    deltas = {k: gpu_paths[k].float() for k in path_keys}

    def eval_w(w):
        cumsum = base_sum.clone()
        for k in path_keys:
            wk = w.get(k, 1.0)
            if wk != 1.0:
                cumsum = cumsum - (1.0 - wk) * deltas[k]
        return evaluate(cumsum)

    uniform_w = {k: 1.0 for k in path_keys}
    uniform_v = eval_w(uniform_w)
    print(f'  uniform:        mIoU={uniform_v[0]:.3f}  align={uniform_v[1]:.4f}')

    with open(os.path.join(out_dir, 'path_shared_core_phase2.json')) as f:
        shared_w = json.load(f)['final_weights']
    shared_v = eval_w(shared_w)
    print(f'  shared-only:    mIoU={shared_v[0]:.3f}  align={shared_v[1]:.4f}'
          f'  (delta {shared_v[0]-uniform_v[0]:+.3f})')

    residual_path = os.path.join(out_dir, f'path_residual_ar_{dataset_key}_{model_key}.json')
    full_v = None
    full_w = None
    if os.path.exists(residual_path):
        with open(residual_path) as f:
            full_w = json.load(f)['final_weights']
        full_v = eval_w(full_w)
        print(f'  shared+residual: mIoU={full_v[0]:.3f}  align={full_v[1]:.4f}'
              f'  (delta {full_v[0]-uniform_v[0]:+.3f})')
    else:
        print(f'  [no residual file found at {residual_path}]')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images,
        'uniform': {'miou': uniform_v[0], 'alignment': uniform_v[1]},
        'shared_only': {'miou': shared_v[0], 'alignment': shared_v[1], 'weights': shared_w},
        'shared_plus_residual': ({'miou': full_v[0], 'alignment': full_v[1], 'weights': full_w}
                                  if full_v is not None else None),
    }
    out_path = os.path.join(out_dir, f'path_apply_weights_proxyclip_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--n-images', type=int, default=150)
    p.add_argument('--out-dir', default='path_analysis_results')
    args = p.parse_args()
    run(args.model, args.dataset, args.n_images, args.out_dir)
