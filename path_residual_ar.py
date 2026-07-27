#!/usr/bin/env python3
"""
path_residual_ar.py

Phase 3 of the consensus-gated hierarchical AR method: with the Phase 2
shared core (path_shared_core_ar.py output) FIXED, run a per-(backbone,
dataset) greedy autoregressive search on only the remaining CONTESTED paths
(the ones Phase 1 could not get cross-context agreement on).

w_final(context) = shared_core (7 paths, same everywhere) + residual(context)
                    (16 paths, tuned per (backbone, dataset))

Reports mIoU at three points for each context, so the marginal value of each
stage is visible:
  uniform (all=1.0) -> + shared core only (Phase 2) -> + residual (Phase 3)
and also the fully independent per-context AR result already computed in
Phase 0 (path_greedy_autoregressive_weights.py, n_images=150 pass) as the
"ceiling" -- how much of that ceiling does shared+residual recover.

Usage:
  python path_residual_ar.py --model vitb16 --dataset voc21 --n-images 150
"""
import argparse
import json
import os
import sys

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
from path_interaction_surface_optimize import setup as setup_realdata
from path_interaction_surface_optimize import DATASETS as REALDATA_DATASETS
from path_conditional_importance_continuous import setup_imagenet_s

MODELS = pa.MODELS
CANDIDATES = [round(0.1 * i, 1) for i in range(11)]


def run_residual(model_key, dataset_key, n_images, shared_weights, out_dir,
                  candidates=CANDIDATES, n_rounds=3, out_suffix=''):
    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | Phase 3 residual AR '
          f'(shared core fixed on {len(shared_weights)} paths)\n{"="*65}')

    if dataset_key.startswith('imagenet_s'):
        suffix = dataset_key[len('imagenet_s'):]
        dataset_size = int(suffix) if suffix else 300
        path_keys, gpu_paths, base_sum, evaluate = setup_imagenet_s(model_key, n_images, dataset_size=dataset_size)
    else:
        path_keys, gpu_paths, base_sum, evaluate = setup_realdata(model_key, dataset_key, n_images)
    deltas = {k: gpu_paths[k].float() for k in path_keys}

    def eval_w(w):
        cumsum = base_sum.clone()
        for k in path_keys:
            wk = w.get(k, 1.0)
            if wk != 1.0:
                cumsum = cumsum - (1.0 - wk) * deltas[k]
        return evaluate(cumsum)

    contested = [k for k in path_keys if k not in shared_weights]
    print(f'  shared (fixed): {list(shared_weights.keys())}')
    print(f'  contested (to optimize): {contested}')

    uniform_w = {k: 1.0 for k in path_keys}
    uniform_v = eval_w(uniform_w)

    w = dict(uniform_w)
    w.update(shared_weights)
    shared_v = eval_w(w)
    print(f'  uniform (all=1.0):       mIoU={uniform_v[0]:.3f}')
    print(f'  + shared core (Phase 2): mIoU={shared_v[0]:.3f}  (delta {shared_v[0]-uniform_v[0]:+.3f})')

    # --- ordering: |single-path gain| among contested paths, starting from shared-core state ---
    single_gain = {}
    for k in contested:
        best_score = shared_v[0]
        for c in candidates:
            trial = dict(w); trial[k] = c
            v = eval_w(trial)
            if abs(v[0] - shared_v[0]) > abs(best_score - shared_v[0]):
                best_score = v[0]
        single_gain[k] = best_score - shared_v[0]
    order = sorted(contested, key=lambda k: -abs(single_gain[k]))
    print(f'  order: {order}')

    # --- greedy cyclic coordinate ascent over contested paths only ---
    history = []
    for rnd in range(n_rounds):
        changed = False
        for k in order:
            best_val, best_score = w[k], None
            for c in candidates:
                w[k] = c
                v = eval_w(w)
                if best_score is None or v[0] > best_score:
                    best_score, best_val = v[0], c
            if abs(best_val - w[k]) > 1e-9:
                changed = True
            w[k] = best_val
        v = eval_w(w)
        print(f'  round {rnd+1}: mIoU={v[0]:.3f}  (delta over shared {v[0]-shared_v[0]:+.3f})  changed={changed}')
        history.append({'round': rnd + 1, 'weights': dict(w), 'miou': v[0]})
        if not changed:
            break

    final_v = eval_w(w)
    print(f'\n  FINAL (shared+residual): mIoU={final_v[0]:.3f}')
    print(f'    vs uniform:    {final_v[0]-uniform_v[0]:+.3f}')
    print(f'    vs shared only:{final_v[0]-shared_v[0]:+.3f}')

    ar_ceiling_path = os.path.join(out_dir, f'path_greedy_autoregressive_n150_{dataset_key}_{model_key}.json')
    ar_ceiling = None
    if os.path.exists(ar_ceiling_path):
        with open(ar_ceiling_path) as f:
            ar_ceiling = json.load(f)['autoregressive_final']['miou']
        print(f'    (own full-23-path AR ceiling from Phase 0: {ar_ceiling:.3f}, '
              f'recovered {100*(final_v[0]-uniform_v[0])/(ar_ceiling-uniform_v[0]):.1f}% of that gain)')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images,
        '_shared_weights': shared_weights, '_contested_paths': contested,
        'uniform_miou': uniform_v[0], 'shared_core_miou': shared_v[0],
        'single_gain': single_gain, 'order': order, 'history': history,
        'final_weights': w, 'final_miou': final_v[0],
        'own_full_ar_ceiling_miou': ar_ceiling,
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'path_residual_ar{out_suffix}_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=list(MODELS.keys()) + ['eva_b'])
    p.add_argument('--dataset', required=True,
                    choices=list(REALDATA_DATASETS.keys()) + ['imagenet_s', 'imagenet_s50', 'imagenet_s300', 'imagenet_s919'])
    p.add_argument('--n-images', type=int, default=150)
    p.add_argument('--out-dir', default='path_analysis_results')
    p.add_argument('--n-rounds', type=int, default=3)
    p.add_argument('--shared-weights-path', default='path_analysis_results/path_shared_core_phase2.json')
    p.add_argument('--out-suffix', default='')
    p.add_argument('--min-weight', type=float, default=0.0, help='floor of the candidate grid, e.g. 0.3')
    args = p.parse_args()
    with open(args.shared_weights_path) as f:
        shared_weights = json.load(f)['final_weights']
    candidates = [round(args.min_weight + i * (1.0 - args.min_weight) / 10, 4) for i in range(11)]
    run_residual(args.model, args.dataset, args.n_images, shared_weights, args.out_dir,
                 candidates=candidates, n_rounds=args.n_rounds, out_suffix=args.out_suffix)
