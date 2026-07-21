#!/usr/bin/env python3
"""
path_conditional_importance_exhaustive.py

Stage-1 pilot for Conditional Path Importance, following the user's exact
design: for a small focal path set P = {Layer_8_attn, Layer_9_attn,
Layer_10_attn, Layer_10_ffn}, enumerate ALL 2^|P| = 16 binary
configurations (each path in {0 (dropped), 1 (baseline)}), evaluate the
real discrete score S (mIoU, alignment) at every one of the 16 states, and
from those 16 evaluations extract -- with no extra evaluations needed --
each path's conditional suppression gain

  C_i(w_-i) = S(w_i=0, w_-i) - S(w_i=1, w_-i)

across all 2^3 = 8 conditions of the other 3 paths, for every path i in P.
Positive C_i = suppressing path i is beneficial under that condition;
negative = keeping it is beneficial.

Also computes:
  - summary stats per path: mean/std/P(C_i>0)/baseline-condition gain/
    sign-flip-rate (relative to the all-others-at-baseline condition)
  - the conditional influence matrix M_{j->i} = E[C_i(w_j=0) - C_i(w_j=1)]
    (averaged over the remaining free dims), giving a DIRECTED influence
    graph among the focal paths.

16 evaluations per (backbone, dataset) -- cheap, reuses the same
capture-once-recombine-many-times discrete evaluate() from
path_interaction_surface_optimize.py.

Usage:
  python path_conditional_importance_exhaustive.py --model vitb16 --dataset voc21 --n-images 24
"""
import os, sys, json, argparse, itertools
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
from path_interaction_surface_optimize import setup, DATASETS

MODELS = pa.MODELS
DEVICE = pa.DEVICE

FOCAL_PATHS = ['Layer_8_attn', 'Layer_9_attn', 'Layer_10_attn', 'Layer_10_ffn']


def run_exhaustive(model_key, dataset_key, n_images, out_dir, focal_paths=FOCAL_PATHS):
    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | exhaustive {len(focal_paths)}-path conditional importance\n{"="*65}')
    path_keys, gpu_paths, base_sum, evaluate = setup(model_key, dataset_key, n_images)
    deltas = {k: gpu_paths[k].float() for k in focal_paths}
    P = len(focal_paths)

    states = list(itertools.product([0, 1], repeat=P))
    results = {}
    for state in states:
        cumsum = base_sum.clone()
        for k, bit in zip(focal_paths, state):
            if bit == 0:
                cumsum = cumsum - deltas[k]
        results[state] = evaluate(cumsum)
    print(f'  {len(states)} states evaluated. baseline (all=1): mIoU={results[tuple([1]*P)][0]:.3f} '
          f'align={results[tuple([1]*P)][1]:.4f}')

    def other_indices(i):
        return [j for j in range(P) if j != i]

    conditional_gains = {}   # path -> list of {other_cond: {name:0/1}, gain_miou, gain_align}
    for i, path in enumerate(focal_paths):
        oidx = other_indices(i)
        seen = set()
        gains = []
        for state in states:
            key = tuple(state[j] for j in oidx)
            if key in seen:
                continue
            seen.add(key)
            s1 = list(state); s1[i] = 1
            s0 = list(state); s0[i] = 0
            v1 = results[tuple(s1)]
            v0 = results[tuple(s0)]
            gains.append({
                'other_cond': {focal_paths[j]: state[j] for j in oidx},
                'gain_miou': v0[0] - v1[0],
                'gain_alignment': v0[1] - v1[1],
            })
        conditional_gains[path] = gains

    summary = {}
    for path in focal_paths:
        gains = conditional_gains[path]
        vals = np.array([g['gain_miou'] for g in gains])
        baseline_gain = next(g['gain_miou'] for g in gains if all(v == 1 for v in g['other_cond'].values()))
        flip_rate = float(np.mean(np.sign(vals) != np.sign(baseline_gain))) if baseline_gain != 0 else None
        summary[path] = {
            'mean_gain_miou': float(vals.mean()),
            'std_gain_miou': float(vals.std()),
            'p_positive': float((vals > 0).mean()),
            'baseline_gain_miou': float(baseline_gain),
            'sign_flip_rate_vs_baseline': flip_rate,
            'min_gain_miou': float(vals.min()),
            'max_gain_miou': float(vals.max()),
        }
        print(f'  {path:16s} mean={summary[path]["mean_gain_miou"]:+.3f}  std={summary[path]["std_gain_miou"]:.3f}  '
              f'P(>0)={summary[path]["p_positive"]:.2f}  baseline={baseline_gain:+.3f}  '
              f'flip_rate={flip_rate if flip_rate is not None else float("nan"):.2f}')

    # conditional influence graph M_{j->i}
    influence = {}
    for i, path_i in enumerate(focal_paths):
        oidx_i = other_indices(i)
        gains_lookup = {tuple(sorted(g['other_cond'].items())): g['gain_miou'] for g in conditional_gains[path_i]}
        for j in oidx_i:
            path_j = focal_paths[j]
            remaining = [k for k in oidx_i if k != j]
            diffs = []
            seen_r = set()
            for state in states:
                rkey = tuple(state[k] for k in remaining)
                if rkey in seen_r:
                    continue
                seen_r.add(rkey)
                cond1 = {focal_paths[k]: (1 if k == j else state[k]) for k in oidx_i}
                cond0 = {focal_paths[k]: (0 if k == j else state[k]) for k in oidx_i}
                key1 = tuple(sorted(cond1.items()))
                key0 = tuple(sorted(cond0.items()))
                diffs.append(gains_lookup[key0] - gains_lookup[key1])
            influence[f'{path_j}->{path_i}'] = float(np.mean(diffs))

    print('  conditional influence M_{j->i} (mean over remaining dims):')
    for k, v in sorted(influence.items(), key=lambda x: -abs(x[1])):
        print(f'    {k:35s} {v:+.4f}')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images, '_focal_paths': focal_paths,
        'baseline': {'miou': results[tuple([1]*P)][0], 'alignment': results[tuple([1]*P)][1]},
        'conditional_gains': conditional_gains,
        'summary': summary,
        'influence': influence,
    }
    out_path = os.path.join(out_dir, f'path_cond_exhaustive_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--paths', default=','.join(FOCAL_PATHS))
    args = parser.parse_args()
    run_exhaustive(args.model, args.dataset, args.n_images, args.out_dir, args.paths.split(','))
