#!/usr/bin/env python3
"""
path_greedy_autoregressive_weights.py

Addresses a gap in the continuous-sampling conditional-importance analysis:
that analysis reports each path's SUPPRESS/ENHANCE verdict as a MARGINAL
effect, averaged over many random contexts of the other paths' weights.
Because paths interact (cancellation/reinforcement, established repeatedly
in this project), naively combining all per-path marginal verdicts into one
weight vector SIMULTANEOUSLY may not actually achieve the combined mIoU gain
the marginals suggest.

This script builds one coherent weight vector AUTOREGRESSIVELY (greedy
cyclic coordinate ascent) directly on the real discrete mIoU:

  1. Order paths by |single-path drop gain| at baseline (largest first) --
     i.e. how much dropping that ONE path alone (others=1) changes mIoU.
  2. Walking that order, for each path try a small candidate grid in [0,1],
     holding every OTHER path at its CURRENT value (already-decided ones at
     their chosen value, not-yet-decided ones still at baseline 1) -- pick
     the candidate that maximizes real mIoU, fix it, move to the next path.
  3. Repeat for `n_rounds` full sweeps (cyclic coordinate ascent) until the
     weight vector stops changing or the round budget is exhausted.

For comparison, also builds the NAIVE INDEPENDENT combo: each path's best
single-path value chosen in isolation (others=1), then all applied at once
-- this is what "combine the marginal verdicts" would give you. Comparing
its real mIoU against the autoregressive result directly tests whether
sequential conditioning actually matters here.

Usage:
  python path_greedy_autoregressive_weights.py --model vitb16 --dataset voc21 --n-images 24
"""
import os, sys, json, argparse, random
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
from path_interaction_surface_optimize import setup as setup_realdata
from path_interaction_surface_optimize import DATASETS as REALDATA_DATASETS
from path_conditional_importance_continuous import setup_imagenet_s

MODELS = pa.MODELS
DEVICE = pa.DEVICE

CANDIDATES = [0.0, 0.25, 0.5, 0.75, 1.0]
ORDER_MODES = ['gain_desc', 'gain_asc', 'natural', 'natural_rev', 'random']


def run_greedy(model_key, dataset_key, n_images, out_dir, candidates=CANDIDATES, n_rounds=3,
               order_mode='gain_desc', seed=0, out_suffix=''):
    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | greedy autoregressive weight construction '
          f'(grid={len(candidates)}, order={order_mode})\n{"="*65}')

    if dataset_key == 'imagenet_s':
        path_keys, gpu_paths, base_sum, evaluate = setup_imagenet_s(model_key, n_images)
    else:
        path_keys, gpu_paths, base_sum, evaluate = setup_realdata(model_key, dataset_key, n_images)

    deltas = {k: gpu_paths[k].float() for k in path_keys}
    P = len(path_keys)

    def eval_w(w):
        cumsum = base_sum.clone()
        for k in path_keys:
            wk = w[k]
            if wk != 1.0:
                cumsum = cumsum - (1.0 - wk) * deltas[k]
        return evaluate(cumsum)

    w1 = {k: 1.0 for k in path_keys}
    baseline_v = eval_w(w1)
    print(f'  baseline (all=1): mIoU={baseline_v[0]:.3f} align={baseline_v[1]:.4f}')

    # --- ordering: |single-path drop gain| at baseline ---
    single_drop_gain = {}
    single_drop_best = {}
    for k in path_keys:
        best_val, best_score = 1.0, baseline_v[0]
        for c in candidates:
            w = dict(w1); w[k] = c
            v = eval_w(w)
            if v[0] > best_score:
                best_score, best_val = v[0], c
        single_drop_gain[k] = best_score - baseline_v[0]
        single_drop_best[k] = best_val

    if order_mode == 'gain_desc':
        order = sorted(path_keys, key=lambda k: -abs(single_drop_gain[k]))
    elif order_mode == 'gain_asc':
        order = sorted(path_keys, key=lambda k: abs(single_drop_gain[k]))
    elif order_mode == 'natural':
        order = list(path_keys)
    elif order_mode == 'natural_rev':
        order = list(reversed(path_keys))
    elif order_mode == 'random':
        order = list(path_keys)
        random.Random(seed).shuffle(order)
    else:
        raise ValueError(f'unknown order_mode {order_mode}')
    print(f'  path order (mode={order_mode}, seed={seed}), first 8: {order[:8]}')

    # --- naive independent combo: apply each path's best-alone value simultaneously ---
    naive_w = {k: single_drop_best[k] for k in path_keys}
    naive_v = eval_w(naive_w)
    print(f'  naive independent combo: mIoU={naive_v[0]:.3f} (baseline {baseline_v[0]:.3f}, '
          f'delta={naive_v[0]-baseline_v[0]:+.3f})')

    # --- autoregressive / greedy cyclic coordinate ascent ---
    w = {k: 1.0 for k in path_keys}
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
        final_v = eval_w(w)
        print(f'  round {rnd+1}: mIoU={final_v[0]:.3f} align={final_v[1]:.4f} changed={changed}')
        history.append({'round': rnd + 1, 'weights': dict(w), 'miou': final_v[0], 'alignment': final_v[1]})
        if not changed:
            break

    final_v = eval_w(w)
    print(f'  FINAL autoregressive combo: mIoU={final_v[0]:.3f} (baseline {baseline_v[0]:.3f}, '
          f'delta={final_v[0]-baseline_v[0]:+.3f})  vs naive delta={naive_v[0]-baseline_v[0]:+.3f}')
    suppressed = {k: v for k, v in w.items() if v < 0.9}
    print(f'  paths suppressed (w<0.9) in final combo: {len(suppressed)} / {P}')
    for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
        print(f'    {k:16s} w={v:.2f}')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images, '_path_keys': path_keys,
        '_candidates': candidates, '_n_rounds_budget': n_rounds, '_order_mode': order_mode, '_seed': seed,
        'baseline': {'miou': baseline_v[0], 'alignment': baseline_v[1]},
        'order': order,
        'single_drop_gain': single_drop_gain,
        'single_drop_best': single_drop_best,
        'naive_combo': {'weights': naive_w, 'miou': naive_v[0], 'alignment': naive_v[1]},
        'autoregressive_history': history,
        'autoregressive_final': {'weights': w, 'miou': final_v[0], 'alignment': final_v[1]},
    }
    suffix = out_suffix if out_suffix else (f'_grid{len(candidates)}_order{order_mode}'
                                             if (len(candidates) != 5 or order_mode != 'gain_desc') else '')
    out_path = os.path.join(out_dir, f'path_greedy_autoregressive{suffix}_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(REALDATA_DATASETS.keys()) + ['imagenet_s'])
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--n-rounds', type=int, default=3)
    parser.add_argument('--grid-step', type=float, default=0.25, help='number of candidate intervals spanning [min-weight, 1.0], e.g. 0.25 -> 5 points')
    parser.add_argument('--min-weight', type=float, default=0.0, help='floor of the candidate grid (e.g. 0.1 to forbid fully zeroing out a path)')
    parser.add_argument('--order', default='gain_desc', choices=ORDER_MODES)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-suffix', default='')
    args = parser.parse_args()
    n_steps = int(round(1.0 / args.grid_step))
    candidates = [round(args.min_weight + i * (1.0 - args.min_weight) / n_steps, 4) for i in range(n_steps + 1)]
    run_greedy(args.model, args.dataset, args.n_images, args.out_dir, candidates, args.n_rounds,
               args.order, args.seed, args.out_suffix)
