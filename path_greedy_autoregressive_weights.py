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


def anneal_candidates(fraction, anneal_stages, n_points):
    """fraction in (0,1]: position of this path within the visiting order (1/P .. P/P).
    anneal_stages: list of (threshold, floor) sorted ascending by threshold, e.g.
    [(0.2, 0.7), (0.8, 0.4), (1.0, 0.0)] -- the first stage whose threshold >= fraction
    determines the floor for this path; ceiling is always 1.0. Early-visited paths
    (small fraction) get the narrowest range so high-impact paths (visited first,
    since order is sorted by |gain| descending) can't overcommit to an extreme change
    before later paths' interactions are considered."""
    floor = anneal_stages[-1][1]
    for threshold, stage_floor in anneal_stages:
        if fraction <= threshold:
            floor = stage_floor
            break
    if n_points <= 1 or floor >= 1.0:
        return [1.0]
    return [round(floor + i * (1.0 - floor) / (n_points - 1), 4) for i in range(n_points)]


def run_greedy(model_key, dataset_key, n_images, out_dir, candidates=CANDIDATES, n_rounds=3,
               order_mode='gain_desc', seed=0, out_suffix='', anneal_stages=None, align_weight=0.0):
    """align_weight in [0,1]: the search score is
       (1-align_weight)*mIoU/100 + align_weight*alignment
       (mIoU normalized to [0,1] scale so it's commensurate with alignment before mixing).
       align_weight=0 (default) reproduces the original pure-mIoU search."""
    miou_weight = 1.0 - align_weight
    def score(v):
        return miou_weight * (v[0] / 100.0) + align_weight * v[1]

    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | greedy autoregressive weight construction '
          f'(grid={len(candidates)}, order={order_mode}, anneal={anneal_stages}, '
          f'score=miou*{miou_weight:.2f}+align*{align_weight:.2f})\n{"="*65}')

    if dataset_key.startswith('imagenet_s'):
        suffix = dataset_key[len('imagenet_s'):]
        dataset_size = int(suffix) if suffix else 300
        path_keys, gpu_paths, base_sum, evaluate = setup_imagenet_s(model_key, n_images, dataset_size=dataset_size)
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
    baseline_score = score(baseline_v)
    single_drop_gain = {}
    single_drop_best = {}
    for k in path_keys:
        best_val, best_score = 1.0, baseline_score
        for c in candidates:
            w = dict(w1); w[k] = c
            v = eval_w(w)
            if score(v) > best_score:
                best_score, best_val = score(v), c
        single_drop_gain[k] = best_score - baseline_score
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

    # --- per-path candidate list: annealed over BOTH position-in-order AND round number,
    # or fixed (same grid always) if anneal_stages is None.
    # combined_fraction = (round_index + position_fraction_within_round) / n_rounds increases
    # monotonically from round 1 / first-in-order (narrowest) to the last round / last-in-order
    # (widest) -- so a high-impact path visited first still only gets a narrow nudge in round 1,
    # but by the final round it is revisited with the FULL range, not stuck at its round-1 floor
    # forever. This directly implements "start conservative, get progressively bolder each round."
    n_points = len(candidates)

    def path_candidates(round_idx, pos_idx):
        if not anneal_stages:
            return candidates
        combined_fraction = (round_idx + (pos_idx + 1) / len(order)) / n_rounds
        return anneal_candidates(combined_fraction, anneal_stages, n_points)

    if anneal_stages:
        print('  annealed floors: round1/first={:.2f}  round1/last={:.2f}  '
              'round{}/first={:.2f}  round{}/last={:.2f}'.format(
                  path_candidates(0, 0)[0], path_candidates(0, len(order) - 1)[0],
                  n_rounds, path_candidates(n_rounds - 1, 0)[0],
                  n_rounds, path_candidates(n_rounds - 1, len(order) - 1)[0]))

    # --- autoregressive / greedy cyclic coordinate ascent ---
    w = {k: 1.0 for k in path_keys}
    history = []
    for rnd in range(n_rounds):
        changed = False
        for i, k in enumerate(order):
            cands = path_candidates(rnd, i)
            best_val, best_score = w[k], None
            for c in cands:
                w[k] = c
                v = eval_w(w)
                if best_score is None or score(v) > best_score:
                    best_score, best_val = score(v), c
            if abs(best_val - w[k]) > 1e-9:
                changed = True
            w[k] = best_val
        final_v = eval_w(w)
        print(f'  round {rnd+1}: mIoU={final_v[0]:.3f} align={final_v[1]:.4f} changed={changed}')
        history.append({'round': rnd + 1, 'weights': dict(w), 'miou': final_v[0], 'alignment': final_v[1]})
        if not changed and not anneal_stages:
            break  # with annealing, later rounds get wider ranges even if this round changed nothing

    final_v = eval_w(w)
    print(f'  FINAL autoregressive combo: mIoU={final_v[0]:.3f} align={final_v[1]:.4f} '
          f'score={score(final_v):.4f} (baseline score={baseline_score:.4f}, '
          f'delta={score(final_v)-baseline_score:+.4f})  vs naive score delta={score(naive_v)-baseline_score:+.4f}')
    suppressed = {k: v for k, v in w.items() if v < 0.9}
    print(f'  paths suppressed (w<0.9) in final combo: {len(suppressed)} / {P}')
    for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
        print(f'    {k:16s} w={v:.2f}')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images, '_path_keys': path_keys,
        '_candidates': candidates, '_n_rounds_budget': n_rounds, '_order_mode': order_mode, '_seed': seed,
        '_anneal_stages': anneal_stages, '_align_weight': align_weight,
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
    parser.add_argument('--dataset', required=True,
                         choices=list(REALDATA_DATASETS.keys()) + ['imagenet_s', 'imagenet_s50', 'imagenet_s300', 'imagenet_s919'])
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--n-rounds', type=int, default=3)
    parser.add_argument('--grid-step', type=float, default=0.25, help='number of candidate intervals spanning [min-weight, 1.0], e.g. 0.25 -> 5 points')
    parser.add_argument('--min-weight', type=float, default=0.0, help='floor of the candidate grid (e.g. 0.1 to forbid fully zeroing out a path)')
    parser.add_argument('--order', default='gain_desc', choices=ORDER_MODES)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-suffix', default='')
    parser.add_argument('--anneal', default='', help='Annealed Coordinate Ascent stages as '
                         '"frac:floor,frac:floor,..." sorted ascending, e.g. "0.2:0.7,0.8:0.4,1.0:0.0" -- '
                         'paths visited early in the order (highest |single-path gain|) get a narrow '
                         'candidate range near 1.0, paths visited late get the full range. '
                         'Overrides --min-weight for the main search (min-weight still sets the floor '
                         'for the single-path-gain ranking step).')
    parser.add_argument('--align-weight', type=float, default=0.0,
                         help='0..1: search score = (1-w)*mIoU/100 + w*alignment (mIoU normalized to '
                              '[0,1] so both terms are commensurate). 0=pure mIoU (default), 0.5=equal mix.')
    args = parser.parse_args()
    n_steps = int(round(1.0 / args.grid_step))
    candidates = [round(args.min_weight + i * (1.0 - args.min_weight) / n_steps, 4) for i in range(n_steps + 1)]
    anneal_stages = None
    if args.anneal:
        anneal_stages = sorted(((float(a), float(b)) for a, b in
                                 (pair.split(':') for pair in args.anneal.split(','))), key=lambda x: x[0])
    run_greedy(args.model, args.dataset, args.n_images, args.out_dir, candidates, args.n_rounds,
               args.order, args.seed, args.out_suffix, anneal_stages, args.align_weight)
