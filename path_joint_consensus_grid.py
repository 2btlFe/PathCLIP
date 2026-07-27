#!/usr/bin/env python3
"""
path_joint_consensus_grid.py

Phase 2 (per-context step) of Consensus-Gated Hierarchical AR: for ONE
(backbone, dataset) context, exhaustively evaluate every combination of the
consensus path set over a small candidate grid, holding every OTHER
(contested) path fixed at baseline 1.0. This produces a full lookup table
{combo -> (miou, alignment)} for that context, cheap because the consensus
set (identified by path_consensus_detect.py) is small.

The "joint" combination across contexts (averaging normalized gain to find
one shared weight assignment for the consensus set) is done OFFLINE by
path_joint_consensus_combine.py once all per-context grids are computed --
this avoids having to hold multiple backbones' models in GPU memory at once
(which isn't possible across repos anyway, per the open_clip collision
issue) and avoids relying on greedy/order-sensitive coordinate ascent for
this step, since exhaustive search over a small consensus set is cheap and
guarantees the per-context-grid is exact.

Usage:
  python path_joint_consensus_grid.py --model vitb16 --dataset voc21 \
      --paths conv,Layer_3_ffn,Layer_7_ffn,Layer_8_ffn,Layer_10_ffn \
      --n-images 150
"""
import os, sys, json, argparse, itertools
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
from path_interaction_surface_optimize import setup as setup_realdata
from path_interaction_surface_optimize import DATASETS as REALDATA_DATASETS
from path_conditional_importance_continuous import setup_imagenet_s

MODELS = pa.MODELS
DEFAULT_GRID = [0.1, 0.325, 0.55, 0.775, 1.0]
MAX_COMBOS = 20000


def run_grid(model_key, dataset_key, n_images, out_dir, consensus_paths, grid_values=DEFAULT_GRID):
    n_combos = len(grid_values) ** len(consensus_paths)
    if n_combos > MAX_COMBOS:
        raise ValueError(f'{n_combos} combos ({len(grid_values)}^{len(consensus_paths)}) exceeds MAX_COMBOS='
                          f'{MAX_COMBOS} -- use a coarser --grid (e.g. 0.1,0.55,1.0) or a smaller --paths set')

    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | joint consensus grid '
          f'({len(consensus_paths)} paths, {len(grid_values)}^{len(consensus_paths)}={n_combos} combos)\n{"="*65}')

    if dataset_key == 'imagenet_s':
        path_keys, gpu_paths, base_sum, evaluate = setup_imagenet_s(model_key, n_images)
    else:
        path_keys, gpu_paths, base_sum, evaluate = setup_realdata(model_key, dataset_key, n_images)

    deltas = {k: gpu_paths[k].float() for k in consensus_paths}
    baseline_v = evaluate(base_sum)
    print(f'  baseline (all=1): mIoU={baseline_v[0]:.3f} align={baseline_v[1]:.4f}')

    combos = list(itertools.product(grid_values, repeat=len(consensus_paths)))
    results = {}
    for i, combo in enumerate(combos):
        cumsum = base_sum.clone()
        for k, v in zip(consensus_paths, combo):
            if v != 1.0:
                cumsum = cumsum - (1.0 - v) * deltas[k]
        v_miou, v_align = evaluate(cumsum)
        results[combo] = (v_miou, v_align)
        if (i + 1) % 500 == 0 or i == len(combos) - 1:
            print(f'  combo {i+1}/{len(combos)}')

    best_combo = max(results, key=lambda c: results[c][0])
    print(f'  best combo (max mIoU): {dict(zip(consensus_paths, best_combo))} -> mIoU={results[best_combo][0]:.3f}')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images,
        '_consensus_paths': consensus_paths, '_grid': grid_values,
        'baseline': {'miou': baseline_v[0], 'alignment': baseline_v[1]},
        'results': {','.join(f'{v:.4g}' for v in combo): {'miou': v[0], 'alignment': v[1]}
                    for combo, v in results.items()},
    }
    out_path = os.path.join(out_dir, f'path_joint_grid_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(REALDATA_DATASETS.keys()) + ['imagenet_s'])
    parser.add_argument('--n-images', type=int, default=150)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--paths', required=True, help='comma-separated consensus path keys')
    parser.add_argument('--grid', default=','.join(str(g) for g in DEFAULT_GRID))
    args = parser.parse_args()
    grid_values = [float(x) for x in args.grid.split(',')]
    run_grid(args.model, args.dataset, args.n_images, args.out_dir, args.paths.split(','), grid_values)
