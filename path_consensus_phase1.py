#!/usr/bin/env python3
"""
path_consensus_phase1.py

Phase 1 of the consensus-gated hierarchical AR method (see conversation):
given the per-(backbone, dataset) greedy-autoregressive-final weight vectors
(path_greedy_autoregressive_weights.py / _eva.py output, already interaction
-aware -- NOT the noisier single-path marginal probe), tag each path as

  SUPPRESS  : a strong majority of contexts converge to a low weight
  KEEP      : a strong majority converge to a high weight
  CONTESTED : contexts disagree (this is where per-backbone/per-cluster
              residual search is needed instead of a shared value)

Contexts here are (backbone, dataset) pairs. Only n_images is varied from
the earlier n_images=24 pass (now n_images=150, same grid-step=0.1,
same order=gain_desc, same 2 datasets) to cut down the sampling noise that
made the n_images=24 consensus check inconclusive for several paths.

Usage:
  python path_consensus_phase1.py
  python path_consensus_phase1.py --suffix _n150 --suppress-thresh 0.7 --vote-frac 0.75
"""
import argparse
import json
import os

import numpy as np

MODELS = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip', 'eva_b']
DATASETS = ['voc21', 'cityscapes']


def load_contexts(out_dir, suffix, datasets=None, models=None):
    datasets = datasets or DATASETS
    models = models or MODELS
    data = {}
    for ds in datasets:
        for m in models:
            fn = os.path.join(out_dir, f'path_greedy_autoregressive{suffix}_{ds}_{m}.json')
            with open(fn) as f:
                d = json.load(f)
            data[(m, ds)] = d['autoregressive_final']['weights']
    return data


def phase1(out_dir='path_analysis_results', suffix='_n150', suppress_thresh=0.7,
           keep_thresh=1.0, vote_frac=0.75, out_name='path_consensus_phase1.json', datasets=None, models=None):
    data = load_contexts(out_dir, suffix, datasets, models)
    contexts = list(data.keys())
    n_ctx = len(contexts)
    vote_needed = int(np.ceil(vote_frac * n_ctx))
    path_keys = list(next(iter(data.values())).keys())

    rows = {}
    for k in path_keys:
        vals = [data[c][k] for c in contexts]
        mean, std = float(np.mean(vals)), float(np.std(vals))
        votes = ['S' if v <= suppress_thresh else ('K' if v >= keep_thresh else '?') for v in vals]
        n_s, n_k = votes.count('S'), votes.count('K')
        if n_s >= vote_needed:
            tag = 'SUPPRESS'
        elif n_k >= vote_needed:
            tag = 'KEEP'
        else:
            tag = 'CONTESTED'
        rows[k] = {'values': dict(zip([f'{m}/{ds}' for m, ds in contexts], vals)),
                   'mean': mean, 'std': std, 'n_suppress_votes': n_s, 'n_keep_votes': n_k, 'tag': tag}

    consensus_suppress = [k for k in path_keys if rows[k]['tag'] == 'SUPPRESS']
    consensus_keep = [k for k in path_keys if rows[k]['tag'] == 'KEEP']
    contested = [k for k in path_keys if rows[k]['tag'] == 'CONTESTED']

    print(f'contexts ({n_ctx}): {contexts}')
    print(f'vote threshold: {vote_needed}/{n_ctx}  (suppress if w<={suppress_thresh}, keep if w>={keep_thresh})')
    print()
    print(f'{"path":16s}', *[f'{m[:4]}/{ds[:3]:>3s}' for m, ds in contexts], '   mean   std   tag')
    for k in path_keys:
        r = rows[k]
        vals = [r['values'][f'{m}/{ds}'] for m, ds in contexts]
        print(f'{k:16s}', *[f'{v:8.2f}' for v in vals], f'{r["mean"]:6.2f} {r["std"]:6.2f}  {r["tag"]}')

    print()
    print(f'consensus SUPPRESS ({len(consensus_suppress)}): {consensus_suppress}')
    print(f'consensus KEEP     ({len(consensus_keep)}): {consensus_keep}')
    print(f'CONTESTED          ({len(contested)}): {contested}')

    result = {
        '_contexts': [f'{m}/{ds}' for m, ds in contexts], '_suffix': suffix,
        '_suppress_thresh': suppress_thresh, '_keep_thresh': keep_thresh, '_vote_frac': vote_frac,
        'path_keys': path_keys, 'rows': rows,
        'consensus_suppress': consensus_suppress, 'consensus_keep': consensus_keep, 'contested': contested,
    }
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved -> {out_path}')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default='path_analysis_results')
    p.add_argument('--suffix', default='_n150')
    p.add_argument('--suppress-thresh', type=float, default=0.7)
    p.add_argument('--keep-thresh', type=float, default=1.0)
    p.add_argument('--vote-frac', type=float, default=0.75)
    p.add_argument('--datasets', default=None, help='comma-separated, default voc21,cityscapes')
    p.add_argument('--models', default=None, help='comma-separated, default vitb16,vitb16_openclip,vitb16_metaclip,eva_b')
    p.add_argument('--out-name', default='path_consensus_phase1.json')
    args = p.parse_args()
    ds = args.datasets.split(',') if args.datasets else None
    ms = args.models.split(',') if args.models else None
    phase1(args.out_dir, args.suffix, args.suppress_thresh, args.keep_thresh, args.vote_frac,
           out_name=args.out_name, datasets=ds, models=ms)
