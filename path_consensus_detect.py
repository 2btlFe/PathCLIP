#!/usr/bin/env python3
"""
path_consensus_detect.py

Phase 1 of Consensus-Gated Hierarchical AR (per user's methodology): given
the greedy-autoregressive FINAL weight for every path, across a set of
(backbone, dataset) contexts, classify each path as:

  - CONSENSUS_KEEP    : most contexts converge to w >= 0.55 (near/at baseline)
  - CONSENSUS_SUPPRESS: most contexts converge to w < 0.55
  - CONTESTED         : contexts disagree (no strong majority direction)

0.55 is the exact midpoint of the 5-point grid [0.1, 0.325, 0.55, 0.775, 1.0]
used by path_greedy_autoregressive_weights.py with --min-weight 0.1, so it's
a natural keep/suppress split point.

For each path we report: mean, std, per-context values, majority-direction
fraction at the requested context set, and consensus verdicts at three
agreement thresholds (0.70 / 0.80 / 0.90) so the user can see how sensitive
the classification is to strictness.

Usage:
  python path_consensus_detect.py --suffix _phase1_n150_minw0.1 \
      --models vitb16,vitb16_openclip,vitb16_metaclip,eva_b \
      --datasets voc21,cityscapes,ade20k
"""
import os, sys, json, argparse
import numpy as np

DEFAULT_MODELS = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip', 'eva_b']
DEFAULT_DATASETS = ['voc21', 'cityscapes', 'ade20k']
MIDPOINT = 0.55


def load_all(models, datasets, suffix, in_dir):
    data = {}
    missing = []
    for d in datasets:
        for m in models:
            fn = os.path.join(in_dir, f'path_greedy_autoregressive{suffix}_{d}_{m}.json')
            if os.path.exists(fn):
                with open(fn) as f:
                    data[(d, m)] = json.load(f)
            else:
                missing.append(fn)
    return data, missing


def detect(models, datasets, suffix, in_dir, thresholds=(0.70, 0.80, 0.90), midpoint=MIDPOINT):
    data, missing = load_all(models, datasets, suffix, in_dir)
    if missing:
        print(f'WARNING: {len(missing)} context file(s) missing:')
        for fn in missing:
            print(f'  {fn}')
    contexts = list(data.keys())
    n_ctx = len(contexts)
    if n_ctx == 0:
        raise RuntimeError('no contexts loaded')
    path_keys = data[contexts[0]]['_path_keys']

    rows = []
    for p in path_keys:
        vals = np.array([data[c]['autoregressive_final']['weights'][p] for c in contexts])
        is_keep = vals >= midpoint
        n_keep = int(is_keep.sum())
        n_suppress = n_ctx - n_keep
        majority_frac = max(n_keep, n_suppress) / n_ctx
        majority_dir = 'keep' if n_keep >= n_suppress else 'suppress'
        rows.append({
            'path': p, 'mean': float(vals.mean()), 'std': float(vals.std()),
            'n_keep': n_keep, 'n_suppress': n_suppress, 'majority_frac': majority_frac,
            'majority_dir': majority_dir,
            'per_context': {f'{c[1]}/{c[0]}': float(v) for c, v in zip(contexts, vals)},
        })

    rows.sort(key=lambda r: -r['majority_frac'])

    print(f'\n{"="*100}\nConsensus detection over {n_ctx} contexts: {[f"{m}/{d}" for d,m in contexts]}\n{"="*100}')
    print(f'{"path":16s} {"mean":>6s} {"std":>6s} {"keep":>5s} {"suppr":>6s} {"maj_frac":>9s} {"dir":>9s}')
    for r in rows:
        print(f"{r['path']:16s} {r['mean']:6.3f} {r['std']:6.3f} {r['n_keep']:5d} {r['n_suppress']:6d} "
              f"{r['majority_frac']:9.2f} {r['majority_dir']:>9s}")

    result = {'_contexts': [f'{m}/{d}' for d, m in contexts], '_path_keys': path_keys, 'rows': rows}
    for th in thresholds:
        consensus_keep = [r['path'] for r in rows if r['majority_dir'] == 'keep' and r['majority_frac'] >= th]
        consensus_suppress = [r['path'] for r in rows if r['majority_dir'] == 'suppress' and r['majority_frac'] >= th]
        contested = [r['path'] for r in rows if r['majority_frac'] < th]
        print(f'\n--- threshold >= {th:.0%} agreement ({int(np.ceil(th*n_ctx))}/{n_ctx} contexts) ---')
        print(f'  CONSENSUS_KEEP     ({len(consensus_keep)}): {consensus_keep}')
        print(f'  CONSENSUS_SUPPRESS ({len(consensus_suppress)}): {consensus_suppress}')
        print(f'  CONTESTED          ({len(contested)}): {contested}')
        result[f'threshold_{th}'] = {
            'consensus_keep': consensus_keep, 'consensus_suppress': consensus_suppress, 'contested': contested,
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', default=','.join(DEFAULT_MODELS))
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--suffix', default='_phase1_n150_minw0.1')
    parser.add_argument('--in-dir', default='path_analysis_results')
    parser.add_argument('--out-file', default='path_analysis_results/path_consensus_phase1.json')
    parser.add_argument('--thresholds', default='0.70,0.80,0.90')
    parser.add_argument('--midpoint', type=float, default=MIDPOINT,
                         help='keep/suppress split point; use grid midpoint, e.g. 0.65 for a [0.3,1.0] grid')
    args = parser.parse_args()
    result = detect(args.models.split(','), args.datasets.split(','), args.suffix, args.in_dir,
                     tuple(float(x) for x in args.thresholds.split(',')), args.midpoint)
    with open(args.out_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved -> {args.out_file}')
