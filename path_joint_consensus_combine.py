#!/usr/bin/env python3
"""
path_joint_consensus_combine.py

Phase 2 (combine step): reads the per-context exhaustive grids produced by
path_joint_consensus_grid.py / _eva.py (one JSON per (backbone, dataset)
context, all sharing the same consensus path set and candidate grid), and
picks the ONE combo that maximizes the AVERAGE normalized gain across all
contexts:

  normalized_gain(context, combo) = (miou[combo] - baseline_miou) / baseline_miou

Averaging the *normalized* (percentage) gain -- not raw mIoU -- is what
makes this fair across backbones/datasets whose baseline mIoU differs by a
large factor (e.g. Cityscapes ~8-20 vs VOC21 ~20-30 in the internal proxy).

Also reports, for comparison, each INDIVIDUAL context's own best combo (its
"selfish optimum") next to the shared combo's normalized gain in that same
context -- this shows how much a backbone/dataset "gives up" by accepting
the shared combo instead of its own optimum.

Usage:
  python path_joint_consensus_combine.py \
      --models vitb16,vitb16_openclip,vitb16_metaclip,eva_b \
      --datasets voc21,cityscapes,ade20k
"""
import os, sys, json, argparse
import numpy as np

DEFAULT_MODELS = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip', 'eva_b']
DEFAULT_DATASETS = ['voc21', 'cityscapes', 'ade20k']


def combine(models, datasets, in_dir, out_file):
    data = {}
    missing = []
    for d in datasets:
        for m in models:
            fn = os.path.join(in_dir, f'path_joint_grid_{d}_{m}.json')
            if os.path.exists(fn):
                with open(fn) as f:
                    data[(d, m)] = json.load(f)
            else:
                missing.append(fn)
    if missing:
        print(f'WARNING: missing {len(missing)} grid file(s):')
        for fn in missing:
            print(f'  {fn}')
    contexts = list(data.keys())
    if not contexts:
        raise RuntimeError('no grid files loaded')

    consensus_paths = data[contexts[0]]['_consensus_paths']
    for c in contexts:
        assert data[c]['_consensus_paths'] == consensus_paths, f'consensus path set mismatch in {c}'

    all_combo_keys = set(data[contexts[0]]['results'].keys())
    for c in contexts[1:]:
        all_combo_keys &= set(data[c]['results'].keys())
    all_combo_keys = sorted(all_combo_keys)

    norm_gain = {}   # combo_key -> list of per-context normalized gains
    for combo_key in all_combo_keys:
        gains = []
        for c in contexts:
            base = data[c]['baseline']['miou']
            miou = data[c]['results'][combo_key]['miou']
            gains.append((miou - base) / base if base != 0 else 0.0)
        norm_gain[combo_key] = gains

    avg_gain = {k: float(np.mean(v)) for k, v in norm_gain.items()}
    best_combo_key = max(avg_gain, key=avg_gain.get)
    best_combo = [float(x) for x in best_combo_key.split(',')]

    print(f'\n{"="*90}\nJoint consensus search over {len(contexts)} contexts, '
          f'{len(consensus_paths)} paths: {consensus_paths}\n{"="*90}')
    print(f'Evaluated {len(all_combo_keys)} shared combos.')
    print(f'\nBEST SHARED COMBO: {dict(zip(consensus_paths, best_combo))}')
    print(f'  avg normalized gain = {avg_gain[best_combo_key]:+.4f} ({avg_gain[best_combo_key]*100:+.2f}%)')

    print(f'\nPer-context: shared-combo gain vs that context\'s own best-combo gain (regret):')
    per_context_report = {}
    for c in contexts:
        base = data[c]['baseline']['miou']
        shared_miou = data[c]['results'][best_combo_key]['miou']
        shared_gain = (shared_miou - base) / base if base != 0 else 0.0
        own_best_key = max(data[c]['results'], key=lambda k: data[c]['results'][k]['miou'])
        own_best_miou = data[c]['results'][own_best_key]['miou']
        own_best_gain = (own_best_miou - base) / base if base != 0 else 0.0
        regret = own_best_gain - shared_gain
        d, m = c
        print(f'  {m:16s}/{d:12s} baseline={base:6.2f}  shared_gain={shared_gain:+.4f}  '
              f'own_best_gain={own_best_gain:+.4f}  regret={regret:+.4f}')
        per_context_report[f'{m}/{d}'] = {
            'baseline_miou': base, 'shared_combo_miou': shared_miou, 'shared_gain': shared_gain,
            'own_best_combo': dict(zip(consensus_paths, [float(x) for x in own_best_key.split(',')])),
            'own_best_miou': own_best_miou, 'own_best_gain': own_best_gain, 'regret': regret,
        }

    result = {
        '_contexts': [f'{m}/{d}' for d, m in contexts], '_consensus_paths': consensus_paths,
        'best_shared_combo': dict(zip(consensus_paths, best_combo)),
        'best_shared_avg_gain': avg_gain[best_combo_key],
        'per_context': per_context_report,
    }
    with open(out_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved -> {out_file}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', default=','.join(DEFAULT_MODELS))
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--in-dir', default='path_analysis_results')
    parser.add_argument('--out-file', default='path_analysis_results/path_joint_consensus_result.json')
    args = parser.parse_args()
    combine(args.models.split(','), args.datasets.split(','), args.in_dir, args.out_file)
