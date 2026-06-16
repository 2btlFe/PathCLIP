#!/usr/bin/env python3
"""Print policy sweep results as a table.

Usage:
    python scripts/show_policy_results.py
    python scripts/show_policy_results.py --dataset voc21
"""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BACKBONES = ['openai', 'openclip', 'metaclip', 'eva02']
POLICIES  = ['uniform', 'bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive']
DATASETS  = ['voc21', 'cityscapes']


def read_miou(backbone, dataset, policy):
    path = os.path.join(ROOT, 'policy_results', backbone, dataset, policy, 'results.txt')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            if line.startswith('mIoU'):
                try:
                    return float(line.split(':')[1].strip())
                except Exception:
                    pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', nargs='+', default=DATASETS, choices=DATASETS)
    args = parser.parse_args()

    for dataset in args.dataset:
        print(f'\n{"="*70}')
        print(f'Dataset: {dataset.upper()}')
        print(f'{"="*70}')

        # Header
        col_w = 18
        pol_w = 16
        header = f'{"Backbone":<{col_w}}' + ''.join(f'{p:<{pol_w}}' for p in POLICIES)
        print(header)
        print('-' * len(header))

        for backbone in BACKBONES:
            row = f'{backbone:<{col_w}}'
            best_val = -1
            cells = []
            for policy in POLICIES:
                v = read_miou(backbone, dataset, policy)
                cells.append(v)
                if v is not None and v > best_val:
                    best_val = v

            for policy, v in zip(POLICIES, cells):
                if v is None:
                    cell = f'{"--":<{pol_w}}'
                else:
                    s = f'{v:.2f}'
                    if v == best_val:
                        s = s + '*'   # mark best
                    cell = f'{s:<{pol_w}}'
                row += cell
            print(row)

        print(f'\n* = best policy for that backbone')


if __name__ == '__main__':
    main()
