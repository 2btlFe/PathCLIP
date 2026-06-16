#!/usr/bin/env python3
"""Print ablation results as a sorted table.

Usage:
    python scripts/show_ablation_results.py --dir ablation
    python scripts/show_ablation_results.py --dir ablation_eva02
"""

import os
import argparse


def read_miou(result_file):
    with open(result_file) as f:
        for line in f:
            if line.startswith('mIoU:'):
                return float(line.split(':')[1].strip())
    return None


def collect(base_dir, mode):
    mode_dir = os.path.join(base_dir, mode)
    if not os.path.isdir(mode_dir):
        return []
    rows = []
    for exp in sorted(os.listdir(mode_dir)):
        result_file = os.path.join(mode_dir, exp, 'results.txt')
        if os.path.exists(result_file):
            miou = read_miou(result_file)
            rows.append((exp, miou))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='ablation')
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(root, args.dir)

    for mode in ('drop', 'only'):
        rows = collect(base, mode)
        if not rows:
            print(f'[{mode}] no results yet')
            continue
        rows_sorted = sorted(rows, key=lambda r: r[1] if r[1] is not None else -1, reverse=(mode == 'drop'))
        print(f'\n=== {mode.upper()} ({"higher = more important" if mode == "drop" else "higher = more informative"}) ===')
        print(f'{"Experiment":<30}  {"mIoU":>6}')
        print('-' * 40)
        for exp, miou in rows_sorted:
            val = f'{miou:.2f}' if miou is not None else '  N/A'
            print(f'{exp:<30}  {val:>6}')
        print(f'  ({len(rows)} / 23 complete)')


if __name__ == '__main__':
    main()
