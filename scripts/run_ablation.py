#!/usr/bin/env python3
"""Run path ablation experiments sequentially on a given GPU.

Usage:
    python scripts/run_ablation.py --mode drop --gpu 0   # drop-one-path on GPU 0
    python scripts/run_ablation.py --mode only --gpu 1   # only-one-path on GPU 1
"""

import os
import subprocess
import argparse


def get_all_paths(n_layers):
    """Return ordered list of path keys matching transformer.py naming."""
    paths = ['conv']
    for i in range(n_layers):
        paths.append(f'Layer_{i}_attn')
        paths.append(f'Layer_{i}_ffn')
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['drop', 'only'], required=True,
                        help='drop: all paths except one; only: single path alone')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--config', default='configs/cfg_coco_stuff164k.py',
                        help='Base dataset config (relative to repo root)')
    parser.add_argument('--output-dir', default='ablation',
                        help='Root output directory (relative to repo root)')
    parser.add_argument('--n-layers', type=int, default=11,
                        help='Number of resblocks[:-1] layers (11 for ViT-B/16)')
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    all_paths = get_all_paths(args.n_layers)
    output_base = os.path.join(root_dir, args.output_dir, args.mode)

    total = len(all_paths)
    for idx, path_name in enumerate(all_paths, 1):
        if args.mode == 'drop':
            active = [p for p in all_paths if p != path_name]
            exp_name = f'drop_{path_name}'
        else:
            active = [path_name]
            exp_name = f'only_{path_name}'

        work_dir = os.path.join(output_base, exp_name)
        result_file = os.path.join(work_dir, 'results.txt')

        if os.path.exists(result_file):
            print(f'[{idx:02d}/{total}] SKIP  {exp_name}  (results.txt exists)')
            continue

        print(f'[{idx:02d}/{total}] RUN   {exp_name}  on GPU {args.gpu}')
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

        cmd = [
            'python', 'eval.py',
            '--config', args.config,
            '--work-dir', work_dir,
            '--active-paths', ','.join(active),
        ]
        ret = subprocess.run(cmd, env=env, cwd=root_dir)
        if ret.returncode != 0:
            print(f'        WARN: exited with code {ret.returncode}, continuing...')

    print(f'\nAll {args.mode} experiments finished.')


if __name__ == '__main__':
    main()
