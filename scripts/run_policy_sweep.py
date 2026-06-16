#!/usr/bin/env python3
"""Run all weight-policy × backbone × dataset experiments.

Usage:
    python scripts/run_policy_sweep.py --gpu 0           # all on GPU 0
    python scripts/run_policy_sweep.py --gpu 0 --gpu 1   # alternate GPUs
    python scripts/run_policy_sweep.py --gpu 0 --backbone openai metaclip
    python scripts/run_policy_sweep.py --gpu 0 --dataset voc21
    python scripts/run_policy_sweep.py --gpu 0 --policy bell text_align
"""
import argparse
import os
import subprocess
import sys
import itertools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Configuration ─────────────────────────────────────────────────────────────

BACKBONES = {
    'openai': {
        'voc21':       'configs/cfg_voc21.py',
        'cityscapes':  'configs/cfg_city_scapes.py',
        'ablation_dir': {
            'voc21':      'ablation',
            'cityscapes': 'ablation_cityscapes_openai',
        },
    },
    'openclip': {
        'voc21':       'configs/cfg_voc21_openclip_b16.py',
        'cityscapes':  'configs/cfg_cityscapes_openclip_b16.py',
        'ablation_dir': {
            'voc21':      'ablation_openclip',
            'cityscapes': 'ablation_cityscapes_openclip',
        },
    },
    'metaclip': {
        'voc21':       'configs/cfg_voc21_metaclip_b16.py',
        'cityscapes':  'configs/cfg_cityscapes_metaclip_b16.py',
        'ablation_dir': {
            'voc21':      'ablation_metaclip',
            'cityscapes': 'ablation_cityscapes_metaclip',
        },
    },
    'eva02': {
        'voc21':       'configs/cfg_voc21_eva02b.py',
        'cityscapes':  'configs/cfg_cityscapes_eva02b.py',
        'ablation_dir': {
            'voc21':      'ablation_eva02',
            'cityscapes': 'ablation_cityscapes_eva02',
        },
    },
}

POLICIES = ['uniform', 'bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive']
DATASETS = ['voc21', 'cityscapes']


def result_path(backbone, dataset, policy):
    return os.path.join(ROOT, 'policy_results', backbone, dataset, policy, 'results.txt')


def already_done(backbone, dataset, policy):
    return os.path.exists(result_path(backbone, dataset, policy))


def build_cmd(backbone, dataset, policy, gpu):
    cfg = BACKBONES[backbone][dataset]
    abl_dir = os.path.join(ROOT, BACKBONES[backbone]['ablation_dir'][dataset])
    out_dir = os.path.join(ROOT, 'policy_results', backbone, dataset, policy)
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        sys.executable, 'eval.py',
        '--config', cfg,
        '--work-dir', out_dir,
        '--weight-policy', policy,
    ]
    if policy == 'ablation':
        cmd += ['--ablation-dir', abl_dir]

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return cmd, env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, nargs='+', default=[0],
                        help='GPU id(s) to use (round-robin if multiple)')
    parser.add_argument('--backbone', nargs='+', default=list(BACKBONES.keys()),
                        choices=list(BACKBONES.keys()))
    parser.add_argument('--dataset', nargs='+', default=DATASETS,
                        choices=DATASETS)
    parser.add_argument('--policy', nargs='+', default=POLICIES,
                        choices=POLICIES)
    parser.add_argument('--skip-done', action='store_true', default=True,
                        help='Skip experiments whose results.txt already exists')
    args = parser.parse_args()

    combos = list(itertools.product(args.backbone, args.dataset, args.policy))
    gpu_cycle = itertools.cycle(args.gpu)

    total = len(combos)
    done_count = 0

    for idx, (backbone, dataset, policy) in enumerate(combos):
        gpu = next(gpu_cycle)
        tag = f'[{idx+1}/{total}] {backbone} | {dataset} | {policy} | GPU {gpu}'

        if args.skip_done and already_done(backbone, dataset, policy):
            print(f'SKIP {tag}  (results.txt exists)')
            done_count += 1
            continue

        print(f'RUN  {tag}')
        cmd, env = build_cmd(backbone, dataset, policy, gpu)

        proc = subprocess.run(cmd, cwd=ROOT, env=env)
        if proc.returncode != 0:
            print(f'ERROR in {tag} (exit {proc.returncode}) — continuing')
        else:
            done_count += 1
            print(f'DONE {tag}')

    print(f'\nFinished {done_count}/{total} experiments.')


if __name__ == '__main__':
    main()
