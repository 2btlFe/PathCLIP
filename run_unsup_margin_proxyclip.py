#!/usr/bin/env python3
"""
run_unsup_margin_proxyclip.py

Pipeline:
  1. Unsupervised weight search (ImageNet-S300, 150 images) for each model using:
       - text_entropy_im  (IM = H(avg_probs) - avg(H(patch_probs)), temp=15)
       - unsup_margin     (top1 - mean(top2..top-6) cosine sim per patch)
     Both combined with unsup_locality (align_weight=0.5), same anneal schedule.
  2. Apply discovered weights + uniform baseline to real ProxyCLIP eval on:
       - voc21, cityscapes
     for all 3 models (vitb16, vitb16_openclip, vitb16_metaclip).

Usage:
  python run_unsup_margin_proxyclip.py [--gpu GPU] [--out-dir DIR]
  python run_unsup_margin_proxyclip.py --skip-search   # eval only (weights must exist)
  python run_unsup_margin_proxyclip.py --search-only   # search only, no eval
"""
import argparse, json, os, sys

import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')

MODELS   = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip']
DATASETS = ['voc21', 'cityscapes']

# ── search hyperparameters (matching the other-server configuration) ────────
DATASET_SIZE  = 300
N_IMAGES      = 150
N_ROUNDS      = 5
GRID_STEP     = 0.1
MIN_WEIGHT    = 0.0
ALIGN_WEIGHT  = 0.5
ANNEAL        = '0.2:0.7,0.8:0.4,1.0:0.0'
PSEUDO_PATHS  = 'Layer_3_attn,Layer_4_attn'
ENTROPY_TEMP  = 15.0
MARGIN_K      = 5

SEARCH_MODES = [
    ('text_entropy_im', f'_im_t{int(ENTROPY_TEMP)}_aw{int(ALIGN_WEIGHT*10)}_r{N_ROUNDS}'),
    ('unsup_margin',    f'_margin_k{MARGIN_K}_aw{int(ALIGN_WEIGHT*10)}_r{N_ROUNDS}'),
]


def build_candidates():
    n = int(round(1.0 / GRID_STEP))
    return [round(MIN_WEIGHT + i * (1.0 - MIN_WEIGHT) / n, 4) for i in range(n + 1)]


def build_anneal_stages():
    stages = sorted(
        ((float(a), float(b)) for a, b in (p.split(':') for p in ANNEAL.split(','))),
        key=lambda x: x[0])
    return stages


def weight_json_path(out_dir, mode_suffix, model_key):
    return os.path.join(
        out_dir,
        f'path_greedy_autoregressive{mode_suffix}_imagenet_s{DATASET_SIZE}_{model_key}.json')


# ── PHASE 1: weight search ──────────────────────────────────────────────────
def run_search(out_dir, models=MODELS):
    from path_greedy_autoregressive_weights_unsup import run_greedy_unsup
    candidates = build_candidates()
    anneal_stages = build_anneal_stages()
    pseudo_paths = PSEUDO_PATHS.split(',')

    for model_key in models:
        for align_mode, suffix in SEARCH_MODES:
            out_path = weight_json_path(out_dir, suffix, model_key)
            if os.path.exists(out_path):
                print(f'  [skip] {os.path.basename(out_path)} already exists')
                continue
            print(f'\n>>> search  model={model_key}  mode={align_mode}')
            run_greedy_unsup(
                model_key, DATASET_SIZE, N_IMAGES, out_dir, candidates, N_ROUNDS,
                order_mode='gain_desc', seed=0, out_suffix=suffix,
                anneal_stages=anneal_stages, pseudo_paths=pseudo_paths,
                align_weight=ALIGN_WEIGHT, svd_debias_s=0,
                alignment_mode=align_mode, cls_align_metric='js', cls_logit_scale=None,
                margin_k=MARGIN_K, entropy_temp=ENTROPY_TEMP,
            )
            torch.cuda.empty_cache()


# ── PHASE 2: ProxyCLIP eval ─────────────────────────────────────────────────
def run_eval(out_dir, models=MODELS, datasets=DATASETS):
    from path_realdata_proxyclip import setup_proxyclip

    all_results = {}   # (model, dataset) -> {label: miou}

    for model_key in models:
        for dataset_key in datasets:
            print(f'\n{"="*65}\n  EVAL  {model_key} | {dataset_key}\n{"="*65}')
            path_keys, gpu_paths, base_sum, evaluate = setup_proxyclip(
                model_key, dataset_key, N_IMAGES)
            deltas = {k: gpu_paths[k].float() for k in path_keys}

            def eval_w(w):
                cumsum = base_sum.clone()
                for k in path_keys:
                    wk = w.get(k, 1.0)
                    if wk != 1.0:
                        cumsum = cumsum - (1.0 - wk) * deltas[k]
                return evaluate(cumsum)

            row = {}

            # baseline: uniform all=1.0
            uniform_w = {k: 1.0 for k in path_keys}
            v = eval_w(uniform_w)
            row['uniform'] = v[0]
            print(f'  uniform:  mIoU={v[0]:.3f}  align={v[1]:.4f}')

            # load and apply each search result
            for align_mode, suffix in SEARCH_MODES:
                json_path = weight_json_path(out_dir, suffix, model_key)
                if not os.path.exists(json_path):
                    print(f'  [{align_mode}] weight file not found: {json_path}')
                    continue
                with open(json_path) as f:
                    data = json.load(f)
                found_w = data['autoregressive_final']['weights']
                # fill missing keys with 1.0 (in case search used a subset of paths)
                w = {k: found_w.get(k, 1.0) for k in path_keys}
                v = eval_w(w)
                row[align_mode] = v[0]
                delta = v[0] - row['uniform']
                n_sup = sum(1 for ww in w.values() if ww < 0.9)
                print(f'  {align_mode:20s}: mIoU={v[0]:.3f}  align={v[1]:.4f}  '
                      f'delta={delta:+.3f}  suppressed={n_sup}/{len(path_keys)}')

            all_results[(model_key, dataset_key)] = row
            torch.cuda.empty_cache()

    # ── summary table ─────────────────────────────────────────────────────
    print(f'\n\n{"="*75}')
    print(f'  SUMMARY  (mIoU)  -- delta vs uniform in parens')
    print(f'{"="*75}')
    labels = ['uniform'] + [m for m, _ in SEARCH_MODES]
    hdr = f'{"model":22s}  {"dataset":12s}' + ''.join(f'  {l:>22s}' for l in labels)
    print(hdr)
    print('-' * len(hdr))
    for model_key in models:
        for dataset_key in datasets:
            row = all_results.get((model_key, dataset_key), {})
            base = row.get('uniform', float('nan'))
            cells = []
            for l in labels:
                v = row.get(l, float('nan'))
                if l == 'uniform':
                    cells.append(f'{v:6.2f}')
                else:
                    cells.append(f'{v:6.2f}({v-base:+.2f})')
            print(f'{model_key:22s}  {dataset_key:12s}' + ''.join(f'  {c:>22s}' for c in cells))

    # save table
    out_path = os.path.join(out_dir, 'unsup_margin_proxyclip_results.json')
    with open(out_path, 'w') as f:
        json.dump({f'{m}_{d}': v for (m, d), v in all_results.items()}, f, indent=2)
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out-dir', default='path_analysis_results')
    p.add_argument('--skip-search', action='store_true',
                   help='skip weight search, go straight to ProxyCLIP eval')
    p.add_argument('--search-only', action='store_true',
                   help='run weight search only, skip ProxyCLIP eval')
    p.add_argument('--models', default=','.join(MODELS),
                   help='comma-separated subset of models to process')
    p.add_argument('--datasets', default=','.join(DATASETS),
                   help='comma-separated subset of datasets for eval')
    args = p.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    models  = args.models.split(',')
    datasets = args.datasets.split(',')

    if not args.skip_search:
        run_search(args.out_dir, models=models)
    if not args.search_only:
        run_eval(args.out_dir, models=models, datasets=datasets)
