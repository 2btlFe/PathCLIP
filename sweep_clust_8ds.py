#!/usr/bin/env python3
"""
sweep_clust_8ds.py

Full mmseg eval for clust+loc across 8 datasets × 3 models.
Already-done configs (voc21, cityscapes) are skipped automatically.

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_clust_8ds.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_clust_8ds.py 1
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_clust_8ds'
RESULTS   = 'work_logs/sweep_clust_8ds_results.tsv'

JL_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150_modelayer_jf.json'
with open(JL_JSON) as f:
    _d = json.load(f)

WEIGHTS_STR = json.dumps(_d['objectives']['clust+loc']['weights'])

CONFIGS = [
    # (model_tag, dataset_tag, config_path)
    ('vitb16',          'voc21',         'configs/cfg_voc21.py'),
    ('vitb16_openclip', 'voc21',         'configs/cfg_voc21_openclip_b16.py'),
    ('vitb16_metaclip', 'voc21',         'configs/cfg_voc21_metaclip_b16.py'),
    ('vitb16',          'cityscapes',    'configs/cfg_city_scapes.py'),
    ('vitb16_openclip', 'cityscapes',    'configs/cfg_city_scapes_openclip_b16.py'),
    ('vitb16_metaclip', 'cityscapes',    'configs/cfg_city_scapes_metaclip_b16.py'),
    ('vitb16',          'ade20k',        'configs/cfg_ade20k.py'),
    ('vitb16_openclip', 'ade20k',        'configs/cfg_ade20k_openclip_b16.py'),
    ('vitb16_metaclip', 'ade20k',        'configs/cfg_ade20k_metaclip_b16.py'),
    ('vitb16',          'coco_object',   'configs/cfg_coco_object.py'),
    ('vitb16_openclip', 'coco_object',   'configs/cfg_coco_object_openclip_b16.py'),
    ('vitb16_metaclip', 'coco_object',   'configs/cfg_coco_object_metaclip_b16.py'),
    ('vitb16',          'coco_stuff',    'configs/cfg_coco_stuff164k.py'),
    ('vitb16_openclip', 'coco_stuff',    'configs/cfg_coco_stuff164k_openclip_b16.py'),
    ('vitb16_metaclip', 'coco_stuff',    'configs/cfg_coco_stuff164k_metaclip_b16.py'),
    ('vitb16',          'context59',     'configs/cfg_context59.py'),
    ('vitb16_openclip', 'context59',     'configs/cfg_context59_openclip_b16.py'),
    ('vitb16_metaclip', 'context59',     'configs/cfg_context59_metaclip_b16.py'),
    ('vitb16',          'context60',     'configs/cfg_context60.py'),
    ('vitb16_openclip', 'context60',     'configs/cfg_context60_openclip_b16.py'),
    ('vitb16_metaclip', 'context60',     'configs/cfg_context60_metaclip_b16.py'),
    ('vitb16',          'voc20',         'configs/cfg_voc20.py'),
    ('vitb16_openclip', 'voc20',         'configs/cfg_voc20_openclip_b16.py'),
    ('vitb16_metaclip', 'voc20',         'configs/cfg_voc20_metaclip_b16.py'),
]

# Pull already-done voc21/cityscapes results from previous sweep
PREV_CLUST = 'work_logs/sweep_mask_clust_full_results.tsv'

def extract_miou(wd):
    for jpath in glob.glob(os.path.join(wd, '**', '*.json'), recursive=True):
        try:
            for line in open(jpath):
                d = json.loads(line.strip())
                if 'mIoU' in d:
                    return d['mIoU']
        except Exception:
            pass
    return None

def log(model, dataset, miou):
    with open(RESULTS, 'a') as f:
        f.write(f'{miou}\t{model}\t{dataset}\tclust+loc\n')

def run_eval(model, dataset, cfg):
    wd = os.path.join(WORK_ROOT, model, dataset)
    os.makedirs(wd, exist_ok=True)
    miou = extract_miou(wd)
    if miou is not None:
        print(f'[SKIP] {model}/{dataset}: {miou:.2f}', flush=True)
        log(model, dataset, miou)
        return miou
    cmd = ['python', 'eval.py', '--config', cfg, '--work-dir', wd,
           '--weight-policy', 'custom',
           '--visual-custom-weights', WEIGHTS_STR]
    print(f'\n[RUN] {model} / {dataset}', flush=True)
    t0 = time.time()
    subprocess.run(cmd, env=os.environ.copy())
    elapsed = time.time() - t0
    miou = extract_miou(wd)
    tag = f'{miou:.2f}' if miou is not None else 'FAILED'
    print(f'[DONE] {model}/{dataset}: {tag}  ({elapsed/60:.1f}min)', flush=True)
    if miou is not None:
        log(model, dataset, miou)
    return miou

if GPU_IDX is not None:
    os.makedirs(WORK_ROOT, exist_ok=True)
    for i, (model, dataset, cfg) in enumerate(CONFIGS):
        if i % 2 == GPU_IDX:
            run_eval(model, dataset, cfg)

def print_summary():
    # load this sweep's results
    new_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            p = line.strip().split('\t')
            if len(p) == 4:
                new_rows[(p[1], p[2])] = float(p[0])

    # also pull voc21/cityscapes from prev sweep
    if os.path.exists(PREV_CLUST):
        for line in open(PREV_CLUST):
            p = line.strip().split('\t')
            if len(p) == 4 and p[3] == 'clust+loc':
                new_rows.setdefault((p[1], p[2]), float(p[0]))

    def load_tsv(path, cond=None):
        rows = {}
        if not os.path.exists(path): return rows
        for line in open(path):
            p = line.strip().split('\t')
            if len(p) == 4:
                miou, model, dataset, c = float(p[0]), p[1], p[2], p[3]
                if cond is None or c == cond:
                    rows[(model, dataset)] = miou
        return rows

    uni = load_tsv('work_logs/sweep_margin_full_results.tsv', 'uniform')

    DATASETS = ['voc21', 'cityscapes', 'ade20k', 'coco_object', 'coco_stuff', 'context59', 'context60', 'voc20']
    MODELS   = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip']

    print(f'\n{"="*100}')
    print('SWEEP_CLUST_8DS: clust+loc across 8 datasets × 3 models')
    print(f'{"="*100}')

    def f(x): return f'{x:.2f}' if x is not None else '—'
    def d(x, u): return f'{x-u:+.2f}' if x is not None and u is not None else '—'

    hdr = f'{"dataset":14s}' + ''.join(f'  {"vitb16":>8s}  {"Δ":>5s}  {"openclip":>8s}  {"Δ":>5s}  {"metaclip":>8s}  {"Δ":>5s}')
    print(hdr)
    print('-' * 95)

    for ds in DATASETS:
        row = f'{ds:14s}'
        for m in MODELS:
            u  = uni.get((m, ds)) or uni.get((m, ds.replace('coco_stuff','coco_stuff164k')))
            v  = new_rows.get((m, ds))
            row += f'  {f(v):>8s}  {d(v,u):>5s}'
        print(row)

    print('-' * 95)
    # per-model totals
    for m, label in zip(MODELS, ['vitb16', 'openclip', 'metaclip']):
        tot, cnt = 0., 0
        for ds in DATASETS:
            u = uni.get((m, ds)) or uni.get((m, ds.replace('coco_stuff','coco_stuff164k')))
            v = new_rows.get((m, ds))
            if v is not None and u is not None:
                tot += v - u; cnt += 1
        print(f'  {label}: total Δ = {tot:+.2f} ({cnt}/8 done)')

print_summary()
