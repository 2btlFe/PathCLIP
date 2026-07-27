#!/usr/bin/env python3
"""
sweep_mask_im_v2_full.py

Full mmseg eval for mask-IM weights (n=150, annealing) on 6 configs.
Two variants:
  mask_IM        — aggressive (17 paths, +5.0% IM)
  IM+ret+loc     — conservative (8 paths, locality-safe)

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_mask_im_v2_full.py 0   # jobs 0,2,4,6,8,10
  CUDA_VISIBLE_DEVICES=1 python sweep_mask_im_v2_full.py 1   # jobs 1,3,5,7,9,11
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_mask_im_v2_full'
RESULTS   = 'work_logs/sweep_mask_im_v2_full_results.tsv'

MASK_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json'
with open(MASK_JSON) as f:
    _d = json.load(f)

VARIANTS = [
    ('mask_IM',    json.dumps(_d['objectives']['mask_IM']['weights'])),
    ('IM+ret+loc', json.dumps(_d['objectives']['IM+ret+loc']['weights'])),
]

CONFIGS = [
    ('vitb16',          'voc21',      'configs/cfg_voc21.py'),
    ('vitb16_openclip', 'voc21',      'configs/cfg_voc21_openclip_b16.py'),
    ('vitb16_metaclip', 'voc21',      'configs/cfg_voc21_metaclip_b16.py'),
    ('vitb16',          'cityscapes', 'configs/cfg_city_scapes.py'),
    ('vitb16_openclip', 'cityscapes', 'configs/cfg_city_scapes_openclip_b16.py'),
    ('vitb16_metaclip', 'cityscapes', 'configs/cfg_city_scapes_metaclip_b16.py'),
]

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

def log(model, dataset, cond, miou):
    with open(RESULTS, 'a') as f:
        f.write(f'{miou}\t{model}\t{dataset}\t{cond}\n')

def run_eval(model, dataset, cfg, variant, weights_str):
    wd = os.path.join(WORK_ROOT, model, dataset, variant)
    os.makedirs(wd, exist_ok=True)
    miou = extract_miou(wd)
    if miou is not None:
        print(f'[SKIP] {model}/{dataset}/{variant}: {miou:.2f}', flush=True)
        log(model, dataset, variant, miou)
        return miou
    cmd = ['python', 'eval.py', '--config', cfg, '--work-dir', wd,
           '--weight-policy', 'custom',
           '--visual-custom-weights', weights_str]
    print(f'\n[RUN] {model} / {dataset} / {variant}', flush=True)
    t0 = time.time()
    subprocess.run(cmd, env=os.environ.copy())
    elapsed = time.time() - t0
    miou = extract_miou(wd)
    tag = f'{miou:.2f}' if miou is not None else 'FAILED'
    print(f'[DONE] {model}/{dataset}/{variant}: {tag}  ({elapsed/60:.1f}min)', flush=True)
    if miou is not None:
        log(model, dataset, variant, miou)
    return miou

# ── run ───────────────────────────────────────────────────────────────────────
if GPU_IDX is not None:
    os.makedirs(WORK_ROOT, exist_ok=True)
    jobs = [(model, dataset, cfg, v, ws)
            for model, dataset, cfg in CONFIGS
            for v, ws in VARIANTS]
    for i, (model, dataset, cfg, v, ws) in enumerate(jobs):
        if i % 2 == GPU_IDX:
            run_eval(model, dataset, cfg, v, ws)

# ── summary ───────────────────────────────────────────────────────────────────
def print_summary():
    new_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                new_rows[(model, dataset, cond)] = miou

    uniform_rows = {}
    uni_tsv = 'work_logs/sweep_margin_full_results.tsv'
    if os.path.exists(uni_tsv):
        for line in open(uni_tsv):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                if cond == 'uniform':
                    uniform_rows[(model, dataset)] = miou

    # also load v1 results for comparison
    v1_rows = {}
    v1_tsv = 'work_logs/sweep_mask_im_full_results.tsv'
    if os.path.exists(v1_tsv):
        for line in open(v1_tsv):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                v1_rows[(model, dataset, cond)] = miou

    print(f'\n{"="*110}')
    print(f'SWEEP_MASK_IM_V2:  uniform  |  v1:IM+ret+loc (n=100)  |  mask_IM (n=150)  |  IM+ret+loc (n=150)')
    print(f'{"="*110}')
    hdr = (f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}  '
           f'{"v1_IRL":>10s}  {"Δv1":>6s}  '
           f'{"mask_IM":>9s}  {"Δ":>6s}  '
           f'{"IRL_v2":>9s}  {"Δ":>6s}')
    print(hdr)
    print('-' * 105)

    for model, dataset, _ in CONFIGS:
        u   = uniform_rows.get((model, dataset))
        v1  = v1_rows.get((model, dataset, 'mask_im_loc'))
        mim = new_rows.get((model, dataset, 'mask_IM'))
        irl = new_rows.get((model, dataset, 'IM+ret+loc'))

        def fmt(x): return f'{x:.2f}' if x is not None else '—'
        def dlt(x, b): return f'{x-b:+.2f}' if (x is not None and b is not None) else '—'

        print(f'{model:22s}  {dataset:12s}  {fmt(u):>8s}  '
              f'{fmt(v1):>10s}  {dlt(v1,u):>6s}  '
              f'{fmt(mim):>9s}  {dlt(mim,u):>6s}  '
              f'{fmt(irl):>9s}  {dlt(irl,u):>6s}')

print_summary()
