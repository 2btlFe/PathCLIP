#!/usr/bin/env python3
"""
sweep_mask_im_full.py

Full mmseg eval for IM+ret+loc path weights on 6 configs.
Weights were found by greedy mask-IM optimization on vitb16/ImageNet-S300.

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_mask_im_full.py 0   # jobs 0,2,4
  CUDA_VISIBLE_DEVICES=1 python sweep_mask_im_full.py 1   # jobs 1,3,5
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_mask_im_full'
RESULTS   = 'work_logs/sweep_mask_im_full_results.tsv'

MASK_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_n100.json'
with open(MASK_JSON) as f:
    _d = json.load(f)
MASK_IM_LOC_WEIGHTS = json.dumps(_d['objectives']['IM+ret+loc']['weights'])

CONFIGS = [
    ('vitb16',          'voc21',      'configs/cfg_voc21.py'),
    ('vitb16_openclip', 'voc21',      'configs/cfg_voc21_openclip_b16.py'),
    ('vitb16_metaclip', 'voc21',      'configs/cfg_voc21_metaclip_b16.py'),
    ('vitb16',          'cityscapes', 'configs/cfg_city_scapes.py'),
    ('vitb16_openclip', 'cityscapes', 'configs/cfg_city_scapes_openclip_b16.py'),
    ('vitb16_metaclip', 'cityscapes', 'configs/cfg_city_scapes_metaclip_b16.py'),
]

VARIANTS = [('mask_im_loc', MASK_IM_LOC_WEIGHTS)]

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
    mask_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                mask_rows[(model, dataset, cond)] = miou

    uniform_rows = {}
    uni_tsv = 'work_logs/sweep_margin_full_results.tsv'
    if os.path.exists(uni_tsv):
        for line in open(uni_tsv):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                if cond == 'uniform':
                    uniform_rows[(model, dataset)] = miou

    print(f'\n{"="*80}')
    print('SWEEP_MASK_IM_FULL: uniform vs IM+ret+loc greedy weights')
    print(f'  (L0_attn=0.3, L1_attn=0.6, L3-4=0.9, L5_attn=0.7, L10_attn=0.7)')
    print(f'{"="*80}')
    print(f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}  {"mask_im_loc":>12s}  {"Δ":>7s}')
    print('-' * 70)
    for model, dataset, _ in CONFIGS:
        u  = uniform_rows.get((model, dataset))
        m  = mask_rows.get((model, dataset, 'mask_im_loc'))
        u_s = f'{u:.2f}' if u is not None else '—'
        m_s = f'{m:.2f}' if m is not None else '—'
        d_s = f'{m-u:+.2f}' if (u and m) else '—'
        print(f'{model:22s}  {dataset:12s}  {u_s:>8s}  {m_s:>12s}  {d_s:>7s}')

print_summary()
