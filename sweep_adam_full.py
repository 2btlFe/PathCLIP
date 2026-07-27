#!/usr/bin/env python3
"""
sweep_adam_full.py

Full mmseg eval for Adam path weights (best + final snapshots) on 6 configs.
Adam weights were optimized on vitb16/ImageNet-S300 surrogate.

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_adam_full.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_adam_full.py 1
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_adam_full'
UNI_ROOT  = 'work_logs/sweep_margin_full'
RESULTS   = 'work_logs/sweep_adam_full_results.tsv'

ADAM_JSON = 'path_analysis_results/path_adam_vitb16_lr0.05_s300_imagenet_s300.json'
with open(ADAM_JSON) as f:
    _d = json.load(f)
BEST_STR  = json.dumps(_d['best_weights'])
FINAL_STR = json.dumps(_d['final_weights'])

CONFIGS = [
    ('vitb16',          'voc21',      'configs/cfg_voc21.py'),
    ('vitb16_openclip', 'voc21',      'configs/cfg_voc21_openclip_b16.py'),
    ('vitb16_metaclip', 'voc21',      'configs/cfg_voc21_metaclip_b16.py'),
    ('vitb16',          'cityscapes', 'configs/cfg_city_scapes.py'),
    ('vitb16_openclip', 'cityscapes', 'configs/cfg_city_scapes_openclip_b16.py'),
    ('vitb16_metaclip', 'cityscapes', 'configs/cfg_city_scapes_metaclip_b16.py'),
]

VARIANTS = [
    ('adam_best',  BEST_STR),
    ('adam_final', FINAL_STR),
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
    # 12 total jobs (6 configs × 2 variants), split by index mod 2
    jobs = [(model, dataset, cfg, v, ws)
            for model, dataset, cfg in CONFIGS
            for v, ws in VARIANTS]
    for i, (model, dataset, cfg, v, ws) in enumerate(jobs):
        if i % 2 == GPU_IDX:
            run_eval(model, dataset, cfg, v, ws)

# ── summary ───────────────────────────────────────────────────────────────────
def print_summary():
    adam_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                adam_rows[(model, dataset, cond)] = miou

    uniform_rows = {}
    uni_tsv = 'work_logs/sweep_margin_full_results.tsv'
    if os.path.exists(uni_tsv):
        for line in open(uni_tsv):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                if cond == 'uniform':
                    uniform_rows[(model, dataset)] = miou

    print(f'\n{"="*100}')
    print('SWEEP_ADAM_FULL: uniform vs adam_best (step21) vs adam_final (step300)')
    print(f'{"="*100}')
    print(f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}  {"adam_best":>10s}  {"Δbest":>7s}  {"adam_final":>11s}  {"Δfinal":>7s}')
    print('-' * 90)
    for model, dataset, _ in CONFIGS:
        u  = uniform_rows.get((model, dataset))
        ab = adam_rows.get((model, dataset, 'adam_best'))
        af = adam_rows.get((model, dataset, 'adam_final'))
        u_s  = f'{u:.2f}'  if u  is not None else '—'
        ab_s = f'{ab:.2f}' if ab is not None else '—'
        af_s = f'{af:.2f}' if af is not None else '—'
        db_s = f'{ab-u:+.2f}' if (u and ab) else '—'
        df_s = f'{af-u:+.2f}' if (u and af) else '—'
        print(f'{model:22s}  {dataset:12s}  {u_s:>8s}  {ab_s:>10s}  {db_s:>7s}  {af_s:>11s}  {df_s:>7s}')

print_summary()
