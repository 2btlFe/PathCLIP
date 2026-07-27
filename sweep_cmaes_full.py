#!/usr/bin/env python3
"""
sweep_cmaes_full.py

Full mmseg eval: uniform vs CMA-ES (ImageNet-S300 surrogate) weights on 6 ProxyCLIP configs.

6 configs: (vitb16 / openclip / metaclip) × (voc21 / cityscapes)
Uniform results reused from work_logs/sweep_margin_full/ (already cached).

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_cmaes_full.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_cmaes_full.py 1
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX    = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT  = 'work_logs/sweep_greedy_joint_full'
UNI_ROOT   = 'work_logs/sweep_margin_full'   # reuse cached uniform results
RESULTS    = 'work_logs/sweep_greedy_joint_full_results.tsv'

# ── Joint greedy weights (3-model joint surrogate, text_entropy_im) ───────────
CMAES_JSON = ('path_analysis_results/'
              'path_greedy_joint_vitb16+vitb16_openclip+vitb16_metaclip'
              '_imagenet_s300.json')
with open(CMAES_JSON) as f:
    _d = json.load(f)
    _cw = _d.get('best_weights') or _d.get('final_weights')
CMAES_STR = json.dumps(_cw)

CONFIGS = [
    ('vitb16',         'voc21',       'configs/cfg_voc21.py'),
    ('vitb16_openclip','voc21',       'configs/cfg_voc21_openclip_b16.py'),
    ('vitb16_metaclip','voc21',       'configs/cfg_voc21_metaclip_b16.py'),
    ('vitb16',         'cityscapes',  'configs/cfg_city_scapes.py'),
    ('vitb16_openclip','cityscapes',  'configs/cfg_city_scapes_openclip_b16.py'),
    ('vitb16_metaclip','cityscapes',  'configs/cfg_city_scapes_metaclip_b16.py'),
]

# ── helpers ───────────────────────────────────────────────────────────────────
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

def run_cmaes(idx, model, dataset, cfg):
    wd = os.path.join(WORK_ROOT, model, dataset, 'cmaes')
    os.makedirs(wd, exist_ok=True)
    miou = extract_miou(wd)
    if miou is not None:
        print(f'[SKIP] {model}/{dataset}/cmaes: {miou:.2f}', flush=True)
        log(model, dataset, 'cmaes', miou)
        return miou
    cmd = ['python', 'eval.py', '--config', cfg, '--work-dir', wd,
           '--weight-policy', 'custom',
           '--visual-custom-weights', CMAES_STR]
    print(f'\n[RUN] {model} / {dataset} / cmaes', flush=True)
    t0 = time.time()
    subprocess.run(cmd, env=os.environ.copy())
    elapsed = time.time() - t0
    miou = extract_miou(wd)
    tag = f'{miou:.2f}' if miou is not None else 'FAILED'
    print(f'[DONE] {model}/{dataset}/cmaes: {tag}  ({elapsed/60:.1f}min)', flush=True)
    if miou is not None:
        log(model, dataset, 'cmaes', miou)
    return miou

# ── run ───────────────────────────────────────────────────────────────────────
if GPU_IDX is not None:
    os.makedirs(WORK_ROOT, exist_ok=True)
    for i, (model, dataset, cfg) in enumerate(CONFIGS):
        if i % 2 == GPU_IDX:
            run_cmaes(i, model, dataset, cfg)

# ── summary ───────────────────────────────────────────────────────────────────
def print_summary():
    # load cmaes results
    cmaes_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                if cond == 'cmaes':
                    cmaes_rows[(model, dataset)] = miou

    # load uniform + margin from sweep_margin_full
    margin_rows, uniform_rows = {}, {}
    uni_tsv = 'work_logs/sweep_margin_full_results.tsv'
    if os.path.exists(uni_tsv):
        for line in open(uni_tsv):
            parts = line.strip().split('\t')
            if len(parts) == 4:
                miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
                if cond == 'uniform':
                    uniform_rows[(model, dataset)] = miou
                elif cond == 'margin':
                    margin_rows[(model, dataset)] = miou

    print(f'\n{"="*90}')
    print('SWEEP_CMAES_FULL: uniform vs margin_greedy vs CMA-ES (ImageNet-S300 surrogate)')
    print(f'{"="*90}')
    print(f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}  {"margin":>8s}  {"cmaes":>8s}  '
          f'{"Δmargin":>8s}  {"Δcmaes":>8s}')
    print('-' * 82)
    for model, dataset, _ in CONFIGS:
        u = uniform_rows.get((model, dataset))
        m = margin_rows.get((model, dataset))
        c = cmaes_rows.get((model, dataset))
        u_s  = f'{u:.2f}' if u  is not None else '—'
        m_s  = f'{m:.2f}' if m  is not None else '—'
        c_s  = f'{c:.2f}' if c  is not None else '—'
        dm_s = f'{m-u:+.2f}' if (u and m) else '—'
        dc_s = f'{c-u:+.2f}' if (u and c) else '—'
        print(f'{model:22s}  {dataset:12s}  {u_s:>8s}  {m_s:>8s}  {c_s:>8s}  '
              f'{dm_s:>8s}  {dc_s:>8s}')

print_summary()
