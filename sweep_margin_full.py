#!/usr/bin/env python3
"""
sweep_margin_full.py
Full mmseg eval: uniform vs margin_vitb16 weights on 6 ProxyCLIP configs.

6 configs: (vitb16 / openclip / metaclip) × (voc21 / cityscapes)
2 weight conditions: uniform (no policy) + margin_vitb16 (custom weights)

GPU split:
  GPU 0: indices 0,2,4,6,8,10   (even)
  GPU 1: indices 1,3,5,7,9,11   (odd)

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_margin_full.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_margin_full.py 1
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else 0
WORK_ROOT = 'work_logs/sweep_margin_full'
RESULTS   = 'work_logs/sweep_margin_full_results.tsv'

# ── margin weights (vitb16 OpenAI, unsup_margin K=5) ────────────────────────
MARGIN_JSON = 'path_analysis_results/path_greedy_autoregressive_margin_k5_aw5_r5_imagenet_s300_vitb16.json'
with open(MARGIN_JSON) as f:
    _mw = json.load(f)['autoregressive_final']['weights']
MARGIN_STR = json.dumps(_mw)   # passed as --visual-custom-weights

# ── experiment list ───────────────────────────────────────────────────────────
CONFIGS = [
    ('vitb16',        'voc21',      'configs/cfg_voc21.py'),
    ('vitb16_openclip','voc21',     'configs/cfg_voc21_openclip_b16.py'),
    ('vitb16_metaclip','voc21',     'configs/cfg_voc21_metaclip_b16.py'),
    ('vitb16',        'cityscapes', 'configs/cfg_city_scapes.py'),
    ('vitb16_openclip','cityscapes','configs/cfg_city_scapes_openclip_b16.py'),
    ('vitb16_metaclip','cityscapes','configs/cfg_city_scapes_metaclip_b16.py'),
]

EXPS = []
for model, dataset, cfg in CONFIGS:
    EXPS.append((model, dataset, 'uniform',  cfg, []))
    EXPS.append((model, dataset, 'margin',   cfg,
                 ['--weight-policy', 'custom', '--visual-custom-weights', MARGIN_STR]))

print(f'총 실험: {len(EXPS)}  (GPU {GPU_IDX}: {len([e for i,e in enumerate(EXPS) if i%2==GPU_IDX])}개)\n',
      flush=True)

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

def run(model, dataset, cond, cfg, extra_args):
    wd = os.path.join(WORK_ROOT, model, dataset, cond)
    os.makedirs(wd, exist_ok=True)
    miou = extract_miou(wd)
    if miou is not None:
        print(f'[SKIP] {model}/{dataset}/{cond}: {miou:.2f}', flush=True)
        log(model, dataset, cond, miou)
        return miou
    cmd = ['python', 'eval.py', '--config', cfg, '--work-dir', wd] + extra_args
    print(f'\n[RUN] {model} / {dataset} / {cond}', flush=True)
    t0 = time.time()
    subprocess.run(cmd, env=os.environ.copy())
    elapsed = time.time() - t0
    miou = extract_miou(wd)
    tag = f'{miou:.2f}' if miou is not None else 'FAILED'
    print(f'[DONE] {model}/{dataset}/{cond}: {tag}  ({elapsed/60:.1f}min)', flush=True)
    if miou is not None:
        log(model, dataset, cond, miou)
    return miou

# ── main loop ─────────────────────────────────────────────────────────────────
os.makedirs(WORK_ROOT, exist_ok=True)
for i, (model, dataset, cond, cfg, extra) in enumerate(EXPS):
    if i % 2 == GPU_IDX:
        run(model, dataset, cond, cfg, extra)

# ── summary ───────────────────────────────────────────────────────────────────
def print_summary():
    if not os.path.exists(RESULTS):
        return
    rows = {}
    for line in open(RESULTS):
        parts = line.strip().split('\t')
        if len(parts) == 4:
            miou, model, dataset, cond = float(parts[0]), parts[1], parts[2], parts[3]
            rows[(model, dataset, cond)] = miou
    print(f'\n{"="*75}')
    print('SWEEP_MARGIN_FULL SUMMARY')
    print(f'{"="*75}')
    print(f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}  {"margin":>8s}  {"delta":>7s}')
    print('-' * 65)
    for model, dataset, _ in CONFIGS:
        u = rows.get((model, dataset, 'uniform'))
        m = rows.get((model, dataset, 'margin'))
        u_s = f'{u:.2f}' if u is not None else '—'
        m_s = f'{m:.2f}' if m is not None else '—'
        d_s = f'{m-u:+.2f}' if (u is not None and m is not None) else '—'
        print(f'{model:22s}  {dataset:12s}  {u_s:>8s}  {m_s:>8s}  {d_s:>7s}')

print_summary()
