#!/usr/bin/env python3
"""
sweep_mask_pair_full.py

Full mmseg eval for pairwise-constrained weights (δ=0.2, λ=1.0) on 6 configs:
  mask_IM+pair  — mask_IM + soft attn/ffn pairwise constraint  (15 paths)
  IM+loc+pair   — IM+loc  + soft attn/ffn pairwise constraint  (7 paths)

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_mask_pair_full.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_mask_pair_full.py 1
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_mask_pair_full'
RESULTS   = 'work_logs/sweep_mask_pair_full_results.tsv'

MASK_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json'
with open(MASK_JSON) as f:
    _d = json.load(f)

VARIANTS = [
    ('mask_IM+pair', json.dumps(_d['objectives']['mask_IM+pair']['weights'])),
    ('IM+loc+pair',  json.dumps(_d['objectives']['IM+loc+pair']['weights'])),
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

if GPU_IDX is not None:
    os.makedirs(WORK_ROOT, exist_ok=True)
    jobs = [(model, dataset, cfg, v, ws)
            for model, dataset, cfg in CONFIGS
            for v, ws in VARIANTS]
    for i, (model, dataset, cfg, v, ws) in enumerate(jobs):
        if i % 2 == GPU_IDX:
            run_eval(model, dataset, cfg, v, ws)

def print_summary():
    new_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            p = line.strip().split('\t')
            if len(p) == 4:
                new_rows[(p[1], p[2], p[3])] = float(p[0])

    def load_tsv(path, cond=None):
        rows = {}
        if not os.path.exists(path): return rows
        for line in open(path):
            p = line.strip().split('\t')
            if len(p) == 4:
                miou, model, dataset, c = float(p[0]), p[1], p[2], p[3]
                if cond is None or c == cond:
                    rows[(model, dataset, c)] = miou
        return rows

    uni  = load_tsv('work_logs/sweep_margin_full_results.tsv', 'uniform')
    v1   = load_tsv('work_logs/sweep_mask_im_full_results.tsv')
    v2   = load_tsv('work_logs/sweep_mask_im_v2_full_results.tsv')
    iml  = load_tsv('work_logs/sweep_mask_imloc_full_results.tsv')

    print(f'\n{"="*125}')
    print('SWEEP_MASK_PAIR: uniform | IRL_v1 | mask_IM | IM+loc | mask_IM+pair | IM+loc+pair')
    print(f'  (pairwise δ=0.2, λ=1.0)')
    print(f'{"="*125}')
    hdr = (f'{"model":22s}  {"dataset":12s}  {"uniform":>7s}'
           f'  {"IRL_v1":>7s}  {"Δ":>5s}'
           f'  {"mask_IM":>7s}  {"Δ":>5s}'
           f'  {"IM+loc":>7s}  {"Δ":>5s}'
           f'  {"mIM+p":>7s}  {"Δ":>5s}'
           f'  {"IL+p":>7s}  {"Δ":>5s}')
    print(hdr)
    print('-' * 120)

    totals = {k: 0. for k in ['IRL_v1','mask_IM','IM+loc','mIM+p','IL+p']}
    for model, dataset, _ in CONFIGS:
        u   = uni.get((model, dataset, 'uniform'))
        r1  = v1.get((model, dataset, 'mask_im_loc'))
        mim = v2.get((model, dataset, 'mask_IM'))
        imlv= iml.get((model, dataset, 'IM+loc'))
        mp  = new_rows.get((model, dataset, 'mask_IM+pair'))
        ilp = new_rows.get((model, dataset, 'IM+loc+pair'))

        def fmt(x):    return f'{x:.2f}' if x is not None else '—'
        def dlt(x, b): return f'{x-b:+.2f}' if (x and b) else '—'

        print(f'{model:22s}  {dataset:12s}  {fmt(u):>7s}'
              f'  {fmt(r1):>7s}  {dlt(r1,u):>5s}'
              f'  {fmt(mim):>7s}  {dlt(mim,u):>5s}'
              f'  {fmt(imlv):>7s}  {dlt(imlv,u):>5s}'
              f'  {fmt(mp):>7s}  {dlt(mp,u):>5s}'
              f'  {fmt(ilp):>7s}  {dlt(ilp,u):>5s}')

        for key, val in [('IRL_v1',r1),('mask_IM',mim),('IM+loc',imlv),('mIM+p',mp),('IL+p',ilp)]:
            if val and u: totals[key] += val - u

    print('-' * 120)
    print(f'{"total Δ":36s}'
          f'  {"":>7s}  {totals["IRL_v1"]:>+5.2f}'
          f'  {"":>7s}  {totals["mask_IM"]:>+5.2f}'
          f'  {"":>7s}  {totals["IM+loc"]:>+5.2f}'
          f'  {"":>7s}  {totals["mIM+p"]:>+5.2f}'
          f'  {"":>7s}  {totals["IL+p"]:>+5.2f}')

print_summary()
