#!/usr/bin/env python3
"""
sweep_mask_jointlayer_full.py

Full mmseg eval for joint-layer greedy weights (search_mode=layer, joint-filter δ=0.2):
  mask_IM   — joint-layer, no locality constraint
  IM+loc    — joint-layer + locality (≡ IM+loc+pair since pair_pen=0 with filter)

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_mask_jointlayer_full.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_mask_jointlayer_full.py 1
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_mask_jointlayer_full'
RESULTS   = 'work_logs/sweep_mask_jointlayer_full_results.tsv'

JL_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150_modelayer_jf.json'
with open(JL_JSON) as f:
    _d = json.load(f)

VARIANTS = [
    ('jl_mask_IM', json.dumps(_d['objectives']['mask_IM']['weights'])),
    ('jl_IM+loc',  json.dumps(_d['objectives']['IM+loc']['weights'])),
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
    pair = load_tsv('work_logs/sweep_mask_pair_full_results.tsv')

    print(f'\n{"="*135}')
    print('SWEEP_MASK_JOINTLAYER: uniform | IRL_v1 | mask_IM | IM+loc+pair | jl_mask_IM | jl_IM+loc')
    print(f'  (joint-layer, joint-filter δ=0.2)')
    print(f'{"="*135}')
    hdr = (f'{"model":22s}  {"dataset":12s}  {"uniform":>7s}'
           f'  {"IRL_v1":>7s}  {"Δ":>5s}'
           f'  {"mask_IM":>7s}  {"Δ":>5s}'
           f'  {"IL+pair":>7s}  {"Δ":>5s}'
           f'  {"jl_mIM":>7s}  {"Δ":>5s}'
           f'  {"jl_IL":>7s}  {"Δ":>5s}')
    print(hdr)
    print('-' * 130)

    totals = {k: 0. for k in ['IRL_v1', 'mask_IM', 'IL+pair', 'jl_mIM', 'jl_IL']}
    for model, dataset, _ in CONFIGS:
        u    = uni.get((model, dataset, 'uniform'))
        r1   = v1.get((model, dataset, 'mask_im_loc'))
        mim  = v2.get((model, dataset, 'mask_IM'))
        ilp  = pair.get((model, dataset, 'IM+loc+pair'))
        jmim = new_rows.get((model, dataset, 'jl_mask_IM'))
        jil  = new_rows.get((model, dataset, 'jl_IM+loc'))

        def fmt(x):    return f'{x:.2f}' if x is not None else '—'
        def dlt(x, b): return f'{x-b:+.2f}' if (x and b) else '—'

        print(f'{model:22s}  {dataset:12s}  {fmt(u):>7s}'
              f'  {fmt(r1):>7s}  {dlt(r1,u):>5s}'
              f'  {fmt(mim):>7s}  {dlt(mim,u):>5s}'
              f'  {fmt(ilp):>7s}  {dlt(ilp,u):>5s}'
              f'  {fmt(jmim):>7s}  {dlt(jmim,u):>5s}'
              f'  {fmt(jil):>7s}  {dlt(jil,u):>5s}')

        for key, val in [('IRL_v1',r1),('mask_IM',mim),('IL+pair',ilp),('jl_mIM',jmim),('jl_IL',jil)]:
            if val and u: totals[key] += val - u

    print('-' * 130)
    print(f'{"total Δ":36s}'
          f'  {"":>7s}  {totals["IRL_v1"]:>+5.2f}'
          f'  {"":>7s}  {totals["mask_IM"]:>+5.2f}'
          f'  {"":>7s}  {totals["IL+pair"]:>+5.2f}'
          f'  {"":>7s}  {totals["jl_mIM"]:>+5.2f}'
          f'  {"":>7s}  {totals["jl_IL"]:>+5.2f}')

print_summary()
