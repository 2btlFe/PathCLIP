#!/usr/bin/env python3
"""
sweep_mask_clust_full.py

Full mmseg eval for cluster_IM / clust+loc objectives (joint-layer, joint-filter δ=0.2):
  cluster_IM  — cluster-level IM: inter-cluster diversity - intra-cluster confidence
  clust+loc   — cluster_IM + locality penalty

Usage:
  CUDA_VISIBLE_DEVICES=1 python sweep_mask_clust_full.py run
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

WORK_ROOT = 'work_logs/sweep_mask_clust_full'
RESULTS   = 'work_logs/sweep_mask_clust_full_results.tsv'

JL_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150_modelayer_jf.json'
with open(JL_JSON) as f:
    _d = json.load(f)

VARIANTS = [
    ('cluster_IM', json.dumps(_d['objectives']['cluster_IM']['weights'])),
    ('clust+loc',  json.dumps(_d['objectives']['clust+loc']['weights'])),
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

if len(sys.argv) > 1 and sys.argv[1] == 'run':
    os.makedirs(WORK_ROOT, exist_ok=True)
    for model, dataset, cfg in CONFIGS:
        for v, ws in VARIANTS:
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
    jl   = load_tsv('work_logs/sweep_mask_jointlayer_full_results.tsv')
    hyb  = load_tsv('work_logs/sweep_mask_confhyb_full_results.tsv')

    print(f'\n{"="*130}')
    print('SWEEP_MASK_CLUST: uniform | jl_IM+loc | hyb+loc | cluster_IM | clust+loc')
    print(f'  (joint-layer, joint-filter δ=0.2)')
    print(f'{"="*130}')
    hdr = (f'{"model":22s}  {"dataset":12s}  {"uniform":>7s}'
           f'  {"jl_IL":>7s}  {"Δ":>5s}'
           f'  {"hyb+loc":>7s}  {"Δ":>5s}'
           f'  {"clust_IM":>8s}  {"Δ":>5s}'
           f'  {"clust+loc":>9s}  {"Δ":>5s}')
    print(hdr)
    print('-' * 125)

    totals = {k: 0. for k in ['jl_IL', 'hyb+loc', 'cluster_IM', 'clust+loc']}
    counts = {k: 0  for k in totals}
    for model, dataset, _ in CONFIGS:
        u    = uni.get((model, dataset, 'uniform'))
        jlil = jl.get((model, dataset, 'jl_IM+loc'))
        hyl  = hyb.get((model, dataset, 'hyb+loc'))
        cim  = new_rows.get((model, dataset, 'cluster_IM'))
        cl   = new_rows.get((model, dataset, 'clust+loc'))

        def fmt(x):    return f'{x:.2f}' if x is not None else '—'
        def dlt(x, b): return f'{x-b:+.2f}' if (x is not None and b is not None) else '—'

        print(f'{model:22s}  {dataset:12s}  {fmt(u):>7s}'
              f'  {fmt(jlil):>7s}  {dlt(jlil,u):>5s}'
              f'  {fmt(hyl):>7s}  {dlt(hyl,u):>5s}'
              f'  {fmt(cim):>8s}  {dlt(cim,u):>5s}'
              f'  {fmt(cl):>9s}  {dlt(cl,u):>5s}')

        for key, val in [('jl_IL',jlil),('hyb+loc',hyl),('cluster_IM',cim),('clust+loc',cl)]:
            if val is not None and u is not None:
                totals[key] += val - u
                counts[key] += 1

    print('-' * 125)
    def tot(k): return f'{totals[k]:>+5.2f}({counts[k]})' if counts[k] else '—'
    print(f'{"total Δ":36s}'
          f'  {"":>7s}  {tot("jl_IL"):>10s}'
          f'  {"":>7s}  {tot("hyb+loc"):>10s}'
          f'  {"":>8s}  {tot("cluster_IM"):>10s}'
          f'  {"":>9s}  {tot("clust+loc"):>10s}')

print_summary()
