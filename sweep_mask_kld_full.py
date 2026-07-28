#!/usr/bin/env python3
"""
sweep_mask_kld_full.py

Full mmseg eval for IM+ret(KLD) weights on 6 configs.
Weights: IM+ret objective with KLD-based retention, n=150, annealing.
  12 paths changed, +3.3% mask_IM, small KLD drift.

Usage:
  CUDA_VISIBLE_DEVICES=0 python sweep_mask_kld_full.py 0
  CUDA_VISIBLE_DEVICES=1 python sweep_mask_kld_full.py 1
  (no arg) → summary only
"""
import json, os, subprocess, sys, time, glob

GPU_IDX   = int(sys.argv[1]) if len(sys.argv) > 1 else None
WORK_ROOT = 'work_logs/sweep_mask_kld_full'
RESULTS   = 'work_logs/sweep_mask_kld_full_results.tsv'

MASK_JSON = 'path_analysis_results/mask_compare_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json'
with open(MASK_JSON) as f:
    _d = json.load(f)

VARIANTS = [('im_ret_kld', json.dumps(_d['objectives']['IM+ret']['weights']))]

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
    kld_rows = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            p = line.strip().split('\t')
            if len(p) == 4:
                kld_rows[(p[1], p[2], p[3])] = float(p[0])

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

    uni   = load_tsv('work_logs/sweep_margin_full_results.tsv', 'uniform')
    v1    = load_tsv('work_logs/sweep_mask_im_full_results.tsv')      # mask_im_loc (n=100)
    v2    = load_tsv('work_logs/sweep_mask_im_v2_full_results.tsv')   # mask_IM, IRL_v2 (n=150)

    print(f'\n{"="*115}')
    print('SWEEP_MASK_KLD: uniform | IRL_v1(n=100) | mask_IM(n=150) | IRL_v2(n=150) | IM+ret_KLD(n=150)')
    print(f'{"="*115}')
    hdr = (f'{"model":22s}  {"dataset":12s}  {"uniform":>8s}'
           f'  {"IRL_v1":>8s}  {"Δ":>5s}'
           f'  {"mask_IM":>8s}  {"Δ":>5s}'
           f'  {"IRL_v2":>7s}  {"Δ":>5s}'
           f'  {"KLD_ret":>8s}  {"Δ":>5s}')
    print(hdr)
    print('-' * 110)

    totals = {'IRL_v1': 0, 'mask_IM': 0, 'IRL_v2': 0, 'KLD_ret': 0}
    for model, dataset, _ in CONFIGS:
        u   = uni.get((model, dataset, 'uniform'))
        v1_ = v1.get((model, dataset, 'mask_im_loc'))
        mim = v2.get((model, dataset, 'mask_IM'))
        irl = v2.get((model, dataset, 'IM+ret+loc'))
        kld = kld_rows.get((model, dataset, 'im_ret_kld'))

        def fmt(x):   return f'{x:.2f}' if x is not None else '—'
        def dlt(x, b): return f'{x-b:+.2f}' if (x and b) else '—'

        print(f'{model:22s}  {dataset:12s}  {fmt(u):>8s}'
              f'  {fmt(v1_):>8s}  {dlt(v1_,u):>5s}'
              f'  {fmt(mim):>8s}  {dlt(mim,u):>5s}'
              f'  {fmt(irl):>7s}  {dlt(irl,u):>5s}'
              f'  {fmt(kld):>8s}  {dlt(kld,u):>5s}')

        for key, val in [('IRL_v1',v1_),('mask_IM',mim),('IRL_v2',irl),('KLD_ret',kld)]:
            if val and u: totals[key] += val - u

    print('-' * 110)
    print(f'{"total Δ":22s}  {"":12s}  {"":>8s}'
          f'  {"":>8s}  {totals["IRL_v1"]:>+5.2f}'
          f'  {"":>8s}  {totals["mask_IM"]:>+5.2f}'
          f'  {"":>7s}  {totals["IRL_v2"]:>+5.2f}'
          f'  {"":>8s}  {totals["KLD_ret"]:>+5.2f}')

print_summary()
