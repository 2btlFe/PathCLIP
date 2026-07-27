#!/usr/bin/env python3
"""
path_cmaes_proxyclip.py

CMA-ES joint optimization of all 23 ProxyCLIP path weights simultaneously.
Objective: maximize mIoU on 150-image proxy eval (real labels, VOC21).

Unlike greedy autoregressive (optimizes one path at a time), CMA-ES updates all
weights jointly and learns their covariance structure — capturing path synergies.

Usage:
  CUDA_VISIBLE_DEVICES=0 python path_cmaes_proxyclip.py [--model vitb16] [--dataset voc21]
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import cma

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
from path_realdata_proxyclip import setup_proxyclip

# ── args ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--model',    default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset',  default='voc21', choices=['voc21', 'cityscapes'])
p.add_argument('--n-images', type=int,   default=150)
p.add_argument('--max-evals',type=int,   default=500)
p.add_argument('--sigma0',   type=float, default=0.3)
p.add_argument('--seed',     type=int,   default=42)
p.add_argument('--out-dir',  default='path_analysis_results')
args = p.parse_args()

MODEL, DATASET, N_IMAGES = args.model, args.dataset, args.n_images

# ── proxy eval setup ──────────────────────────────────────────────────────────
print(f'Setting up proxy eval: {MODEL} / {DATASET} ({N_IMAGES} images)...')
path_keys, gpu_paths, base_sum, evaluate = setup_proxyclip(MODEL, DATASET, N_IMAGES)
n_paths = len(path_keys)
deltas  = {k: gpu_paths[k].float() for k in path_keys}
print(f'  n_paths = {n_paths}')

@torch.no_grad()
def obj(w_vec):
    """Returns -mIoU (CMA-ES minimizes)."""
    w_vec   = np.clip(w_vec, 0.0, 1.0)
    cumsum  = base_sum.clone()
    for i, k in enumerate(path_keys):
        wk = float(w_vec[i])
        if abs(wk - 1.0) > 1e-6:
            cumsum -= (1.0 - wk) * deltas[k]
    miou, _ = evaluate(cumsum)
    return -miou

# ── baseline ──────────────────────────────────────────────────────────────────
t0 = time.time()
uniform_miou = -obj(np.ones(n_paths))
t_eval = time.time() - t0
print(f'Baseline (uniform): mIoU = {uniform_miou:.4f}')
print(f'Time per eval: {t_eval:.3f}s  →  ~{args.max_evals * t_eval / 60:.1f} min estimated\n')

# ── CMA-ES ────────────────────────────────────────────────────────────────────
x0 = np.ones(n_paths)      # warm-start at uniform weights

es = cma.CMAEvolutionStrategy(
    x0, args.sigma0,
    {
        'bounds':    [[0.0] * n_paths, [1.0] * n_paths],
        'maxfevals': args.max_evals,
        'tolx':      1e-5,
        'tolfun':    1e-6,
        'seed':      args.seed,
        'verbose':  -9,
    }
)

best_miou = uniform_miou
best_w    = x0.copy()
n_evals   = 0
t_start   = time.time()

print(f'CMA-ES: popsize={es.popsize}, dim={n_paths}, sigma0={args.sigma0}, max_evals={args.max_evals}')
print(f'  {"gen":>4s}  {"best_mIoU":>10s}  {"gen_mean":>10s}  {"sigma":>9s}  {"elapsed":>8s}')
print('  ' + '-' * 52)

gen = 0
while not es.stop():
    solutions = es.ask()
    clipped   = [np.clip(x, 0.0, 1.0) for x in solutions]
    fitnesses = []
    for x in clipped:
        f = obj(x)
        fitnesses.append(f)
        n_evals += 1
        if -f > best_miou:
            best_miou = -f
            best_w    = x.copy()
    es.tell(solutions, fitnesses)
    gen += 1

    if gen == 1 or gen % 5 == 0:
        elapsed = time.time() - t_start
        print(f'  {gen:>4d}  {best_miou:>10.4f}  {-np.mean(fitnesses):>10.4f}  '
              f'{es.sigma:>9.6f}  {elapsed:>7.1f}s', flush=True)

elapsed_total = time.time() - t_start
print(f'\nDone: {n_evals} evals, {elapsed_total:.1f}s total')
print(f'Best mIoU: {best_miou:.4f}  (uniform: {uniform_miou:.4f}, Δ={best_miou-uniform_miou:+.4f})')

# ── format best weights ───────────────────────────────────────────────────────
best_w    = np.clip(best_w, 0.0, 1.0)
best_dict = {k: round(float(best_w[i]), 4) for i, k in enumerate(path_keys)}

print('\n--- Best path weights (CMA-ES) ---')
print(f"  conv : {best_dict['conv']:.4f}")
attn_vals = [best_dict.get(f'Layer_{i}_attn', 1.0) for i in range(11)]
ffn_vals  = [best_dict.get(f'Layer_{i}_ffn',  1.0) for i in range(11)]
print(f"  attn : {[round(v, 3) for v in attn_vals]}")
print(f"  ffn  : {[round(v, 3) for v in ffn_vals]}")

n_suppressed = sum(1 for v in best_dict.values() if v < 0.1)
print(f"  suppressed paths (<0.1): {n_suppressed}/{n_paths}")

# ── save ──────────────────────────────────────────────────────────────────────
result = {
    'method':        'cmaes',
    'model':         MODEL,
    'dataset':       DATASET,
    'n_images':      N_IMAGES,
    'n_evals':       n_evals,
    'sigma0':        args.sigma0,
    'seed':          args.seed,
    'uniform_miou':  float(uniform_miou),
    'best_miou':     float(best_miou),
    'delta':         float(best_miou - uniform_miou),
    'best_weights':  best_dict,
    'path_keys':     path_keys,
}
out_path = os.path.join(args.out_dir, f'path_cmaes_{MODEL}_{DATASET}.json')
os.makedirs(args.out_dir, exist_ok=True)
with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)
print(f'\nSaved → {out_path}')
