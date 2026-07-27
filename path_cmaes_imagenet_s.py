#!/usr/bin/env python3
"""
path_cmaes_imagenet_s.py

CMA-ES joint optimization of ProxyCLIP path weights using the ImageNet-S300
surrogate objective (text_entropy_im + unsup_locality).

Supports multi-model joint surrogate: objective is the AVERAGE surrogate
score across all specified models → backbone-agnostic weights.

Regularization:
  L1 toward 0.5:  λ   * Σ|w_i - 0.5|
  Smoothness:     λ_s * (Σ(Δattn)² + Σ(Δffn)²)

Usage (single model):
  CUDA_VISIBLE_DEVICES=0 python path_cmaes_imagenet_s.py --models vitb16

Usage (multi-model joint surrogate):
  CUDA_VISIBLE_DEVICES=0 python path_cmaes_imagenet_s.py \
    --models vitb16,vitb16_openclip,vitb16_metaclip
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import cma

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
from path_greedy_autoregressive_weights_unsup import setup_unsup_imagenet_s

# ── args ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--models',       default='vitb16',
               help='Comma-separated model keys. Multiple → joint surrogate average.')
p.add_argument('--dataset-size', type=int,   default=300)
p.add_argument('--n-images',     type=int,   default=150)
p.add_argument('--align-weight', type=float, default=0.5)
p.add_argument('--entropy-temp', type=float, default=15.0)
p.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn')
p.add_argument('--max-evals',    type=int,   default=2000)
p.add_argument('--sigma0',       type=float, default=0.5)
p.add_argument('--popsize',      type=int,   default=26)
p.add_argument('--c1-scale',     type=float, default=0.5)
p.add_argument('--cmu-scale',    type=float, default=0.5)
p.add_argument('--reg-lambda',   type=float, default=0.001,
               help='L1 regularization toward 0.5')
p.add_argument('--reg-smooth',   type=float, default=0.005,
               help='Smoothness regularization for attn/ffn streams')
p.add_argument('--w-min',        type=float, default=0.0)
p.add_argument('--seed',         type=int,   default=42)
p.add_argument('--out-dir',      default='path_analysis_results')
args = p.parse_args()

MODEL_KEYS   = [m.strip() for m in args.models.split(',')]
ALIGN_WEIGHT = args.align_weight
LOC_WEIGHT   = 1.0 - ALIGN_WEIGHT
PSEUDO_PATHS = args.pseudo_paths.split(',')
JOINT        = len(MODEL_KEYS) > 1

# ── setup surrogate for each model ───────────────────────────────────────────
models_data = []   # list of (path_keys, base_sum, deltas, evaluate)
for mkey in MODEL_KEYS:
    print(f'Setting up ImageNet-S{args.dataset_size} surrogate ({mkey}, '
          f'{args.n_images} images)...')
    path_keys_m, gpu_paths_m, base_sum_m, evaluate_m = setup_unsup_imagenet_s(
        mkey, args.n_images, args.dataset_size,
        pseudo_paths=PSEUDO_PATHS,
        alignment_mode='text_entropy_im',
        entropy_temp=args.entropy_temp,
    )
    deltas_m = {k: gpu_paths_m[k].float() for k in path_keys_m}
    models_data.append((path_keys_m, base_sum_m, deltas_m, evaluate_m))

path_keys = models_data[0][0]   # same for all vitb16 variants
n_paths   = len(path_keys)
attn_idx  = [i for i, k in enumerate(path_keys) if '_attn' in k]
ffn_idx   = [i for i, k in enumerate(path_keys) if '_ffn'  in k]

REG_LAMBDA = args.reg_lambda
REG_SMOOTH = args.reg_smooth

# ── objective ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def obj(w_vec):
    w_vec  = np.clip(w_vec, args.w_min, 1.0)
    w_dict = {k: float(w_vec[i]) for i, k in enumerate(path_keys)}

    # surrogate: average across all models
    scores = []
    for path_keys_m, base_sum_m, deltas_m, evaluate_m in models_data:
        cumsum_m = base_sum_m.clone()
        for k in path_keys_m:
            wk = w_dict[k]
            if abs(wk - 1.0) > 1e-6:
                cumsum_m -= (1.0 - wk) * deltas_m[k]
        v_m = evaluate_m(cumsum_m, w_dict)
        scores.append(LOC_WEIGHT * v_m[0] + ALIGN_WEIGHT * v_m[1])
    surrogate = float(np.mean(scores))

    l1_reg = REG_LAMBDA * np.sum(np.abs(w_vec - 0.5))
    smooth  = REG_SMOOTH * (np.sum(np.diff(w_vec[attn_idx])**2)
                           + np.sum(np.diff(w_vec[ffn_idx])**2))
    return -(surrogate - l1_reg - smooth)

# ── baseline ──────────────────────────────────────────────────────────────────
t0 = time.time()
base_scores = []
print(f'\nBaseline (uniform weights):')
for mkey, (path_keys_m, base_sum_m, deltas_m, evaluate_m) in zip(MODEL_KEYS, models_data):
    v_m = evaluate_m(base_sum_m.clone(), {k: 1.0 for k in path_keys_m})
    s_m = LOC_WEIGHT * v_m[0] + ALIGN_WEIGHT * v_m[1]
    base_scores.append(s_m)
    print(f'  {mkey:22s}  locality={v_m[0]:.5f}  im={v_m[1]:.5f}  '
          f'composite={s_m:.5f}  real_align={v_m[2]:.4f}')
t_eval     = time.time() - t0
base_score = float(np.mean(base_scores))
print(f'  {"avg":22s}  composite={base_score:.5f}')
print(f'  reg_lambda={REG_LAMBDA}  reg_smooth={REG_SMOOTH}')
print(f'  time/eval={t_eval:.3f}s  '
      f'→  ~{args.max_evals * t_eval / 60:.1f} min estimated\n')

# ── CMA-ES ────────────────────────────────────────────────────────────────────
x0 = np.ones(n_paths)

C1_DEFAULT  = 0.0033
CMU_DEFAULT = 0.025
c1_val  = C1_DEFAULT  * args.c1_scale
cmu_val = CMU_DEFAULT * args.cmu_scale
print(f'  c1: {C1_DEFAULT:.5f}→{c1_val:.5f}  '
      f'cmu: {CMU_DEFAULT:.5f}→{cmu_val:.5f}')

es = cma.CMAEvolutionStrategy(
    x0, args.sigma0,
    {
        'bounds':      [[args.w_min] * n_paths, [1.0] * n_paths],
        'popsize':     args.popsize,
        'maxfevals':   args.max_evals,
        'CMA_rankone': c1_val,
        'CMA_rankmu':  cmu_val,
        'tolx':        1e-3,
        'tolfun':      1e-4,
        'seed':        args.seed,
        'verbose':    -9,
    }
)

best_score = base_score
best_w     = x0.copy()
n_evals    = 0
t_start    = time.time()

print(f'CMA-ES: popsize={es.popsize}, dim={n_paths}, sigma0={args.sigma0}, '
      f'max_evals={args.max_evals}')
print(f'  models: {MODEL_KEYS}  ({"joint avg" if JOINT else "single"})')
print(f'  {"gen":>4s}  {"best_score":>12s}  {"gen_mean":>12s}  '
      f'{"sigma":>9s}  {"elapsed":>8s}')
print('  ' + '-' * 56)

gen = 0
while not es.stop():
    solutions = es.ask()
    fitnesses = []
    for x in solutions:
        f = obj(x)
        fitnesses.append(f)
        n_evals += 1
        if -f > best_score:
            best_score = -f
            best_w     = np.clip(x, args.w_min, 1.0).copy()
    es.tell(solutions, fitnesses)
    gen += 1
    if gen == 1 or gen % 10 == 0:
        elapsed = time.time() - t_start
        print(f'  {gen:>4d}  {best_score:>12.6f}  {-np.mean(fitnesses):>12.6f}  '
              f'{es.sigma:>9.6f}  {elapsed:>7.1f}s', flush=True)

elapsed_total = time.time() - t_start
print(f'\nDone: {n_evals} evals, {elapsed_total:.1f}s')

# ── evaluate best weights per model ──────────────────────────────────────────
best_w = np.clip(best_w, args.w_min, 1.0)
w_best_dict = {k: float(best_w[i]) for i, k in enumerate(path_keys)}

print(f'\nBest weights — per-model surrogate:')
best_scores = []
for mkey, (path_keys_m, base_sum_m, deltas_m, evaluate_m) in zip(MODEL_KEYS, models_data):
    cumsum_m = base_sum_m.clone()
    for k in path_keys_m:
        wk = w_best_dict[k]
        if abs(wk - 1.0) > 1e-6:
            cumsum_m -= (1.0 - wk) * deltas_m[k]
    v_m = evaluate_m(cumsum_m, w_best_dict)
    s_m = LOC_WEIGHT * v_m[0] + ALIGN_WEIGHT * v_m[1]
    best_scores.append(s_m)
    print(f'  {mkey:22s}  composite={s_m:.5f}  real_align={v_m[2]:.4f}')
best_score_final = float(np.mean(best_scores))
print(f'  {"avg":22s}  composite={best_score_final:.5f}  '
      f'(baseline={base_score:.5f}, Δ={best_score_final-base_score:+.5f})')

# ── print weights ─────────────────────────────────────────────────────────────
best_dict = {k: round(float(best_w[i]), 4) for i, k in enumerate(path_keys)}
print('\n--- Best path weights ---')
print(f"  conv : {best_dict['conv']:.4f}")
attn_vals = [best_dict.get(f'Layer_{i}_attn', 1.0) for i in range(11)]
ffn_vals  = [best_dict.get(f'Layer_{i}_ffn',  1.0) for i in range(11)]
print(f"  attn : {[round(v, 3) for v in attn_vals]}")
print(f"  ffn  : {[round(v, 3) for v in ffn_vals]}")
print(f"  suppressed (<0.1): {sum(1 for v in best_dict.values() if v < 0.1)}/{n_paths}")

# ── save ──────────────────────────────────────────────────────────────────────
model_tag = '+'.join(MODEL_KEYS) if JOINT else MODEL_KEYS[0]
result = {
    'method':         'cmaes_imagenet_s',
    'models':         MODEL_KEYS,
    'joint':          JOINT,
    'dataset_size':   args.dataset_size,
    'n_images':       args.n_images,
    'alignment_mode': 'text_entropy_im',
    'align_weight':   ALIGN_WEIGHT,
    'entropy_temp':   args.entropy_temp,
    'pseudo_paths':   PSEUDO_PATHS,
    'n_evals':        n_evals,
    'sigma0':         args.sigma0,
    'popsize':        args.popsize,
    'seed':           args.seed,
    'reg_lambda':     REG_LAMBDA,
    'reg_smooth':     REG_SMOOTH,
    'w_min':          args.w_min,
    'baseline_score': float(base_score),
    'best_score':     float(best_score_final),
    'delta_score':    float(best_score_final - base_score),
    'best_weights':   best_dict,
    'path_keys':      path_keys,
}
out_path = os.path.join(
    args.out_dir,
    f'path_cmaes_imagenet_s{args.dataset_size}_{model_tag}'
    f'_pop{args.popsize}_sig{args.sigma0}'
    f'_reg{REG_LAMBDA}_smooth{REG_SMOOTH}_wmin{args.w_min}.json')
os.makedirs(args.out_dir, exist_ok=True)
with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)
print(f'\nSaved → {out_path}')
