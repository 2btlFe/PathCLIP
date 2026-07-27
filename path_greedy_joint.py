#!/usr/bin/env python3
"""
path_greedy_joint.py

Joint greedy autoregressive path weight search across multiple CLIP models.

Objective at each step:
  score = avg over models of [0.5 * unsup_locality + 0.5 * text_entropy_im]

Unlike single-model greedy, each coordinate update maximizes the AVERAGE
surrogate across all specified models → backbone-agnostic weights.

Usage:
  CUDA_VISIBLE_DEVICES=0 python path_greedy_joint.py \
    --models vitb16,vitb16_openclip,vitb16_metaclip
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
from path_greedy_autoregressive_weights_unsup import setup_unsup_imagenet_s

# ── args ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--models',       default='vitb16,vitb16_openclip,vitb16_metaclip')
p.add_argument('--dataset-size', type=int,   default=300)
p.add_argument('--n-images',     type=int,   default=150)
p.add_argument('--align-weight', type=float, default=0.5)
p.add_argument('--entropy-temp', type=float, default=15.0)
p.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn')
p.add_argument('--candidates',   default='0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0',
               help='Discrete weight candidates for grid search')
p.add_argument('--n-rounds',     type=int,   default=5)
p.add_argument('--order-mode',   default='gain_desc',
               choices=['gain_desc', 'sequential'])
p.add_argument('--out-dir',      default='path_analysis_results')
args = p.parse_args()

MODEL_KEYS   = [m.strip() for m in args.models.split(',')]
ALIGN_WEIGHT = args.align_weight
LOC_WEIGHT   = 1.0 - ALIGN_WEIGHT
PSEUDO_PATHS = args.pseudo_paths.split(',')
CANDIDATES   = [float(c) for c in args.candidates.split(',')]

print(f'Joint greedy autoregressive — {len(MODEL_KEYS)} models')
print(f'  models     : {MODEL_KEYS}')
print(f'  candidates : {CANDIDATES}  ({len(CANDIDATES)} values)')
print(f'  n_rounds   : {args.n_rounds}')
print(f'  objective  : {LOC_WEIGHT:.1f}*locality + {ALIGN_WEIGHT:.1f}*text_entropy_im')

# ── setup surrogate for each model ───────────────────────────────────────────
models_data = []
for mkey in MODEL_KEYS:
    print(f'\nSetting up {mkey} surrogate ({args.n_images} images)...')
    path_keys_m, gpu_paths_m, base_sum_m, evaluate_m = setup_unsup_imagenet_s(
        mkey, args.n_images, args.dataset_size,
        pseudo_paths=PSEUDO_PATHS,
        alignment_mode='text_entropy_im',
        entropy_temp=args.entropy_temp,
    )
    deltas_m = {k: gpu_paths_m[k].float() for k in path_keys_m}
    models_data.append((path_keys_m, base_sum_m, deltas_m, evaluate_m))

path_keys = models_data[0][0]
n_paths   = len(path_keys)

def score_v(v):
    return LOC_WEIGHT * v[0] + ALIGN_WEIGHT * v[1]

@torch.no_grad()
def eval_w_joint(w):
    """Returns (avg_score, per_model_scores, per_model_v)."""
    per_scores, per_v = [], []
    for path_keys_m, base_sum_m, deltas_m, evaluate_m in models_data:
        cumsum_m = base_sum_m.clone()
        for k in path_keys_m:
            wk = w[k]
            if abs(wk - 1.0) > 1e-9:
                cumsum_m -= (1.0 - wk) * deltas_m[k]
        v_m = evaluate_m(cumsum_m, w)
        per_scores.append(score_v(v_m))
        per_v.append(v_m)
    return float(np.mean(per_scores)), per_scores, per_v

# ── baseline ──────────────────────────────────────────────────────────────────
t0 = time.time()
w_uni = {k: 1.0 for k in path_keys}
base_avg, base_per, base_v = eval_w_joint(w_uni)
t_eval = time.time() - t0

print(f'\nBaseline (uniform):')
for mkey, s, v in zip(MODEL_KEYS, base_per, base_v):
    print(f'  {mkey:22s}  locality={v[0]:.5f}  im={v[1]:.5f}  '
          f'composite={s:.5f}  real_align={v[2]:.4f}')
print(f'  {"avg":22s}  composite={base_avg:.5f}')
print(f'  time/eval={t_eval:.3f}s  '
      f'→  ~{len(CANDIDATES)*n_paths*args.n_rounds*t_eval:.0f}s estimated\n')

# ── single-path gain analysis (for ordering) ─────────────────────────────────
print('Computing single-path gains for ordering...')
single_gain = {}
single_best = {}
for k in path_keys:
    best_val, best_s = 1.0, base_avg
    for c in CANDIDATES:
        if abs(c - 1.0) < 1e-9:
            continue
        w_test = dict(w_uni); w_test[k] = c
        s, _, _ = eval_w_joint(w_test)
        if s > best_s:
            best_s, best_val = s, c
    single_gain[k] = best_s - base_avg
    single_best[k] = best_val

if args.order_mode == 'gain_desc':
    order = sorted(path_keys, key=lambda k: -abs(single_gain[k]))
else:
    order = list(path_keys)
print(f'  Top-5 impactful paths: {order[:5]}')

# ── greedy autoregressive ─────────────────────────────────────────────────────
w = {k: 1.0 for k in path_keys}
history = []
t_start = time.time()

for rnd in range(args.n_rounds):
    changed = False
    for k in order:
        best_val, best_s = w[k], -1e9
        for c in CANDIDATES:
            w[k] = c
            s, _, _ = eval_w_joint(w)
            if s > best_s:
                best_s, best_val = s, c
        if abs(best_val - w[k]) > 1e-9:
            changed = True
        w[k] = best_val

    final_avg, final_per, final_v = eval_w_joint(w)
    elapsed = time.time() - t_start
    print(f'\nRound {rnd+1}  (avg_composite={final_avg:.5f}, '
          f'Δ={final_avg-base_avg:+.5f}, elapsed={elapsed:.0f}s, changed={changed})')
    for mkey, s, v in zip(MODEL_KEYS, final_per, final_v):
        print(f'  {mkey:22s}  locality={v[0]:.5f}  im={v[1]:.5f}  '
              f'composite={s:.5f}  real_align={v[2]:.4f}')
    history.append({'round': rnd+1, 'weights': dict(w),
                    'avg_score': final_avg, 'per_scores': final_per})
    if not changed:
        print('  → converged')
        break

# ── final result ──────────────────────────────────────────────────────────────
final_avg, final_per, final_v = eval_w_joint(w)
print(f'\n{"="*65}')
print(f'FINAL avg composite: {final_avg:.5f}  (baseline: {base_avg:.5f}, '
      f'Δ={final_avg-base_avg:+.5f})')
for mkey, s, v in zip(MODEL_KEYS, final_per, final_v):
    print(f'  {mkey:22s}  composite={s:.5f}  real_align={v[2]:.4f}')

print('\n--- Final path weights ---')
print(f"  conv : {w['conv']:.4f}")
attn_vals = [w.get(f'Layer_{i}_attn', 1.0) for i in range(11)]
ffn_vals  = [w.get(f'Layer_{i}_ffn',  1.0) for i in range(11)]
print(f"  attn : {[round(v, 2) for v in attn_vals]}")
print(f"  ffn  : {[round(v, 2) for v in ffn_vals]}")

suppressed = {k: v for k, v in w.items() if v < 0.9}
print(f"  suppressed (w<0.9): {len(suppressed)}/{n_paths}")
for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
    print(f"    {k:20s} w={v:.2f}")

# ── save ──────────────────────────────────────────────────────────────────────
model_tag = '+'.join(MODEL_KEYS)
result = {
    'method':         'greedy_joint',
    'models':         MODEL_KEYS,
    'dataset_size':   args.dataset_size,
    'n_images':       args.n_images,
    'alignment_mode': 'text_entropy_im',
    'align_weight':   ALIGN_WEIGHT,
    'entropy_temp':   args.entropy_temp,
    'pseudo_paths':   PSEUDO_PATHS,
    'candidates':     CANDIDATES,
    'n_rounds':       args.n_rounds,
    'baseline_avg':   float(base_avg),
    'final_avg':      float(final_avg),
    'delta':          float(final_avg - base_avg),
    'final_per_model': {m: s for m, s in zip(MODEL_KEYS, final_per)},
    'final_weights':  {k: round(float(v), 4) for k, v in w.items()},
    'path_keys':      path_keys,
    'history':        history,
}
out_path = os.path.join(
    args.out_dir,
    f'path_greedy_joint_{model_tag}_imagenet_s{args.dataset_size}.json')
os.makedirs(args.out_dir, exist_ok=True)
with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)
print(f'\nSaved → {out_path}')
