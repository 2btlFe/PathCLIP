#!/usr/bin/env python3
"""
path_adam_weights.py

Optimize ProxyCLIP path weights with Adam (gradient descent) using the same
ImageNet-S300 surrogate as greedy autoregressive / CMA-ES.

Purpose: Compare Adam vs greedy to understand whether gradient-based
optimization finds qualitatively different or better weights, which tells us
whether the discrete greedy search is limiting us.

Surrogate (differentiable):
  locality  = -mean((A_w - A_pseudo)^2)     [patch affinity agreement]
  im_score  = H(avg_probs) - avg(H(probs))  [text entropy MI, temp=15]
  objective = 0.5*locality + 0.5*im_score

Parameterization:
  w = sigmoid(w_logit)  → naturally bounded (0, 1), smooth gradients everywhere

Usage:
  CUDA_VISIBLE_DEVICES=0 python path_adam_weights.py --model vitb16
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip

DEVICE = 'cuda'

def embed_maskclip_grad(visual, s_lnd):
    """Differentiable version of embed_maskclip (no @torch.no_grad()).
    s_lnd: (L, B, D_int) LND with leading CLS row. Returns (B, N_patch, D_emb)."""
    last_blk = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    x = last_blk.ln_1(s_lnd)
    # MaskCLIP: each patch attends only to itself (identity attention)
    num_heads = attn_layer.num_heads
    _, bsz, embed_dim = x.size()
    head_dim = embed_dim // num_heads
    q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
    q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v_p = v[:, 1:, :]                              # drop CLS
    L = v_p.shape[1]
    # identity attention: softmax(-inf except diagonal=0) == eye
    attn_scores = torch.full((L, L), float('-inf'), dtype=v_p.dtype, device=DEVICE)
    attn_scores.fill_diagonal_(0.0)
    attn_scores = attn_scores.unsqueeze(0).expand(bsz * num_heads, -1, -1)
    attn_weights = F.softmax(attn_scores, dim=-1)  # constant eye matrix, no grad needed
    attn_output = torch.bmm(attn_weights, v_p)
    attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
    attn_output = attn_layer.out_proj(attn_output)
    x = attn_output.permute(1, 0, 2)              # (B, N_patch, D_int)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()                   # (B, N_patch, D_emb)
    return F.normalize(x, dim=-1)

# ── args ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--model',        default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset-size', type=int,   default=300)
p.add_argument('--n-images',     type=int,   default=150)
p.add_argument('--align-weight', type=float, default=0.5)
p.add_argument('--entropy-temp', type=float, default=15.0)
p.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn')
p.add_argument('--lr',           type=float, default=0.05)
p.add_argument('--n-steps',      type=int,   default=300)
p.add_argument('--log-every',    type=int,   default=30)
p.add_argument('--seed',         type=int,   default=42)
p.add_argument('--out-dir',      default='path_analysis_results')
args = p.parse_args()

torch.manual_seed(args.seed)
PSEUDO_PATHS = args.pseudo_paths.split(',')
LOC_WEIGHT   = 1.0 - args.align_weight
ALIGN_WEIGHT = args.align_weight

# ── model configs (same as setup_unsup_imagenet_s) ────────────────────────────
from path_greedy_autoregressive_weights_unsup import MODELS

cfg   = MODELS[args.model]
root  = pa.IMAGENET_S_ROOTS[args.dataset_size]
crop  = cfg['crop']
patch = cfg['patch']

# ── load data & model ─────────────────────────────────────────────────────────
print(f'Setting up {args.model} / ImageNet-S{args.dataset_size} '
      f'({args.n_images} images)...')

wnids, classes_withbg = pa.build_classes(root, include_background=True)
classes_nobg = classes_withbg[1:]
imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
    root, wnids, args.n_images, crop, patch, include_background=False)
N = len(imgs)

model, _, _ = open_clip.create_model_and_transforms(
    cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
model.eval().to(DEVICE)
tokenizer = open_clip.get_tokenizer(cfg['model_type'])
visual = model.visual
visual.attn_type = 'maskedclip'

# text embeddings (fixed)
with torch.no_grad():
    feats = []
    for cls in classes_nobg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
tf_nobg = torch.stack(feats).to(DEVICE)   # (n_classes, D_emb)

# ── capture path deltas ───────────────────────────────────────────────────────
n_vis_all = len(visual.transformer.resblocks)
path_keys = pa.vis_keys(n_vis_all)
n_paths   = len(path_keys)

print('  Capturing vision paths...')
capture = pa.VisCapture()
visual.weight_policy = capture
all_paths = {k: [] for k in path_keys}
with torch.no_grad():
    for b0 in range(0, N, pa.BATCH):
        b1 = min(b0 + pa.BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())

gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
N_patch, _, D_int = gpu_paths[path_keys[0]].shape

def to_full(cumsum):
    """Prepend zero CLS row: (N_patch, N, D) → (N_patch+1, N, D)."""
    s   = cumsum.half()
    cls = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    return torch.cat([cls, s], dim=0)

# fixed reference affinity (pseudo-GT)
with torch.no_grad():
    pseudo_sum = sum(gpu_paths[k] for k in PSEUDO_PATHS)
    e_ref  = embed_maskclip_grad(visual, to_full(pseudo_sum))     # (N, N_patch, D_emb)
    A_pseudo = torch.bmm(e_ref, e_ref.transpose(1, 2))            # (N, N_patch, N_patch)
    eye_mask = (~torch.eye(N_patch, dtype=torch.bool, device=DEVICE)
                .unsqueeze(0)).expand(N, -1, -1)                  # (N, N_patch, N_patch)

base_sum = sum(gpu_paths[k].float() for k in path_keys)           # uniform cumsum

# freeze model params so backward only tracks w_logit
model.requires_grad_(False)

# ── differentiable surrogate ──────────────────────────────────────────────────
def compute_surrogate(w_bounded):
    """w_bounded: (n_paths,) tensor in (0,1), gradients required."""
    cumsum = base_sum.clone()
    for i, k in enumerate(path_keys):
        cumsum = cumsum - (1.0 - w_bounded[i]) * gpu_paths[k].float()

    e_w = embed_maskclip_grad(visual, to_full(cumsum))        # (N, N_patch, D_emb)

    # locality
    A_w     = torch.bmm(e_w, e_w.transpose(1, 2))            # (N, N_patch, N_patch)
    diff2   = (A_w - A_pseudo) ** 2
    locality = -diff2[eye_mask].mean()                        # scalar

    # text entropy MI
    eps      = 1e-8
    logits   = e_w @ tf_nobg.T                                # (N, N_patch, C)
    probs    = F.softmax(logits * args.entropy_temp, dim=-1)  # (N, N_patch, C)
    patch_H  = -(probs * (probs + eps).log()).sum(dim=-1)     # (N, N_patch)
    mean_p   = probs.mean(dim=1)                              # (N, C)
    global_H = -(mean_p * (mean_p + eps).log()).sum(dim=-1)   # (N,)
    im_score = global_H.mean() - patch_H.mean()               # scalar

    return LOC_WEIGHT * locality + ALIGN_WEIGHT * im_score

# ── baseline ──────────────────────────────────────────────────────────────────
with torch.no_grad():
    base_score = compute_surrogate(torch.ones(n_paths, device=DEVICE, requires_grad=False)).item()
print(f'  Baseline (uniform): composite={base_score:.5f}')
print(f'  objective = {LOC_WEIGHT:.1f}*locality + {ALIGN_WEIGHT:.1f}*im_score  '
      f'(temp={args.entropy_temp})')
print(f'  lr={args.lr}  n_steps={args.n_steps}  param=sigmoid(logit)\n')

# ── Adam optimization ─────────────────────────────────────────────────────────
# init: sigmoid(0) = 0.5  (midpoint, unbiased start)
w_logit = torch.zeros(n_paths, device=DEVICE, requires_grad=True)
optimizer = torch.optim.Adam([w_logit], lr=args.lr)

history = []
t_start = time.time()
best_score = base_score
best_w_np  = np.ones(n_paths)

attn_idx = [i for i, k in enumerate(path_keys) if '_attn' in k]
ffn_idx  = [i for i, k in enumerate(path_keys) if '_ffn'  in k]

print(f'  {"step":>5s}  {"score":>10s}  {"Δbase":>8s}  {"elapsed":>8s}')
print('  ' + '-' * 40)

for step in range(1, args.n_steps + 1):
    optimizer.zero_grad()
    w = torch.sigmoid(w_logit)
    score = compute_surrogate(w)
    loss  = -score
    loss.backward()
    optimizer.step()

    s = score.item()
    if s > best_score:
        best_score = s
        best_w_np  = torch.sigmoid(w_logit).detach().cpu().numpy().copy()
    history.append(s)

    if step % args.log_every == 0 or step == 1:
        elapsed = time.time() - t_start
        print(f'  {step:>5d}  {s:>10.5f}  {s-base_score:>+8.5f}  '
              f'{elapsed:>7.1f}s', flush=True)

elapsed_total = time.time() - t_start
print(f'\nDone: {args.n_steps} steps, {elapsed_total:.1f}s')

# ── report final weights ──────────────────────────────────────────────────────
final_w = torch.sigmoid(w_logit).detach().cpu().numpy()
print(f'\nFinal weights (step {args.n_steps}):')
print(f'  composite={history[-1]:.5f}  (baseline={base_score:.5f}, '
      f'Δ={history[-1]-base_score:+.5f})')
print(f'  best seen: {best_score:.5f} (Δ={best_score-base_score:+.5f})')

for label, w_np in [('final', final_w), ('best', best_w_np)]:
    print(f'\n  [{label}]')
    print(f"    conv : {w_np[0]:.3f}")
    av = [round(float(w_np[i]), 3) for i in attn_idx]
    fv = [round(float(w_np[i]), 3) for i in ffn_idx]
    print(f"    attn : {av}")
    print(f"    ffn  : {fv}")
    n_lo = sum(1 for v in w_np if v < 0.1)
    n_hi = sum(1 for v in w_np if v > 0.9)
    print(f"    low(<0.1)={n_lo}  high(>0.9)={n_hi}  "
          f"mean={w_np.mean():.3f}  std={w_np.std():.3f}")

# ── save ──────────────────────────────────────────────────────────────────────
best_dict  = {k: round(float(best_w_np[i]),  4) for i, k in enumerate(path_keys)}
final_dict = {k: round(float(final_w[i]), 4) for i, k in enumerate(path_keys)}
result = {
    'method':         'adam',
    'model':          args.model,
    'dataset_size':   args.dataset_size,
    'n_images':       args.n_images,
    'alignment_mode': 'text_entropy_im',
    'align_weight':   ALIGN_WEIGHT,
    'entropy_temp':   args.entropy_temp,
    'lr':             args.lr,
    'n_steps':        args.n_steps,
    'seed':           args.seed,
    'baseline_score': float(base_score),
    'best_score':     float(best_score),
    'final_score':    float(history[-1]),
    'history':        history,
    'best_weights':   best_dict,
    'final_weights':  final_dict,
    'path_keys':      path_keys,
}
out_path = os.path.join(
    args.out_dir,
    f'path_adam_{args.model}_lr{args.lr}_s{args.n_steps}'
    f'_imagenet_s{args.dataset_size}.json')
os.makedirs(args.out_dir, exist_ok=True)
with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)
print(f'\nSaved → {out_path}')
