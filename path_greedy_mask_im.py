#!/usr/bin/env python3
"""
path_greedy_mask_im.py

Greedy autoregressive path weight search with a new surrogate:

  mask_IM(w) = text IM computed ONLY on the foreground mask region

The foreground mask is FIXED from the baseline (full CLIP, all paths=1):
  1. Capture L3+L4 attn features per image
  2. Run CLS→patch attention from resblocks[3] and resblocks[4]
  3. K-means (k=5) on L3+L4 patch features
  4. Select cluster with highest mean CLS-attn overlap → foreground mask M[i]

Objective per candidate weight vector w:
  locality(w)  = -mean((A_w - A_pseudo)^2)      [existing]
  mask_IM(w)   = H(avg_probs[M]) - avg(H(probs[M]))   [new]
  score(w)     = loc_weight * locality(w) + align_weight * mask_IM(w)

Usage:
  CUDA_VISIBLE_DEVICES=0 python path_greedy_mask_im.py \
      --model vitb16 --n-images 150 --n-rounds 5
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_greedy_autoregressive_weights_unsup import MODELS, svd_debias
from path_greedy_autoregressive_weights import anneal_candidates, CANDIDATES

DEVICE = 'cuda'

# ── args ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--model',          default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset-size',   type=int,   default=300)
p.add_argument('--n-images',       type=int,   default=150)
p.add_argument('--align-weight',   type=float, default=0.5)
p.add_argument('--entropy-temp',   type=float, default=15.0)
p.add_argument('--n-clusters',     type=int,   default=5)
p.add_argument('--cls-attn-layers',default='3,4')
p.add_argument('--pseudo-paths',   default='Layer_3_attn,Layer_4_attn',
               help='Paths used for K-means clustering (mask computation)')
p.add_argument('--locality-pseudo',default='Layer_3_attn,Layer_4_attn',
               help='Paths used for pseudo-GT affinity (locality term)')
p.add_argument('--n-rounds',       type=int,   default=5)
p.add_argument('--candidates',     default=None,
               help='Comma-separated discrete weight candidates')
p.add_argument('--anneal',         default=None,
               help='Annealing schedule e.g. "0.2:0.7,0.8:0.4,1.0:0.0"')
p.add_argument('--svd-s',          type=int,   default=0)
p.add_argument('--order-mode',     default='gain_desc')
p.add_argument('--out-dir',        default='path_analysis_results')
p.add_argument('--seed',           type=int,   default=42)
args = p.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)

PSEUDO_KEYS    = args.pseudo_paths.split(',')
LOC_PSEUDO     = args.locality_pseudo.split(',')
ATTN_LAYERS    = [int(x) for x in args.cls_attn_layers.split(',')]
LOC_WEIGHT     = 1.0 - args.align_weight
ALIGN_WEIGHT   = args.align_weight
TEMP           = args.entropy_temp

if args.candidates:
    CANDS = [float(c) for c in args.candidates.split(',')]
else:
    CANDS = CANDIDATES   # default from existing module

print(f'path_greedy_mask_im — {args.model}')
print(f'  mask: K-means k={args.n_clusters} on {PSEUDO_KEYS}, '
      f'CLS-attn from blocks {ATTN_LAYERS}')
print(f'  objective: {LOC_WEIGHT}*locality + {ALIGN_WEIGHT}*mask_IM  (temp={TEMP})')
print(f'  n_rounds={args.n_rounds}  candidates={CANDS}')

# ── model & data ──────────────────────────────────────────────────────────────
cfg  = MODELS[args.model]
root = pa.IMAGENET_S_ROOTS[args.dataset_size]
crop, patch = cfg['crop'], cfg['patch']

model, _, _ = open_clip.create_model_and_transforms(
    cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
model.eval().to(DEVICE)
model.requires_grad_(False)
visual    = model.visual
visual.attn_type = 'maskedclip'
tokenizer = open_clip.get_tokenizer(cfg['model_type'])

wnids, classes_withbg = pa.build_classes(root, include_background=True)
classes_nobg = classes_withbg[1:]
imgs, masks_clip, _, _ = pa.load_data(root, wnids, args.n_images, crop, patch,
                                       include_background=False)
N      = len(imgs)
grid   = crop // patch
N_patch = grid * grid
print(f'  {N} images  grid={grid}×{grid}  n_classes={len(classes_nobg)}')

# ── text prototypes ───────────────────────────────────────────────────────────
print('  Building text prototypes...')
with torch.no_grad():
    feats = []
    for cls in classes_nobg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
        feats.append(F.normalize(model.encode_text(toks).float().mean(0), dim=-1))
tf_nobg = torch.stack(feats).to(DEVICE)   # (n_cls, D_emb)

# ── CLS→patch attention hook ──────────────────────────────────────────────────
cls_attn_store = {li: [] for li in ATTN_LAYERS}

def make_cls_hook(layer_idx):
    def hook(module, inp, output):
        x = inp[0].detach().float()
        L, B, D = x.shape
        nh = module.num_heads; hd = D // nh
        q, k, _ = F.linear(x, module.in_proj_weight.float(),
                            module.in_proj_bias.float()).chunk(3, dim=-1)
        q = q.contiguous().view(L, B*nh, hd).transpose(0, 1)
        k = k.contiguous().view(L, B*nh, hd).transpose(0, 1)
        attn = F.softmax(torch.bmm(q, k.transpose(1,2)) * (hd**-0.5), dim=-1)
        attn = attn.view(B, nh, L, L).mean(1)     # (B, L, L)
        cls_attn_store[layer_idx].append(attn[:, 0, 1:].cpu())   # (B, N_patch)
    return hook

handles = [visual.transformer.resblocks[li].attn.register_forward_hook(make_cls_hook(li))
           for li in ATTN_LAYERS]

# ── capture all path features ─────────────────────────────────────────────────
print('  Capturing vision paths...')
path_keys = pa.vis_keys(len(visual.transformer.resblocks))
vis_cap   = pa.VisCapture()
visual.weight_policy = vis_cap
all_patch = {k: [] for k in path_keys}

with torch.no_grad():
    for b0 in range(0, N, pa.BATCH):
        b1 = min(b0 + pa.BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        for k in path_keys:
            all_patch[k].append(vis_cap.paths[k][1:].float().cpu())

for h in handles:
    h.remove()

gpu_paths = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in path_keys}
_, _, D_int = gpu_paths[path_keys[0]].shape

# combined CLS attn map: average over specified layers
cls_attn_map = np.stack(
    [torch.cat(cls_attn_store[li], dim=0).numpy() for li in ATTN_LAYERS], axis=0
).mean(0)   # (N, N_patch)

# ── embed utility ─────────────────────────────────────────────────────────────
last_blk   = visual.transformer.resblocks[-1]
attn_layer = last_blk.attn
num_heads  = attn_layer.num_heads
embed_dim  = D_int   # D_int is the internal dim before proj

# Pre-build identity attention weights (constant for MaskCLIP)
_L  = N_patch
_asc = torch.full((_L, _L), float('-inf'), device=DEVICE, dtype=torch.float16)
_asc.fill_diagonal_(0.0)
_aw  = F.softmax(_asc, dim=-1)   # (N_patch, N_patch) — eye matrix

@torch.no_grad()
def embed_from_cumsum(cumsum_fp32):
    """cumsum_fp32: (N_patch, N, D_int) → (N, N_patch, D_emb)"""
    s     = cumsum_fp32.half()
    cls_z = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    s_lnd = torch.cat([cls_z, s], dim=0)     # (N_patch+1, N, D_int)
    x     = last_blk.ln_1(s_lnd)
    _, B, D = x.shape
    hd    = D // num_heads
    _, _, v = F.linear(x, attn_layer.in_proj_weight,
                        attn_layer.in_proj_bias).chunk(3, dim=-1)
    v   = v.contiguous().view(-1, B * num_heads, hd).transpose(0, 1)
    v_p = v[:, 1:, :]                        # (B*H, N_patch, hd)
    # MaskCLIP: each patch attends only to itself → bmm with eye
    aw_exp = _aw.unsqueeze(0).expand(B * num_heads, -1, -1)
    out    = torch.bmm(aw_exp.float(), v_p.float())
    out    = out.half().transpose(0, 1).contiguous().view(-1, B, D)
    out    = attn_layer.out_proj(out).permute(1, 0, 2)   # (B, N_patch, D)
    out    = visual.ln_post(out.float()) @ visual.proj.float()
    return F.normalize(out, dim=-1)           # (N, N_patch, D_emb)

# ── compute foreground masks (fixed from baseline) ────────────────────────────
print('  Computing foreground masks from L3+L4 CLS-attn + K-means...')
with torch.no_grad():
    pseudo_sum = sum(gpu_paths[k] for k in PSEUDO_KEYS)
    e_pseudo   = embed_from_cumsum(pseudo_sum)     # (N, N_patch, D_emb)

pseudo_np = e_pseudo.cpu().float().numpy()         # (N, N_patch, D_emb)

fg_masks = []    # list of N bool arrays (N_patch,)
for i in range(N):
    km     = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
    labels = km.fit_predict(pseudo_np[i])          # (N_patch,)
    attn_i = cls_attn_map[i]                       # (N_patch,)
    overlap = np.array([attn_i[labels == c].mean() if (labels==c).any() else 0.0
                        for c in range(args.n_clusters)])
    fg_c   = int(np.argmax(overlap))
    fg_masks.append(labels == fg_c)               # bool (N_patch,)

fg_sizes = [m.sum() for m in fg_masks]
print(f'  Foreground mask: mean={np.mean(fg_sizes):.1f} patches/img  '
      f'min={min(fg_sizes)}  max={max(fg_sizes)}')

# ── pseudo-GT affinity for locality term ──────────────────────────────────────
print('  Building pseudo-GT affinity for locality...')
with torch.no_grad():
    loc_sum = sum(gpu_paths[k] for k in LOC_PSEUDO)
    if args.svd_s > 0:
        loc_sum = svd_debias(loc_sum, s=args.svd_s)
    e_ref    = embed_from_cumsum(loc_sum)          # (N, N_patch, D_emb)
    A_pseudo = torch.bmm(e_ref, e_ref.transpose(1, 2))   # (N, N_patch, N_patch)
    eye_mask = (~torch.eye(N_patch, dtype=torch.bool, device=DEVICE)
                .unsqueeze(0).expand(N, -1, -1))

base_sum = sum(gpu_paths[k].float() for k in path_keys)

# ── evaluate function ─────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(cumsum_fp32, w_dict=None):
    e_w = embed_from_cumsum(cumsum_fp32)           # (N, N_patch, D_emb)

    # locality
    A_w        = torch.bmm(e_w, e_w.transpose(1, 2))
    locality   = -((A_w - A_pseudo)**2)[eye_mask].mean().item()

    # mask_IM: text MI restricted to foreground mask patches
    eps = 1e-8
    mask_scores = []
    for i, mask in enumerate(fg_masks):
        if not mask.any():
            continue
        e_fg   = e_w[i][torch.from_numpy(mask).to(DEVICE)]  # (n_fg, D_emb)
        logits = e_fg @ tf_nobg.T                            # (n_fg, n_cls)
        probs  = F.softmax(logits * TEMP, dim=-1)            # (n_fg, n_cls)
        mean_p = probs.mean(0)                               # (n_cls,)
        global_H = -(mean_p * (mean_p + eps).log()).sum()
        patch_H  = -(probs * (probs + eps).log()).sum(dim=-1).mean()
        mask_scores.append((global_H - patch_H).item())
    mask_im = float(np.mean(mask_scores)) if mask_scores else 0.0

    # supervised alignment (reference only)
    e_cpu = e_w.cpu().float()
    c, t  = pa.pixel_acc(e_cpu @ torch.from_numpy(
                (tf_nobg.cpu().float().numpy()).T), masks_clip)
    real_align = c / t if t > 0 else 0.0

    return locality, mask_im, real_align

# ── baseline ──────────────────────────────────────────────────────────────────
print('\n  Computing baseline (uniform weights)...')
t0 = time.time()
w_uni = {k: 1.0 for k in path_keys}
v_uni = evaluate(base_sum)
t_eval = time.time() - t0
base_score = LOC_WEIGHT * v_uni[0] + ALIGN_WEIGHT * v_uni[1]

print(f'  locality={v_uni[0]:.5f}  mask_IM={v_uni[1]:.5f}  '
      f'composite={base_score:.5f}  real_align={v_uni[2]:.4f}')
print(f'  time/eval={t_eval:.3f}s  '
      f'→ ~{len(CANDS)*len(path_keys)*args.n_rounds*t_eval:.0f}s estimated\n')

# ── single-path gain ordering ─────────────────────────────────────────────────
def score_v(v):
    return LOC_WEIGHT * v[0] + ALIGN_WEIGHT * v[1]

print('  Computing single-path gains for ordering...')
single_gain = {}
for k in path_keys:
    best_s = base_score
    for c in CANDS:
        if abs(c - 1.0) < 1e-9:
            continue
        cs_test = base_sum.clone()
        if abs(c) > 1e-9:
            cs_test -= (1.0 - c) * gpu_paths[k].float()
        else:
            cs_test -= gpu_paths[k].float()
        s = score_v(evaluate(cs_test))
        if s > best_s:
            best_s = s
    single_gain[k] = best_s - base_score

order = sorted(path_keys, key=lambda k: -abs(single_gain[k]))
print(f'  Top-5: {order[:5]}')

# ── greedy autoregressive ─────────────────────────────────────────────────────
w    = {k: 1.0 for k in path_keys}
history = []
t_start = time.time()

for rnd in range(args.n_rounds):
    # annealing
    frac  = (rnd + 1) / args.n_rounds
    cands = anneal_candidates(frac, CANDS, args.anneal) if args.anneal else CANDS

    changed = False
    for k in order:
        best_val, best_s = w[k], -1e9
        for c in cands:
            w[k] = c
            cs   = base_sum.clone()
            for kk in path_keys:
                if abs(w[kk] - 1.0) > 1e-9:
                    cs -= (1.0 - w[kk]) * gpu_paths[kk].float()
            s = score_v(evaluate(cs))
            if s > best_s:
                best_s, best_val = s, c
        if abs(best_val - w[k]) > 1e-9:
            changed = True
        w[k] = best_val

    # final eval
    cs_final = base_sum.clone()
    for kk in path_keys:
        if abs(w[kk] - 1.0) > 1e-9:
            cs_final -= (1.0 - w[kk]) * gpu_paths[kk].float()
    v_final = evaluate(cs_final)
    s_final = score_v(v_final)
    elapsed = time.time() - t_start

    print(f'Round {rnd+1}  (composite={s_final:.5f}, Δ={s_final-base_score:+.5f}, '
          f'elapsed={elapsed:.0f}s, changed={changed})')
    print(f'  locality={v_final[0]:.5f}  mask_IM={v_final[1]:.5f}  '
          f'real_align={v_final[2]:.4f}')
    history.append({'round': rnd+1, 'weights': dict(w),
                    'composite': s_final, 'locality': v_final[0],
                    'mask_im': v_final[1], 'real_align': v_final[2]})
    if not changed:
        print('  → converged')
        break

# ── report ────────────────────────────────────────────────────────────────────
print(f'\n{"="*65}')
print(f'FINAL  composite={s_final:.5f}  (baseline={base_score:.5f}, Δ={s_final-base_score:+.5f})')
print(f'       locality={v_final[0]:.5f}  mask_IM={v_final[1]:.5f}  '
      f'real_align={v_final[2]:.4f}')

attn_idx = [i for i, k in enumerate(path_keys) if '_attn' in k]
ffn_idx  = [i for i, k in enumerate(path_keys) if '_ffn'  in k]
w_arr    = np.array([w[k] for k in path_keys])
print(f'\n--- Final path weights ---')
print(f"  conv : {w['conv']:.3f}")
print(f"  attn : {[round(w.get(f'Layer_{i}_attn',1.0),2) for i in range(11)]}")
print(f"  ffn  : {[round(w.get(f'Layer_{i}_ffn', 1.0),2) for i in range(11)]}")
print(f"  mean={w_arr.mean():.3f}  std={w_arr.std():.3f}  "
      f"low(<0.1)={int((w_arr<0.1).sum())}  high(>0.9)={int((w_arr>0.9).sum())}")

# ── save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(
    args.out_dir,
    f'path_greedy_mask_im_{args.model}_k{args.n_clusters}'
    f'_L{"".join(args.cls_attn_layers.split(","))}'
    f'_r{args.n_rounds}_imagenet_s{args.dataset_size}.json')
os.makedirs(args.out_dir, exist_ok=True)
result = {
    'method': 'greedy_mask_im',
    'model': args.model, 'dataset_size': args.dataset_size,
    'n_images': N, 'n_rounds': args.n_rounds,
    'n_clusters': args.n_clusters,
    'cls_attn_layers': ATTN_LAYERS,
    'loc_weight': LOC_WEIGHT, 'align_weight': ALIGN_WEIGHT,
    'entropy_temp': TEMP,
    'baseline_composite': float(base_score),
    'baseline_locality': float(v_uni[0]),
    'baseline_mask_im': float(v_uni[1]),
    'final_composite': float(s_final),
    'final_locality': float(v_final[0]),
    'final_mask_im': float(v_final[1]),
    'final_real_align': float(v_final[2]),
    'best_weights': {k: round(float(v), 4) for k, v in w.items()},
    'path_keys': path_keys,
    'history': history,
}
with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)
print(f'\nSaved → {out_path}')
