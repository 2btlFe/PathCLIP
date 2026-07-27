#!/usr/bin/env python3
"""
visualize_cluster_cls_text.py

For each image:
  1. K-means on L3+L4 attn patch features  → cluster map
  2. CLS token embedding (same paths)       → find which cluster is most similar to CLS
  3. Per-cluster text alignment             → top-3 predicted class names

Layout per image:
  [Original] | [Cluster map (★ = most CLS-similar)]
  + text legend: each cluster color → top-3 class names + cos-sim to CLS

Usage:
  CUDA_VISIBLE_DEVICES=0 python visualize_cluster_cls_text.py --n-vis 6 --n-clusters 5
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.cluster import KMeans

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_greedy_autoregressive_weights_unsup import MODELS

DEVICE = 'cuda'

p = argparse.ArgumentParser()
p.add_argument('--model',        default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset-size', type=int,   default=300)
p.add_argument('--n-images',     type=int,   default=50)
p.add_argument('--n-vis',        type=int,   default=6)
p.add_argument('--n-clusters',   type=int,   default=5)
p.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn')
p.add_argument('--top-k-text',   type=int,   default=3)
p.add_argument('--seed',         type=int,   default=42)
p.add_argument('--out-dir',      default='path_analysis_results/locality_vis')
args = p.parse_args()

np.random.seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)
PSEUDO_KEYS = args.pseudo_paths.split(',')

# ── model & data ──────────────────────────────────────────────────────────────
cfg  = MODELS[args.model]
root = pa.IMAGENET_S_ROOTS[args.dataset_size]
crop, patch = cfg['crop'], cfg['patch']

print(f'Loading {args.model}...')
model, _, _ = open_clip.create_model_and_transforms(
    cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
model.eval().to(DEVICE)
model.requires_grad_(False)
visual   = model.visual
visual.attn_type = 'maskedclip'
tokenizer = open_clip.get_tokenizer(cfg['model_type'])

wnids, classes_withbg = pa.build_classes(root, include_background=True)
classes_nobg = classes_withbg[1:]
imgs, _, _, _ = pa.load_data(root, wnids, args.n_images, crop, patch,
                              include_background=False)
N    = len(imgs)
grid = crop // patch
print(f'  {N} images, grid {grid}×{grid}, {len(classes_nobg)} classes')

# ── text prototypes ───────────────────────────────────────────────────────────
print('  Building text prototypes...')
with torch.no_grad():
    feats = []
    for cls in classes_nobg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
tf_nobg = torch.stack(feats).to(DEVICE)   # (n_cls, D_emb)

# ── capture paths (patch + CLS) ───────────────────────────────────────────────
path_keys = pa.vis_keys(len(visual.transformer.resblocks))
capture   = pa.VisCapture()
visual.weight_policy = capture
all_patch = {k: [] for k in path_keys}
all_cls   = {k: [] for k in path_keys}

with torch.no_grad():
    for b0 in range(0, N, pa.BATCH):
        b1 = min(b0 + pa.BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        for k in path_keys:
            all_patch[k].append(capture.paths[k][1:].float().cpu())   # patch tokens
            all_cls[k].append(capture.paths[k][0:1].float().cpu())    # CLS token

gpu_patch = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in path_keys}
gpu_cls   = {k: torch.cat(all_cls[k],   dim=1).to(DEVICE) for k in path_keys}
N_patch, _, D_int = gpu_patch[path_keys[0]].shape

# ── helper: embed patches (no grad needed) ────────────────────────────────────
def embed_patches(path_sum_patch):
    """path_sum_patch: (N_patch, N, D_int) → (N, N_patch, D_emb)"""
    s   = path_sum_patch.half()
    cls = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    s_lnd = torch.cat([cls, s], dim=0)
    last_blk   = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    x = last_blk.ln_1(s_lnd)
    num_heads  = attn_layer.num_heads
    _, bsz, embed_dim = x.size()
    head_dim   = embed_dim // num_heads
    _, _, v    = F.linear(x, attn_layer.in_proj_weight,
                           attn_layer.in_proj_bias).chunk(3, dim=-1)
    v   = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v_p = v[:, 1:, :]
    L   = v_p.shape[1]
    asc = torch.full((L, L), float('-inf'), dtype=v_p.dtype, device=DEVICE)
    asc.fill_diagonal_(0.0)
    aw  = F.softmax(asc.unsqueeze(0).expand(bsz * num_heads, -1, -1), dim=-1)
    out = torch.bmm(aw, v_p).transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
    out = attn_layer.out_proj(out).permute(1, 0, 2)
    out = visual.ln_post(out.float()) @ visual.proj.float()
    return F.normalize(out, dim=-1)   # (N, N_patch, D_emb)

def embed_cls(cls_path_sum):
    """cls_path_sum: (1, N, D_int) → (N, D_emb)"""
    last_blk   = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    x = last_blk.ln_1(cls_path_sum.half())
    _, _, v    = F.linear(x, attn_layer.in_proj_weight,
                           attn_layer.in_proj_bias).chunk(3, dim=-1)
    out = attn_layer.out_proj(v).permute(1, 0, 2)    # (N, 1, D_int)
    out = visual.ln_post(out.float()) @ visual.proj.float()
    return F.normalize(out.squeeze(1), dim=-1)        # (N, D_emb)

# ── compute features ──────────────────────────────────────────────────────────
with torch.no_grad():
    pseudo_patch = sum(gpu_patch[k] for k in PSEUDO_KEYS)
    pseudo_cls   = sum(gpu_cls[k]   for k in PSEUDO_KEYS)
    e_patch = embed_patches(pseudo_patch)   # (N, N_patch, D_emb)
    e_cls   = embed_cls(pseudo_cls)         # (N, D_emb)

feat_patch = e_patch.cpu().float().numpy()
feat_cls   = e_cls.cpu().float().numpy()

# ── unnormalize images ────────────────────────────────────────────────────────
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275,  0.40821073]).view(3, 1, 1)
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
raw_imgs  = [(((img * CLIP_STD + CLIP_MEAN).clamp(0,1)
               .permute(1,2,0).numpy() * 255).astype(np.uint8)) for img in imgs]

# ── colors ────────────────────────────────────────────────────────────────────
PALETTE = np.array([
    [0.92, 0.20, 0.20],
    [0.20, 0.68, 0.28],
    [0.20, 0.42, 0.93],
    [0.95, 0.73, 0.06],
    [0.72, 0.25, 0.90],
    [0.08, 0.82, 0.82],
    [0.95, 0.52, 0.08],
    [0.90, 0.42, 0.72],
])

# ── per-image analysis ────────────────────────────────────────────────────────
vis_idx = np.random.choice(N, min(args.n_vis, N), replace=False)

fig_h = args.n_vis * 3.2
fig   = plt.figure(figsize=(14, fig_h))
gs    = GridSpec(args.n_vis, 3, figure=fig,
                 width_ratios=[1, 1, 2], hspace=0.5, wspace=0.3)

for row, idx in enumerate(vis_idx):
    f  = feat_patch[idx]      # (N_patch, D_emb)
    fc = feat_cls[idx]        # (D_emb,)

    # ── k-means ──────────────────────────────────────────────────────────────
    km     = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
    labels = km.fit_predict(f)                         # (N_patch,)
    centers = km.cluster_centers_                       # (K, D_emb)
    # L2-normalize centers for cosine sim
    centers_norm = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)

    # ── CLS similarity ────────────────────────────────────────────────────────
    cls_sim  = centers_norm @ fc                        # (K,)
    cls_best = int(np.argmax(cls_sim))                 # most CLS-like cluster

    # ── text alignment per cluster ────────────────────────────────────────────
    # average patch embeddings in each cluster → cosine sim with text
    cluster_text = []
    for c in range(args.n_clusters):
        mask = labels == c
        if mask.sum() == 0:
            cluster_text.append([('—', 0.0)])
            continue
        avg_emb = f[mask].mean(axis=0)
        avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
        sims    = (tf_nobg.cpu().float().numpy() @ avg_emb)  # (n_cls,)
        top_idx = np.argsort(sims)[::-1][:args.top_k_text]
        cluster_text.append([(classes_nobg[i], float(sims[i])) for i in top_idx])

    # ── cluster map ──────────────────────────────────────────────────────────
    rgb = np.zeros((N_patch, 3))
    for c in range(args.n_clusters):
        rgb[labels == c] = PALETTE[c % len(PALETTE)]
    cluster_img = rgb.reshape(grid, grid, 3)

    # ── plot original ─────────────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[row, 0])
    ax0.imshow(raw_imgs[idx])
    ax0.axis('off')
    if row == 0:
        ax0.set_title('Original', fontsize=9, fontweight='bold')

    # ── plot cluster map ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[row, 1])
    ax1.imshow(cluster_img)
    ax1.axis('off')
    if row == 0:
        ax1.set_title(f'K-means (k={args.n_clusters})\n★ = most CLS-similar',
                      fontsize=9, fontweight='bold')

    # Overlay ★ on the CLS-best cluster's centroid patch
    best_patches = np.where(labels == cls_best)[0]
    if len(best_patches):
        cy = int(best_patches[len(best_patches)//2] // grid)
        cx = int(best_patches[len(best_patches)//2] %  grid)
        ax1.text(cx, cy, '★', ha='center', va='center',
                 fontsize=10, color='white',
                 fontweight='bold', zorder=5)

    # ── text legend ───────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[row, 2])
    ax2.axis('off')
    if row == 0:
        ax2.set_title('Cluster → top text alignment + CLS sim',
                      fontsize=9, fontweight='bold')

    lines = []
    for c in range(args.n_clusters):
        color   = PALETTE[c % len(PALETTE)]
        star    = ' ★CLS' if c == cls_best else ''
        names   = ', '.join(f'{nm} ({sc:.2f})' for nm, sc in cluster_text[c])
        cls_s   = f'{cls_sim[c]:+.3f}'
        lines.append((color, f'C{c}{star}  cls_sim={cls_s}', names))

    y = 0.95
    for color, header, names in lines:
        ax2.add_patch(mpatches.Rectangle((0, y-0.10), 0.04, 0.09,
                                          color=color, transform=ax2.transAxes,
                                          clip_on=False))
        ax2.text(0.07, y-0.02, header, transform=ax2.transAxes,
                 fontsize=7.5, fontweight='bold', va='top')
        ax2.text(0.07, y-0.09, names,  transform=ax2.transAxes,
                 fontsize=6.5, va='top', color='#333333')
        y -= 0.20

plt.suptitle(
    f'{args.model} / ImageNet-S{args.dataset_size}  —  '
    f'pseudo-GT: {"+".join(PSEUDO_KEYS)}  |  '
    f'k-means k={args.n_clusters}  |  top-{args.top_k_text} text alignment',
    fontsize=9, y=1.005)

out_path = os.path.join(
    args.out_dir,
    f'cluster_cls_text_{args.model}_k{args.n_clusters}_n{len(vis_idx)}.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'\nSaved → {out_path}')
