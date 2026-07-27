#!/usr/bin/env python3
"""
visualize_pseudogt_clustering.py

K-means vs DBSCAN on pseudo-GT (L3+L4 attn) representations,
with and without SVD debiasing.

Columns per image:
  Original | no-SVD k-means | no-SVD DBSCAN | +SVD k-means | +SVD DBSCAN

Usage:
  CUDA_VISIBLE_DEVICES=0 python visualize_pseudogt_clustering.py \
      --n-vis 8 --n-clusters 5 --dbscan-eps 0.4 --dbscan-min 3
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans, DBSCAN

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_greedy_autoregressive_weights_unsup import MODELS, svd_debias

DEVICE = 'cuda'

p = argparse.ArgumentParser()
p.add_argument('--model',         default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset-size',  type=int,   default=300)
p.add_argument('--n-images',      type=int,   default=50)
p.add_argument('--n-vis',         type=int,   default=8)
p.add_argument('--n-clusters',    type=int,   default=5)
p.add_argument('--dbscan-eps',    type=float, default=0.4,
               help='DBSCAN eps in cosine distance (1 - cos_sim)')
p.add_argument('--dbscan-min',    type=int,   default=3,
               help='DBSCAN min_samples')
p.add_argument('--svd-s',         type=int,   default=3)
p.add_argument('--pseudo-paths',  default='Layer_3_attn,Layer_4_attn')
p.add_argument('--seed',          type=int,   default=42)
p.add_argument('--out-dir',       default='path_analysis_results/locality_vis')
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
visual = model.visual
visual.attn_type = 'maskedclip'

wnids, _ = pa.build_classes(root, include_background=True)
imgs, _, _, _ = pa.load_data(root, wnids, args.n_images, crop, patch,
                              include_background=False)
N    = len(imgs)
grid = crop // patch
print(f'  {N} images, patch grid {grid}×{grid}')

# ── capture paths ─────────────────────────────────────────────────────────────
path_keys = pa.vis_keys(len(visual.transformer.resblocks))
capture   = pa.VisCapture()
visual.weight_policy = capture
all_paths = {k: [] for k in path_keys}

with torch.no_grad():
    for b0 in range(0, N, pa.BATCH):
        b1 = min(b0 + pa.BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        for k in path_keys:
            all_paths[k].append(capture.paths[k][1:].float().cpu())

gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
N_patch, _, D_int = gpu_paths[path_keys[0]].shape

def to_full(cumsum):
    s   = cumsum.half()
    cls = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    return torch.cat([cls, s], dim=0)

def embed_maskclip_nograd(s_lnd):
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

# ── compute features ──────────────────────────────────────────────────────────
with torch.no_grad():
    pseudo_sum    = sum(gpu_paths[k] for k in PSEUDO_KEYS)
    e_nosvd       = embed_maskclip_nograd(to_full(pseudo_sum))
    pseudo_debias = svd_debias(pseudo_sum, s=args.svd_s)
    e_svd         = embed_maskclip_nograd(to_full(pseudo_debias))

feat_nosvd = e_nosvd.cpu().float().numpy()   # (N, N_patch, D_emb)
feat_svd   = e_svd.cpu().float().numpy()

# ── unnormalize images ────────────────────────────────────────────────────────
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275,  0.40821073]).view(3, 1, 1)
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
raw_imgs  = []
for img_t in imgs:
    disp = (img_t * CLIP_STD + CLIP_MEAN).clamp(0, 1)
    raw_imgs.append((disp.permute(1, 2, 0).numpy() * 255).astype(np.uint8))

# ── clustering utilities ──────────────────────────────────────────────────────
COLORS = np.array([
    [0.92, 0.20, 0.20],  # red
    [0.20, 0.68, 0.28],  # green
    [0.20, 0.42, 0.93],  # blue
    [0.95, 0.73, 0.06],  # yellow
    [0.72, 0.25, 0.90],  # purple
    [0.08, 0.82, 0.82],  # cyan
    [0.95, 0.52, 0.08],  # orange
    [0.90, 0.42, 0.72],  # pink
    [0.50, 0.50, 0.50],  # gray
])
NOISE_COLOR = np.array([0.15, 0.15, 0.15])   # dark for DBSCAN noise

def kmeans_rgb(feats_np, k):
    """feats_np: (N_patch, D) → (grid, grid, 3)"""
    km     = KMeans(n_clusters=k, n_init=10, random_state=0)
    labels = km.fit_predict(feats_np)
    rgb    = np.zeros((N_patch, 3))
    for c in range(k):
        rgb[labels == c] = COLORS[c % len(COLORS)]
    return rgb.reshape(grid, grid, 3)

def dbscan_rgb(feats_np, eps, min_samples):
    """feats_np: (N_patch, D) L2-normalized → (grid, grid, 3), n_clusters"""
    db     = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine', n_jobs=1)
    labels = db.fit_predict(feats_np)
    unique = [l for l in np.unique(labels) if l >= 0]
    n_cls  = len(unique)
    rgb    = np.zeros((N_patch, 3))
    for c, lbl in enumerate(unique):
        rgb[labels == lbl] = COLORS[c % len(COLORS)]
    rgb[labels == -1] = NOISE_COLOR   # noise patches
    n_noise = int((labels == -1).sum())
    return rgb.reshape(grid, grid, 3), n_cls, n_noise

# ── pick images to visualize ──────────────────────────────────────────────────
vis_idx = np.random.choice(N, min(args.n_vis, N), replace=False)
n_rows  = len(vis_idx)
# cols: orig | nosvd_km | nosvd_db | svd_km | svd_db
n_cols  = 5
col_w   = 2.2

fig, axes = plt.subplots(n_rows, n_cols,
                          figsize=(n_cols * col_w, n_rows * col_w))
if n_rows == 1:
    axes = axes[np.newaxis, :]

col_titles = [
    'Original',
    f'{"+".join(PSEUDO_KEYS)}\nk-means (k={args.n_clusters})',
    f'{"+".join(PSEUDO_KEYS)}\nDBSCAN (ε={args.dbscan_eps})',
    f'+SVD-s{args.svd_s}\nk-means (k={args.n_clusters})',
    f'+SVD-s{args.svd_s}\nDBSCAN (ε={args.dbscan_eps})',
]

for row, idx in enumerate(vis_idx):
    f_no  = feat_nosvd[idx]   # (N_patch, D)
    f_sv  = feat_svd[idx]

    # col 0: original
    axes[row, 0].imshow(raw_imgs[idx])

    # col 1: no-SVD k-means
    axes[row, 1].imshow(kmeans_rgb(f_no, args.n_clusters))

    # col 2: no-SVD DBSCAN
    db_rgb, n_cls, n_noise = dbscan_rgb(f_no, args.dbscan_eps, args.dbscan_min)
    axes[row, 2].imshow(db_rgb)
    axes[row, 2].set_xlabel(f'cls={n_cls} noise={n_noise}',
                             fontsize=7, labelpad=2)

    # col 3: SVD k-means
    axes[row, 3].imshow(kmeans_rgb(f_sv, args.n_clusters))

    # col 4: SVD DBSCAN
    db_rgb_s, n_cls_s, n_noise_s = dbscan_rgb(f_sv, args.dbscan_eps, args.dbscan_min)
    axes[row, 4].imshow(db_rgb_s)
    axes[row, 4].set_xlabel(f'cls={n_cls_s} noise={n_noise_s}',
                              fontsize=7, labelpad=2)

    for c in range(n_cols):
        axes[row, c].set_xticks([])
        axes[row, c].set_yticks([])

for c, title in enumerate(col_titles):
    axes[0, c].set_title(title, fontsize=8)

plt.suptitle(
    f'{args.model} / ImageNet-S{args.dataset_size}  —  '
    f'pseudo-GT: {"+".join(PSEUDO_KEYS)}  (grid {grid}×{grid})',
    fontsize=9, y=1.01)

# legend for DBSCAN noise
noise_patch = mpatches.Patch(color=NOISE_COLOR, label='DBSCAN noise')
fig.legend(handles=[noise_patch], loc='lower right', fontsize=8, framealpha=0.8)

plt.tight_layout()
out_path = os.path.join(
    args.out_dir,
    f'pseudogt_cluster_{args.model}'
    f'_k{args.n_clusters}_eps{args.dbscan_eps}_svd{args.svd_s}'
    f'_n{n_rows}.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'\nSaved → {out_path}')
