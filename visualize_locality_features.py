#!/usr/bin/env python3
"""
visualize_locality_features.py

Visualize patch features from unsup_locality surrogate:
  (1) Sum attention paths → SVD debias → embed_maskclip → per-patch embeddings
  (2) PCA: first 3 PCs → RGB map
  (3) k-means: cluster patches → colored segmentation mask

Comparisons shown side-by-side:
  [original image] | [pseudo-GT: L3+L4 attn, no SVD] | [all attn, SVD-s3] | [kmeans]

Usage:
  CUDA_VISIBLE_DEVICES=0 python visualize_locality_features.py \
      --model vitb16 --n-vis 6 --n-clusters 5
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_greedy_autoregressive_weights_unsup import MODELS, svd_debias

DEVICE = 'cuda'

p = argparse.ArgumentParser()
p.add_argument('--model',       default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset-size', type=int, default=300)
p.add_argument('--n-images',     type=int, default=30)   # pool to pick samples from
p.add_argument('--n-vis',        type=int, default=6)    # images to visualize
p.add_argument('--n-clusters',   type=int, default=5)
p.add_argument('--svd-s',        type=int, default=3)
p.add_argument('--seed',         type=int, default=0)
p.add_argument('--out-dir',      default='path_analysis_results/locality_vis')
args = p.parse_args()

np.random.seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

# ── load model ────────────────────────────────────────────────────────────────
cfg   = MODELS[args.model]
root  = pa.IMAGENET_S_ROOTS[args.dataset_size]
crop, patch = cfg['crop'], cfg['patch']

print(f'Loading {args.model}...')
model, _, preprocess = open_clip.create_model_and_transforms(
    cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
model.eval().to(DEVICE)
model.requires_grad_(False)
visual = model.visual
visual.attn_type = 'maskedclip'

# ── load images ───────────────────────────────────────────────────────────────
wnids, _ = pa.build_classes(root, include_background=True)
imgs, _, _, _ = pa.load_data(root, wnids, args.n_images, crop, patch,
                             include_background=False)
N = len(imgs)
print(f'  {N} images loaded, will visualize {args.n_vis}')

# ── capture path deltas ───────────────────────────────────────────────────────
n_vis_all = len(visual.transformer.resblocks)
path_keys = pa.vis_keys(n_vis_all)
attn_keys = [k for k in path_keys if '_attn' in k]

capture = pa.VisCapture()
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
grid = int(N_patch ** 0.5)   # 14 for ViT-B/16

def to_full(cumsum):
    s   = cumsum.half()
    cls = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    return torch.cat([cls, s], dim=0)

def embed_maskclip_nograd(visual, s_lnd):
    """Differentiable-safe embed (matches embed_maskclip but without @no_grad)."""
    last_blk   = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    x = last_blk.ln_1(s_lnd)
    num_heads  = attn_layer.num_heads
    _, bsz, embed_dim = x.size()
    head_dim   = embed_dim // num_heads
    q, k, v    = F.linear(x, attn_layer.in_proj_weight,
                           attn_layer.in_proj_bias).chunk(3, dim=-1)
    v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v_p = v[:, 1:, :]
    L   = v_p.shape[1]
    asc = torch.full((L, L), float('-inf'), dtype=v_p.dtype, device=DEVICE)
    asc.fill_diagonal_(0.0)
    asc = asc.unsqueeze(0).expand(bsz * num_heads, -1, -1)
    aw  = F.softmax(asc, dim=-1)
    out = torch.bmm(aw, v_p)
    out = out.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
    out = attn_layer.out_proj(out)
    out = out.permute(1, 0, 2)
    out = visual.ln_post(out.float())
    out = out @ visual.proj.float()
    return F.normalize(out, dim=-1)

# ── compute feature sets ──────────────────────────────────────────────────────
with torch.no_grad():
    # (A) pseudo-GT: Layer_3 + Layer_4 attn only, no SVD
    pseudo_sum = gpu_paths['Layer_3_attn'] + gpu_paths['Layer_4_attn']
    e_pseudo   = embed_maskclip_nograd(visual, to_full(pseudo_sum))
    # (B) pseudo-GT: Layer_3 + Layer_4 attn + SVD debiasing
    pseudo_debias = svd_debias(pseudo_sum, s=args.svd_s)
    e_pseudo_svd  = embed_maskclip_nograd(visual, to_full(pseudo_debias))
    # (C) all attn paths, with SVD debiasing s=3
    attn_sum    = sum(gpu_paths[k] for k in attn_keys)
    attn_debias = svd_debias(attn_sum, s=args.svd_s)
    e_attn_svd  = embed_maskclip_nograd(visual, to_full(attn_debias))
    # (D) uniform (all paths)
    all_sum    = sum(gpu_paths[k].float() for k in path_keys)
    e_uniform  = embed_maskclip_nograd(visual, to_full(all_sum.half()))

# feats: (N, N_patch, D_emb) → numpy
feat_pseudo      = e_pseudo.cpu().float().numpy()
feat_pseudo_svd  = e_pseudo_svd.cpu().float().numpy()
feat_attn        = e_attn_svd.cpu().float().numpy()
feat_uniform     = e_uniform.cpu().float().numpy()

# ── unnormalize imgs tensors for display (same images/order as features) ─────
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275,  0.40821073]).view(3, 1, 1)
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

raw_imgs = []
for img_t in imgs:
    # img_t: (3, H, W) normalized tensor
    disp = (img_t * CLIP_STD + CLIP_MEAN).clamp(0, 1)  # (3, H, W)
    raw_imgs.append((disp.permute(1, 2, 0).numpy() * 255).astype(np.uint8))

# pick which images to visualize
vis_idx = np.random.choice(N, min(args.n_vis, N), replace=False)

# ── PCA utility ───────────────────────────────────────────────────────────────
def pca_rgb(feats_np):
    """feats_np: (N_patch, D) → (grid, grid, 3) normalized RGB."""
    pca = PCA(n_components=3)
    proj = pca.fit_transform(feats_np)    # (N_patch, 3)
    for c in range(3):
        lo, hi = proj[:, c].min(), proj[:, c].max()
        proj[:, c] = (proj[:, c] - lo) / (hi - lo + 1e-8)
    return proj.reshape(grid, grid, 3)

def kmeans_seg(feats_np, k):
    """feats_np: (N_patch, D) → (grid, grid) int label array."""
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    labels = km.fit_predict(feats_np)
    return labels.reshape(grid, grid)

COLORS = np.array([
    [0.95, 0.25, 0.25],
    [0.25, 0.70, 0.30],
    [0.25, 0.45, 0.95],
    [0.95, 0.75, 0.10],
    [0.75, 0.30, 0.90],
    [0.10, 0.85, 0.85],
    [0.95, 0.55, 0.10],
    [0.50, 0.50, 0.50],
])

def label_to_rgb(label_map, n_colors=8):
    h, w = label_map.shape
    rgb = np.zeros((h, w, 3))
    for c in range(label_map.max() + 1):
        rgb[label_map == c] = COLORS[c % n_colors]
    return rgb

# ── visualize ─────────────────────────────────────────────────────────────────
feature_sets = [
    ('pseudo-GT\n(L3+L4 attn)', feat_pseudo),
    (f'pseudo-GT\n+SVD-s{args.svd_s}', feat_pseudo_svd),
    (f'all attn\n+SVD-s{args.svd_s}', feat_attn),
    ('uniform\n(all paths)', feat_uniform),
]
n_fs = len(feature_sets)
# columns: orig | [pca, kmeans] x n_fs
n_cols = 1 + n_fs * 2
n_rows = len(vis_idx)

fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(n_cols * 2.2, n_rows * 2.2))
if n_rows == 1:
    axes = axes[np.newaxis, :]

for row, idx in enumerate(vis_idx):
    # original image
    ax = axes[row, 0]
    ax.imshow(raw_imgs[idx])
    ax.axis('off')
    if row == 0:
        ax.set_title('Original', fontsize=9)

    for fi, (name, feats) in enumerate(feature_sets):
        f_patch = feats[idx]               # (N_patch, D)

        # PCA col
        pca_img = pca_rgb(f_patch)
        col_pca = 1 + fi * 2
        ax = axes[row, col_pca]
        ax.imshow(pca_img)
        ax.axis('off')
        if row == 0:
            ax.set_title(f'{name}\nPCA', fontsize=8)

        # k-means col
        km_label = kmeans_seg(f_patch, args.n_clusters)
        km_img   = label_to_rgb(km_label)
        col_km   = 1 + fi * 2 + 1
        ax = axes[row, col_km]
        ax.imshow(km_img)
        ax.axis('off')
        if row == 0:
            ax.set_title(f'{name}\nk={args.n_clusters}', fontsize=8)

plt.suptitle(
    f'{args.model} / ImageNet-S{args.dataset_size} — locality feature visualization '
    f'(patch grid {grid}×{grid})',
    fontsize=10, y=1.01)
plt.tight_layout()

out_path = os.path.join(args.out_dir,
    f'locality_vis_{args.model}_n{len(vis_idx)}_k{args.n_clusters}.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'\nSaved → {out_path}')
