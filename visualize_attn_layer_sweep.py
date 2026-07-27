#!/usr/bin/env python3
"""
visualize_attn_layer_sweep.py

Compare multiple CLS-attention layer combinations side by side.
For each image:
  Row A: Original | attn_map(combo1) | attn_map(combo2) | ...
  Row B: (blank)  | cluster+top1(c1) | cluster+top1(c2) | ...

Usage:
  CUDA_VISIBLE_DEVICES=0 python visualize_attn_layer_sweep.py --n-vis 5
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.cluster import KMeans

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_greedy_autoregressive_weights_unsup import MODELS

DEVICE = 'cuda'

p = argparse.ArgumentParser()
p.add_argument('--model',        default='vitb16')
p.add_argument('--dataset-size', type=int, default=300)
p.add_argument('--n-images',     type=int, default=50)
p.add_argument('--n-vis',        type=int, default=5)
p.add_argument('--n-clusters',   type=int, default=5)
p.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn')
p.add_argument('--seed',         type=int, default=42)
p.add_argument('--out-dir',      default='path_analysis_results/locality_vis')
args = p.parse_args()

np.random.seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)
PSEUDO_KEYS = args.pseudo_paths.split(',')

# Layer combos to compare
COMBOS = [
    ([3, 4],             'L3,4'),
    ([3, 4, 5],          'L3-5'),
    ([3, 4, 5, 6, 7],    'L3-7'),
    ([5, 6, 7],          'L5-7'),
    ([7, 8, 9, 10],      'L7-10'),
    ([1, 2, 3, 4, 5, 6, 7], 'L1-7'),
]
ALL_LAYER_IDX = sorted(set(li for layers, _ in COMBOS for li in layers))

# ── model & data ──────────────────────────────────────────────────────────────
cfg  = MODELS[args.model]
root = pa.IMAGENET_S_ROOTS[args.dataset_size]
crop, patch = cfg['crop'], cfg['patch']

print(f'Loading {args.model}...')
model, _, _ = open_clip.create_model_and_transforms(
    cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
model.eval().to(DEVICE)
model.requires_grad_(False)
visual    = model.visual
visual.attn_type = 'maskedclip'
tokenizer = open_clip.get_tokenizer(cfg['model_type'])

wnids, classes_withbg = pa.build_classes(root, include_background=True)
classes_nobg = classes_withbg[1:]
imgs, _, _, _ = pa.load_data(root, wnids, args.n_images, crop, patch,
                              include_background=False)
N    = len(imgs)
grid = crop // patch
N_patch = grid * grid
print(f'  {N} images, grid {grid}×{grid}')

# ── text prototypes ───────────────────────────────────────────────────────────
print('  Building text prototypes...')
with torch.no_grad():
    feats = []
    for cls in classes_nobg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
        feats.append(F.normalize(model.encode_text(toks).float().mean(0), dim=-1))
tf_np = torch.stack(feats).cpu().float().numpy()   # (n_cls, D_emb)

# ── hook: CLS→patch attn from all needed layers ───────────────────────────────
attn_store = {li: [] for li in ALL_LAYER_IDX}

def make_hook(layer_idx):
    def hook(module, inp, output):
        x = inp[0].detach().float()
        L, B, D = x.shape
        num_heads = module.num_heads
        head_dim  = D // num_heads
        q, k, _  = F.linear(x, module.in_proj_weight.float(),
                              module.in_proj_bias.float()).chunk(3, dim=-1)
        q = q.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
        scale = head_dim ** -0.5
        attn  = F.softmax(torch.bmm(q, k.transpose(1, 2)) * scale, dim=-1)
        attn  = attn.view(B, num_heads, L, L).mean(1)  # (B, L, L)
        attn_store[layer_idx].append(attn[:, 0, 1:].cpu())   # (B, N_patch)
    return hook

handles = [visual.transformer.resblocks[li].attn.register_forward_hook(make_hook(li))
           for li in ALL_LAYER_IDX]

# ── path capture ──────────────────────────────────────────────────────────────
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

# (N, N_patch) per layer
attn_by_layer = {li: torch.cat(v, dim=0).numpy()
                 for li, v in attn_store.items()}

gpu_patch = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in path_keys}
_, _, D_int = gpu_patch[path_keys[0]].shape

# ── full CLIP patch features (uniform) ───────────────────────────────────────
with torch.no_grad():
    all_sum = sum(gpu_patch[k].float() for k in path_keys)
    s = all_sum.half()
    cls_z = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    s_lnd = torch.cat([cls_z, s], dim=0)
    last_blk   = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    x = last_blk.ln_1(s_lnd)
    num_heads  = attn_layer.num_heads
    _, B, embed_dim = x.size()
    head_dim   = embed_dim // num_heads
    _, _, v    = F.linear(x, attn_layer.in_proj_weight,
                           attn_layer.in_proj_bias).chunk(3, dim=-1)
    v   = v.contiguous().view(-1, B * num_heads, head_dim).transpose(0, 1)
    v_p = v[:, 1:, :]
    L   = v_p.shape[1]
    asc = torch.full((L, L), float('-inf'), dtype=v_p.dtype, device=DEVICE)
    asc.fill_diagonal_(0.0)
    aw  = F.softmax(asc.unsqueeze(0).expand(B * num_heads, -1, -1), dim=-1)
    out = torch.bmm(aw, v_p).transpose(0, 1).contiguous().view(-1, B, embed_dim)
    out = attn_layer.out_proj(out).permute(1, 0, 2)
    out = visual.ln_post(out.float()) @ visual.proj.float()
    full_feat = F.normalize(out, dim=-1).cpu().float().numpy()  # (N, N_patch, D_emb)

# ── L3+L4 features for K-means ────────────────────────────────────────────────
with torch.no_grad():
    pseudo_sum = sum(gpu_patch[k] for k in PSEUDO_KEYS)
    s2 = pseudo_sum.half()
    cls_z2 = torch.zeros((1, N, D_int), dtype=s2.dtype, device=DEVICE)
    s_lnd2 = torch.cat([cls_z2, s2], dim=0)
    x2 = last_blk.ln_1(s_lnd2)
    _, _, v2 = F.linear(x2, attn_layer.in_proj_weight,
                         attn_layer.in_proj_bias).chunk(3, dim=-1)
    v2  = v2.contiguous().view(-1, B * num_heads, head_dim).transpose(0, 1)
    v2p = v2[:, 1:, :]
    out2 = torch.bmm(aw, v2p).transpose(0, 1).contiguous().view(-1, B, embed_dim)
    out2 = attn_layer.out_proj(out2).permute(1, 0, 2)
    out2 = visual.ln_post(out2.float()) @ visual.proj.float()
    pseudo_feat = F.normalize(out2, dim=-1).cpu().float().numpy()

# ── unnormalize images ────────────────────────────────────────────────────────
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275,  0.40821073]).view(3, 1, 1)
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
raw_imgs  = [(((img * CLIP_STD + CLIP_MEAN).clamp(0,1)
               .permute(1,2,0).numpy()*255).astype(np.uint8)) for img in imgs]

# ── colors ────────────────────────────────────────────────────────────────────
PALETTE = np.array([
    [0.92,0.20,0.20],[0.20,0.68,0.28],[0.20,0.42,0.93],
    [0.95,0.73,0.06],[0.72,0.25,0.90],[0.08,0.82,0.82],
    [0.95,0.52,0.08],[0.90,0.42,0.72],
])

def cluster_rgb(labels, fg_c, n_c):
    rgb = np.zeros((N_patch, 3))
    for c in range(n_c):
        rgb[labels == c] = PALETTE[c % len(PALETTE)]
    return rgb.reshape(grid, grid, 3)

def top1_text(labels, fg_c, fp):
    mask = labels == fg_c
    if not mask.any():
        return '—'
    avg  = fp[mask].mean(0); avg /= (np.linalg.norm(avg) + 1e-8)
    sims = tf_np @ avg
    probs = np.exp(sims * 15.0); probs /= probs.sum()
    idx  = np.argmax(probs)
    return f'{classes_nobg[idx]}\n({probs[idx]*100:.1f}%)'

# ── layout ────────────────────────────────────────────────────────────────────
vis_idx  = np.random.choice(N, min(args.n_vis, N), replace=False)
n_combos = len(COMBOS)
n_rows   = args.n_vis * 2   # 2 rows per image (attn, cluster)
n_cols   = 1 + n_combos

fig_w = n_cols * 2.0
fig_h = n_rows * 1.9
fig   = plt.figure(figsize=(fig_w, fig_h))
gs    = GridSpec(n_rows, n_cols, figure=fig, hspace=0.05, wspace=0.05)

# Column headers
dummy = fig.add_subplot(gs[0, 0])
dummy.axis('off')
dummy.set_title('Original', fontsize=8, fontweight='bold', pad=3)

for ci, (layers, label) in enumerate(COMBOS):
    ax = fig.add_subplot(gs[0, ci + 1])
    ax.axis('off')
    ax.set_title(label, fontsize=8, fontweight='bold', pad=3)

for img_row, idx in enumerate(vis_idx):
    r_attn    = img_row * 2
    r_cluster = img_row * 2 + 1

    fp = full_feat[idx]      # (N_patch, D_emb)
    pp = pseudo_feat[idx]    # (N_patch, D_emb)

    # K-means (shared across all combos)
    km     = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
    labels = km.fit_predict(pp)

    # ── col 0: original (spans 2 rows) ───────────────────────────────────────
    ax = fig.add_subplot(gs[r_attn:r_cluster+1, 0])
    ax.imshow(raw_imgs[idx])
    ax.axis('off')

    for ci, (layers, label) in enumerate(COMBOS):
        # combined attn map for this combo
        attn = np.stack([attn_by_layer[li][idx] for li in layers], axis=0).mean(0)
        # foreground cluster
        overlap  = np.array([attn[labels == c].mean() if (labels == c).any() else 0.0
                              for c in range(args.n_clusters)])
        fg_c = int(np.argmax(overlap))

        # attn map row
        ax_a = fig.add_subplot(gs[r_attn, ci + 1])
        ax_a.imshow(attn.reshape(grid, grid), cmap='hot', interpolation='nearest')
        ax_a.axis('off')

        # cluster row
        ax_c = fig.add_subplot(gs[r_cluster, ci + 1])
        cmap_img = cluster_rgb(labels, fg_c, args.n_clusters)
        ax_c.imshow(cmap_img)
        # foreground contour
        fg_map = (labels == fg_c).reshape(grid, grid).astype(float)
        ax_c.contour(fg_map, levels=[0.5], colors='white', linewidths=1.2)
        # top-1 text
        t1 = top1_text(labels, fg_c, fp)
        ax_c.text(0.5, -0.04, t1, transform=ax_c.transAxes,
                  fontsize=5.5, ha='center', va='top',
                  color='#111', linespacing=1.3)
        ax_c.axis('off')

    # row separator line
    if img_row < len(vis_idx) - 1:
        line_y = (r_cluster + 0.5) / n_rows
        fig.add_artist(plt.Line2D([0, 1], [line_y, line_y],
                                   transform=fig.transFigure,
                                   color='#ccc', linewidth=0.8))

plt.suptitle(
    f'{args.model} / ImageNet-S{args.dataset_size}  —  '
    f'K-means on {"+".join(PSEUDO_KEYS)}  |  '
    f'foreground by CLS-attn layer sweep  |  top-1 text = full CLIP',
    fontsize=8, y=1.005)

out_path = os.path.join(args.out_dir,
    f'attn_sweep_{args.model}_k{args.n_clusters}_n{len(vis_idx)}.png')
plt.savefig(out_path, dpi=160, bbox_inches='tight')
print(f'\nSaved → {out_path}')
