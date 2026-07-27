#!/usr/bin/env python3
"""
visualize_attn_cluster_text.py

1. K-means on L3+L4 attn features  → cluster map (superpixels)
2. CLS→patch attention from resblocks[3] and resblocks[4]
   → average over 2 layers and all heads → foreground attention map
3. Select K-means cluster with highest mean CLS-attention weight (= foreground)
4. Full CLIP patch features at those foreground patch positions
   → text softmax → top-k class names

Layout per image:
  [Original] | [CLS attn map] | [K-means + ★ foreground] | [text results]

Usage:
  CUDA_VISIBLE_DEVICES=0 python visualize_attn_cluster_text.py --n-vis 6 --n-clusters 5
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
p.add_argument('--model',          default='vitb16')
p.add_argument('--dataset-size',   type=int,   default=300)
p.add_argument('--n-images',       type=int,   default=50)
p.add_argument('--n-vis',          type=int,   default=6)
p.add_argument('--n-clusters',     type=int,   default=5)
p.add_argument('--attn-layers',    default='3,4',
               help='Which resblock indices to use for CLS attn map')
p.add_argument('--pseudo-paths',   default='Layer_3_attn,Layer_4_attn')
p.add_argument('--top-k-text',     type=int,   default=5)
p.add_argument('--seed',           type=int,   default=42)
p.add_argument('--out-dir',        default='path_analysis_results/locality_vis')
args = p.parse_args()

np.random.seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)
PSEUDO_KEYS  = args.pseudo_paths.split(',')
ATTN_LAYERS  = [int(x) for x in args.attn_layers.split(',')]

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
print(f'  {N} images, grid {grid}×{grid}, {len(classes_nobg)} classes')

# ── text prototypes (full CLIP) ───────────────────────────────────────────────
print('  Building text prototypes...')
with torch.no_grad():
    feats = []
    for cls in classes_nobg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
        feats.append(F.normalize(model.encode_text(toks).float().mean(0), dim=-1))
tf_nobg = torch.stack(feats).to(DEVICE)   # (n_cls, D_emb)
tf_np   = tf_nobg.cpu().float().numpy()

# ── hook: capture CLS→patch attention from specific resblocks ─────────────────
class AttnCapture:
    """Captures CLS→patch attention weights via a forward hook on nn.MultiheadAttention."""
    def __init__(self):
        self.buf = {}   # layer_idx → list of (B, N_patch) tensors per batch

    def make_hook(self, layer_idx):
        def hook(module, inp, output):
            # inp[0]: query = (L, B, D) after ln_1, L = 1+N_patch
            x = inp[0].detach().float()
            L, B, D = x.shape
            num_heads = module.num_heads
            head_dim  = D // num_heads
            q, k, _ = F.linear(x, module.in_proj_weight.float(),
                                module.in_proj_bias.float()).chunk(3, dim=-1)
            # (L, B, D) → (B*H, L, d)
            q = q.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
            k = k.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
            scale = head_dim ** -0.5
            attn  = F.softmax(torch.bmm(q, k.transpose(1, 2)) * scale, dim=-1)
            # mean over heads, take CLS (row 0) → patch (cols 1:)
            attn = attn.view(B, num_heads, L, L).mean(dim=1)  # (B, L, L)
            cls_attn = attn[:, 0, 1:].cpu()                   # (B, N_patch)
            if layer_idx not in self.buf:
                self.buf[layer_idx] = []
            self.buf[layer_idx].append(cls_attn)
        return hook

    def collect(self):
        """Stack batches → {layer_idx: (N, N_patch)}."""
        return {li: torch.cat(v, dim=0).numpy() for li, v in self.buf.items()}

attn_cap  = AttnCapture()
hook_handles = []
for li in ATTN_LAYERS:
    h = visual.transformer.resblocks[li].attn.register_forward_hook(
            attn_cap.make_hook(li))
    hook_handles.append(h)

# ── capture path features (for K-means) ──────────────────────────────────────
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

for h in hook_handles:
    h.remove()

gpu_patch = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in path_keys}
_, _, D_int = gpu_patch[path_keys[0]].shape

# attention maps: average over specified layers
attn_by_layer = attn_cap.collect()   # {li: (N, N_patch)}
cls_attn_map  = np.stack(list(attn_by_layer.values()), axis=0).mean(0)  # (N, N_patch)

# ── full CLIP patch features (all paths = uniform) ────────────────────────────
with torch.no_grad():
    all_sum = sum(gpu_patch[k].float() for k in path_keys)  # (N_patch, N, D_int)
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
    full_patch_feat = F.normalize(out, dim=-1).cpu().float().numpy()  # (N, N_patch, D_emb)

# L3+L4 path features for K-means
with torch.no_grad():
    pseudo_sum = sum(gpu_patch[k] for k in PSEUDO_KEYS)
    s2 = pseudo_sum.half()
    cls_z2 = torch.zeros((1, N, D_int), dtype=s2.dtype, device=DEVICE)
    s_lnd2 = torch.cat([cls_z2, s2], dim=0)
    x2 = last_blk.ln_1(s_lnd2)
    _, _, v2 = F.linear(x2, attn_layer.in_proj_weight,
                         attn_layer.in_proj_bias).chunk(3, dim=-1)
    v2   = v2.contiguous().view(-1, B * num_heads, head_dim).transpose(0, 1)
    v2_p = v2[:, 1:, :]
    out2 = torch.bmm(aw, v2_p).transpose(0, 1).contiguous().view(-1, B, embed_dim)
    out2 = attn_layer.out_proj(out2).permute(1, 0, 2)
    out2 = visual.ln_post(out2.float()) @ visual.proj.float()
    pseudo_feat = F.normalize(out2, dim=-1).cpu().float().numpy()  # (N, N_patch, D_emb)

# ── unnormalize images ────────────────────────────────────────────────────────
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275,  0.40821073]).view(3, 1, 1)
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
raw_imgs  = [(((img * CLIP_STD + CLIP_MEAN).clamp(0,1)
               .permute(1,2,0).numpy() * 255).astype(np.uint8)) for img in imgs]

# ── colors ────────────────────────────────────────────────────────────────────
PALETTE = np.array([
    [0.92, 0.20, 0.20], [0.20, 0.68, 0.28], [0.20, 0.42, 0.93],
    [0.95, 0.73, 0.06], [0.72, 0.25, 0.90], [0.08, 0.82, 0.82],
    [0.95, 0.52, 0.08], [0.90, 0.42, 0.72],
])

# ── visualization ─────────────────────────────────────────────────────────────
vis_idx = np.random.choice(N, min(args.n_vis, N), replace=False)
n_rows  = len(vis_idx)
fig     = plt.figure(figsize=(15, n_rows * 3.0))
gs      = GridSpec(n_rows, 4, figure=fig,
                   width_ratios=[1, 1, 1, 2.2], hspace=0.45, wspace=0.25)

col_titles = [
    'Original',
    f'CLS attn\n(L{args.attn_layers} avg)',
    f'K-means (k={args.n_clusters})\n★ = max CLS-attn overlap',
    'Foreground cluster\ntop text alignment (full CLIP)',
]

for row, idx in enumerate(vis_idx):
    attn  = cls_attn_map[idx]         # (N_patch,) — averaged CLS→patch attention
    fp    = full_patch_feat[idx]      # (N_patch, D_emb) — full CLIP features
    pp    = pseudo_feat[idx]          # (N_patch, D_emb) — L3+L4 features for K-means

    # K-means on L3+L4 features
    km     = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
    labels = km.fit_predict(pp)       # (N_patch,)

    # Overlap: mean CLS-attn weight per cluster
    overlap = np.array([attn[labels == c].mean() if (labels == c).any() else 0.0
                        for c in range(args.n_clusters)])
    fg_cluster = int(np.argmax(overlap))

    # Text alignment for foreground cluster patches using full CLIP features
    fg_mask    = labels == fg_cluster
    fg_feats   = fp[fg_mask]                        # (n_fg_patches, D_emb)
    # per-patch softmax then average
    logits_fg  = fg_feats @ tf_np.T                 # (n_fg, n_cls)
    probs_fg   = np.exp(logits_fg * 15.0)
    probs_fg   = probs_fg / probs_fg.sum(axis=1, keepdims=True)
    mean_prob  = probs_fg.mean(axis=0)              # (n_cls,)
    top_idx    = np.argsort(mean_prob)[::-1][:args.top_k_text]

    # ── col 0: original ───────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[row, 0])
    ax.imshow(raw_imgs[idx])
    ax.axis('off')
    if row == 0: ax.set_title(col_titles[0], fontsize=9, fontweight='bold')

    # ── col 1: CLS attention map ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[row, 1])
    attn_img = attn.reshape(grid, grid)
    ax.imshow(attn_img, cmap='hot', interpolation='nearest')
    ax.axis('off')
    if row == 0: ax.set_title(col_titles[1], fontsize=9, fontweight='bold')

    # ── col 2: K-means with foreground highlighted ────────────────────────────
    ax = fig.add_subplot(gs[row, 2])
    rgb = np.zeros((N_patch, 3))
    for c in range(args.n_clusters):
        col = PALETTE[c % len(PALETTE)]
        rgb[labels == c] = col if c != fg_cluster else col  # same color, add border
    cluster_img = rgb.reshape(grid, grid, 3)
    ax.imshow(cluster_img)
    # Overlay foreground mask as semi-transparent white border
    fg_map = (labels == fg_cluster).reshape(grid, grid).astype(float)
    ax.contour(fg_map, levels=[0.5], colors='white', linewidths=1.5)
    # Center star
    ys, xs = np.where((labels == fg_cluster).reshape(grid, grid))
    if len(ys):
        ax.text(int(xs.mean()), int(ys.mean()), '★',
                ha='center', va='center', fontsize=11,
                color='white', fontweight='bold')
    ax.axis('off')
    if row == 0: ax.set_title(col_titles[2], fontsize=9, fontweight='bold')

    # ── col 3: text results ───────────────────────────────────────────────────
    ax = fig.add_subplot(gs[row, 3])
    ax.axis('off')
    if row == 0: ax.set_title(col_titles[3], fontsize=9, fontweight='bold')

    # Header
    fg_color = PALETTE[fg_cluster % len(PALETTE)]
    ax.add_patch(mpatches.Rectangle((0, 0.88), 0.05, 0.10,
                                     color=fg_color, transform=ax.transAxes))
    n_fg = int(fg_mask.sum())
    ax.text(0.08, 0.93,
            f'Cluster {fg_cluster} (★, {n_fg} patches)  '
            f'CLS-attn overlap={overlap[fg_cluster]:.4f}',
            transform=ax.transAxes, fontsize=8, fontweight='bold', va='center')

    y = 0.82
    for rank, ci in enumerate(top_idx):
        bar_w = float(mean_prob[ci]) * 4.0   # scale for display
        ax.barh(y, bar_w, height=0.07, left=0.08, color='steelblue',
                alpha=0.7, transform=ax.transAxes)
        ax.text(0.08 + bar_w + 0.01, y,
                f'{rank+1}. {classes_nobg[ci]}  ({mean_prob[ci]*100:.1f}%)',
                transform=ax.transAxes, fontsize=7.5, va='center')
        y -= 0.13

    # overlap scores for all clusters (compact)
    ax.text(0.0, 0.10,
            'CLS-attn overlap per cluster: ' +
            '  '.join(f'C{c}={overlap[c]:.3f}{"★" if c==fg_cluster else ""}'
                      for c in range(args.n_clusters)),
            transform=ax.transAxes, fontsize=6.5, color='#555', va='bottom')

plt.suptitle(
    f'{args.model} / ImageNet-S{args.dataset_size}  —  '
    f'K-means on L3+L4 attn  |  foreground via CLS-attn from blocks {ATTN_LAYERS}  |  '
    f'text align on full CLIP',
    fontsize=9, y=1.01)

out_path = os.path.join(
    args.out_dir,
    f'attn_cluster_text_{args.model}_k{args.n_clusters}'
    f'_L{args.attn_layers.replace(",","")}_n{n_rows}.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'\nSaved → {out_path}')
