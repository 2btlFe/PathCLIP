#!/usr/bin/env python3
"""Per-path Fourier analysis for PathCLIP.

Mirrors how-do-vits-work/fourier_analysis.ipynb (Fig 2a / Fig 8): instead of
treating each transformer *block* as one latent in the depth sequence, we
treat each *path delta* (attn_path / ffn_path, from VisionTransformer.forward's
`paths` dict) as one latent. The same 2D-FFT -> log-magnitude -> shift ->
half-diagonal -> DC-relative pipeline is applied to each path's patch-token
grid, to test whether attn paths behave as low-pass filters (relative
log-amplitude falls with frequency) while ffn paths amplify high-frequency
content, the same MSA-vs-MLP pattern the notebook shows at the block level.

Capture mechanism: plugs a `weight_policy` into VisionTransformer (the same
hook point used by PathWeightPolicy / analyze_spatial_variance.py) that
records every path tensor and returns uniform weights, so the forward pass's
numerical output is unchanged.
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import open_clip
from prompts.imagenet_template import openai_imagenet_template

VOC_DIR = '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012'
N_IMAGES = 30
CROP = 224
BATCH = 6
N_QUERIES = 40       # queries (per image) subsampled for the self-similarity-vs-GT AP eval
IGNORE_LABEL = 255
NAME_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'cls_voc21.txt')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', 'fourier_path_analysis')


class PathCapturePolicy:
    """weight_policy that records every path delta; weights stay uniform so
    the forward pass is numerically unaffected (same as PathWeightPolicy('uniform'))."""
    proj_fn = None

    def __init__(self):
        self.batches = []  # list of {path_name: tensor(L, B, C)} on cpu

    def compute_weights(self, paths, text_features=None):
        self.batches.append({k: v.detach().float().cpu() for k, v in paths.items()})
        return {k: 1.0 for k in paths}


def fourier(x):  # 2D Fourier transform
    f = torch.fft.fft2(x)
    f = f.abs() + 1e-6
    f = f.log()
    return f


def shift(x):  # shift Fourier transformed feature map
    b, c, h, w = x.shape
    return torch.roll(x, shifts=(h // 2, w // 2), dims=(2, 3))


def to_grid(path_tensor, grid_h, grid_w):
    """(L, B, C) seq-first [CLS;patches] tensor -> (B, C, H, W), CLS dropped."""
    patch = path_tensor[1:]                       # (N, B, C), N = grid_h * grid_w
    n, b, c = patch.shape
    return patch.permute(1, 2, 0).reshape(b, c, grid_h, grid_w)


def relative_log_amplitude(path_tensor, grid_h, grid_w):
    grid = to_grid(path_tensor, grid_h, grid_w)
    f = fourier(grid)
    f = shift(f).mean(dim=(0, 1))                 # avg over batch & channel -> (H, W)
    half = f.diag()[grid_h // 2:]                  # half-diagonal radial profile
    return half - half[0]                          # DC-relative


def l1_norm(path_tensor):
    """Scale of a path's contribution: mean L1 norm per patch token (CLS dropped)."""
    patch = path_tensor[1:]                       # (N, B, C)
    return patch.abs().sum(dim=-1).mean().item()   # scalar


def path_self_similarity(path_tensor, b_idx):
    """(L, B, C) -> (N, N) cosine self-similarity of one image's patch tokens (CLS dropped)."""
    patch = path_tensor[1:, b_idx, :]              # (N, C)
    patch = F.normalize(patch, dim=-1)
    return (patch @ patch.T).numpy()


def locality_ap_for_image(gt_flat, sims_by_path, path_keys, rng, n_queries=N_QUERIES):
    """For each path, sample query patches and score self-similarity against the
    GT same-class structure with average precision (1.0 = perfect locality)."""
    valid_idx = np.where(gt_flat != IGNORE_LABEL)[0]
    aps = {k: [] for k in path_keys}
    if len(valid_idx) < 2:
        return aps

    n_q = min(n_queries, len(valid_idx))
    queries = rng.choice(valid_idx, size=n_q, replace=False)

    for i in queries:
        others = valid_idx[valid_idx != i]
        labels = (gt_flat[others] == gt_flat[i]).astype(int)
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue  # AP undefined unless both classes are present
        for k in path_keys:
            scores = sims_by_path[k][i, others]
            aps[k].append(average_precision_score(labels, scores))
    return aps


def build_query_features(model, tokenizer, device, name_path=NAME_PATH):
    """VOC21 class-name file -> (Q, D) normalized text query embeddings, averaged
    over imagenet templates (and over background synonyms for the first line),
    following the pattern in proxyclip_segmentor.py."""
    with open(name_path) as f:
        lines = [l.strip() for l in f if l.strip()]

    class_embeds = []
    with torch.no_grad():
        for line in lines:
            name_embeds = []
            for name in line.split('; '):
                tokens = tokenizer([t(name) for t in openai_imagenet_template]).to(device)
                feat = model.encode_text(tokens)
                feat = F.normalize(feat, dim=-1)
                feat = feat.mean(dim=0)
                feat = F.normalize(feat, dim=0)
                name_embeds.append(feat)
            class_embed = torch.stack(name_embeds, dim=0).mean(dim=0)
            class_embed = F.normalize(class_embed, dim=0)
            class_embeds.append(class_embed)
    return torch.stack(class_embeds, dim=0).cpu()  # (Q, D), Q=21 (background + 20 classes)


def decode_path_preds(path_tensor, visual, last_blk, query_features, grid_h, grid_w):
    """Decode a single path's raw delta through the last block's MaskCLIP attention
    only (no residual add, no mlp -- mirrors VisionTransformer.forward's dense-prediction
    branch with `s` replaced by this one path), project into CLIP joint space, and
    return per-patch argmax class predictions against the VOC21 text queries.
    (L, B, C) -> (B, N) predicted class indices."""
    y = last_blk.ln_1(path_tensor.cuda())
    feat = visual.custom_attn(last_blk.attn, y, clip_type='MaskCLIP', token_size=(grid_h, grid_w))
    feat = feat.permute(1, 0, 2)             # LND -> NLD: (B, N, C)
    feat = visual.ln_post(feat)
    feat = feat @ visual.proj                 # (B, N, D)
    feat = F.normalize(feat, dim=-1).cpu()
    sims = feat @ query_features.T             # (B, N, Q)
    return sims.argmax(dim=-1).numpy()


def plot_combined_depth(depths, vals, attn_idx, ffn_idx, conv_idx, ylabel, out_path, ylim=None):
    """Single connected line through ALL paths in execution order (depth order),
    regardless of path type -- markers still distinguish attn/ffn/conv."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5), dpi=120)
    ax.plot(depths, vals, color='lightgray', zorder=1)
    ax.scatter(depths[attn_idx], vals[attn_idx], marker='o', c='tab:blue', label='attn path', zorder=2)
    ax.scatter(depths[ffn_idx], vals[ffn_idx], marker='s', c='tab:red', label='ffn path', zorder=2)
    ax.scatter(depths[conv_idx], vals[conv_idx], marker='^', c='black', label='conv (patch embed)', zorder=2)
    ax.set_xlabel('Normalized depth')
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)


def load_images_and_gts(grid_h, grid_w, n=N_IMAGES, crop=CROP):
    txt = os.path.join(VOC_DIR, 'ImageSets', 'Segmentation', 'val.txt')
    with open(txt) as f:
        names = [l.strip() for l in f][:n]

    tfm = transforms.Compose([
        transforms.Resize((crop, crop)),
        transforms.ToTensor(),
        transforms.Normalize([0.48145466, 0.4578275, 0.40821073],
                              [0.26862954, 0.26130258, 0.27577711]),
    ])
    imgs, gts = [], []
    for name in names:
        ip = os.path.join(VOC_DIR, 'JPEGImages', f'{name}.jpg')
        gp = os.path.join(VOC_DIR, 'SegmentationClass', f'{name}.png')
        if not (os.path.exists(ip) and os.path.exists(gp)):
            continue
        imgs.append(tfm(Image.open(ip).convert('RGB')))
        gt = Image.open(gp).resize((grid_w, grid_h), Image.NEAREST)
        gts.append(np.array(gt, dtype=np.int64).reshape(-1))  # (grid_h*grid_w,), row-major
    print(f'Loaded {len(imgs)} images with GT masks')
    return imgs, gts


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    model = open_clip.create_model('ViT-B-16', pretrained='openai', precision='fp32')
    model.eval().cuda()
    visual = model.visual

    capture = PathCapturePolicy()
    visual.active_paths = None
    visual.weight_policy = capture
    visual.text_features_for_policy = None

    grid_h, grid_w = visual.grid_size
    imgs, gts = load_images_and_gts(grid_h, grid_w)

    with torch.no_grad():
        for i in range(0, len(imgs), BATCH):
            batch = torch.stack(imgs[i:i + BATCH]).cuda()
            visual(batch, clip_type='vanilla')  # last block irrelevant; paths captured before it runs

    path_keys = list(capture.batches[0].keys())  # depth order: conv, Layer_0_attn, Layer_0_ffn, ...

    curves = {}
    l1_norms = {}
    for k in path_keys:
        per_batch = [relative_log_amplitude(b[k], grid_h, grid_w) for b in capture.batches]
        curves[k] = torch.stack(per_batch, dim=0).mean(dim=0).numpy()
        l1_norms[k] = float(np.mean([l1_norm(b[k]) for b in capture.batches]))

    # ---- Plot A: relative log-amplitude vs frequency, one curve per path ----
    fig, ax1 = plt.subplots(1, 1, figsize=(5, 4.5), dpi=150)
    n_paths = len(path_keys)
    for i, k in enumerate(path_keys):
        freq = np.linspace(0, 1, len(curves[k]))
        ls = '--' if k.endswith('_ffn') else '-'
        ax1.plot(freq, curves[k], linestyle=ls, color=cm.plasma_r(i / n_paths))
    ax1.set_xlim(0, 1)
    ax1.set_xlabel('Frequency')
    ax1.set_ylabel(r'$\Delta$ Log amplitude')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.set_title('Per-path relative log amplitude\n(solid = conv/attn, dashed = ffn)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fourier_per_path_freq.png'))

    # ---- Plot B: highest-frequency component vs normalized depth ----
    depths = np.arange(n_paths) / (n_paths - 1)
    highfreq = np.array([curves[k][-1] for k in path_keys])

    attn_idx = [i for i, k in enumerate(path_keys) if k.endswith('_attn')]
    ffn_idx = [i for i, k in enumerate(path_keys) if k.endswith('_ffn')]
    conv_idx = [i for i, k in enumerate(path_keys) if k == 'conv']

    fig, ax2 = plt.subplots(1, 1, figsize=(7, 4.5), dpi=120)
    ax2.plot(depths[attn_idx], highfreq[attn_idx], marker='o', color='tab:blue', label='attn path', zorder=2)
    ax2.plot(depths[ffn_idx], highfreq[ffn_idx], marker='s', color='tab:red', label='ffn path', zorder=2)
    ax2.scatter(depths[conv_idx], highfreq[conv_idx], marker='^', c='black', label='conv (patch embed)', zorder=2)
    ax2.set_xlabel('Normalized depth')
    ax2.set_ylabel(r'$\Delta$ Log amplitude (highest freq.)')
    ax2.set_xlim(0, 1)
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fourier_path_depth.png'))
    plot_combined_depth(depths, highfreq, attn_idx, ffn_idx, conv_idx,
                         r'$\Delta$ Log amplitude (highest freq.)',
                         os.path.join(OUT_DIR, 'fourier_path_depth_combined.png'))

    # ---- Plot C: scale (mean L1 norm per patch token) vs normalized depth ----
    l1_vals = np.array([l1_norms[k] for k in path_keys])

    fig, ax3 = plt.subplots(1, 1, figsize=(7, 4.5), dpi=120)
    ax3.plot(depths[attn_idx], l1_vals[attn_idx], marker='o', color='tab:blue', label='attn path', zorder=2)
    ax3.plot(depths[ffn_idx], l1_vals[ffn_idx], marker='s', color='tab:red', label='ffn path', zorder=2)
    ax3.scatter(depths[conv_idx], l1_vals[conv_idx], marker='^', c='black', label='conv (patch embed)', zorder=2)
    ax3.set_xlabel('Normalized depth')
    ax3.set_ylabel('Mean L1 norm (per patch token)')
    ax3.set_xlim(0, 1)
    ax3.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'l1_norm_path_depth.png'))
    plot_combined_depth(depths, l1_vals, attn_idx, ffn_idx, conv_idx,
                         'Mean L1 norm (per patch token)',
                         os.path.join(OUT_DIR, 'l1_norm_path_depth_combined.png'))

    # ---- Plot D: locality (self-similarity vs GT same-class AP) vs normalized depth ----
    rng = np.random.RandomState(0)
    ap_lists = {k: [] for k in path_keys}
    for img_i, gt_flat in enumerate(gts):
        batch_idx, b_idx = divmod(img_i, BATCH)
        sims_by_path = {k: path_self_similarity(capture.batches[batch_idx][k], b_idx) for k in path_keys}
        aps = locality_ap_for_image(gt_flat, sims_by_path, path_keys, rng)
        for k in path_keys:
            ap_lists[k].extend(aps[k])

    locality_ap = {k: float(np.mean(ap_lists[k])) if ap_lists[k] else float('nan') for k in path_keys}
    ap_vals = np.array([locality_ap[k] for k in path_keys])

    fig, ax4 = plt.subplots(1, 1, figsize=(7, 4.5), dpi=120)
    ax4.plot(depths[attn_idx], ap_vals[attn_idx], marker='o', color='tab:blue', label='attn path', zorder=2)
    ax4.plot(depths[ffn_idx], ap_vals[ffn_idx], marker='s', color='tab:red', label='ffn path', zorder=2)
    ax4.scatter(depths[conv_idx], ap_vals[conv_idx], marker='^', c='black', label='conv (patch embed)', zorder=2)
    ax4.set_xlabel('Normalized depth')
    ax4.set_ylabel('Self-similarity vs GT AP')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0.7, 0.9)
    ax4.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'locality_ap_path_depth.png'))
    plot_combined_depth(depths, ap_vals, attn_idx, ffn_idx, conv_idx,
                         'Self-similarity vs GT AP',
                         os.path.join(OUT_DIR, 'locality_ap_path_depth_combined.png'),
                         ylim=(0.7, 0.9))

    # ---- Plot E: single-path MaskCLIP text-alignment (zero-shot pixel acc.) vs depth ----
    device = next(model.parameters()).device
    tokenizer = open_clip.get_tokenizer('ViT-B-16')
    query_features = build_query_features(model, tokenizer, device)  # (21, D): background + 20 VOC classes
    last_blk = visual.transformer.resblocks[-1]

    acc_lists = {k: [] for k in path_keys}
    with torch.no_grad():
        for batch_idx, batch_paths in enumerate(capture.batches):
            img_lo = batch_idx * BATCH
            for k in path_keys:
                preds = decode_path_preds(batch_paths[k], visual, last_blk, query_features, grid_h, grid_w)
                bsz = preds.shape[0]
                for b in range(bsz):
                    img_i = img_lo + b
                    if img_i >= len(gts):
                        break
                    gt_flat = gts[img_i]
                    valid = gt_flat != IGNORE_LABEL
                    if not valid.any():
                        continue
                    acc = (preds[b][valid] == gt_flat[valid]).mean()
                    acc_lists[k].append(float(acc))

    text_align = {k: float(np.mean(acc_lists[k])) if acc_lists[k] else float('nan') for k in path_keys}
    ta_vals = np.array([text_align[k] for k in path_keys])

    fig, ax5 = plt.subplots(1, 1, figsize=(7, 4.5), dpi=120)
    ax5.plot(depths[attn_idx], ta_vals[attn_idx], marker='o', color='tab:blue', label='attn path', zorder=2)
    ax5.plot(depths[ffn_idx], ta_vals[ffn_idx], marker='s', color='tab:red', label='ffn path', zorder=2)
    ax5.scatter(depths[conv_idx], ta_vals[conv_idx], marker='^', c='black', label='conv (patch embed)', zorder=2)
    ax5.set_xlabel('Normalized depth')
    ax5.set_ylabel('Zero-shot pixel acc. (MaskCLIP decode)')
    ax5.set_xlim(0, 1)
    ax5.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'text_align_path_depth.png'))
    plot_combined_depth(depths, ta_vals, attn_idx, ffn_idx, conv_idx,
                         'Zero-shot pixel acc. (MaskCLIP decode)',
                         os.path.join(OUT_DIR, 'text_align_path_depth_combined.png'))

    n_layers = len(attn_idx)
    early, late = slice(0, n_layers // 3), slice(2 * n_layers // 3, n_layers)

    print('\n== High-frequency relative log-amplitude (higher = more high-freq content retained) ==')
    print(f'conv         : {highfreq[conv_idx].mean():+.4f}')
    print(f'all attn avg : {highfreq[attn_idx].mean():+.4f}')
    print(f'all ffn  avg : {highfreq[ffn_idx].mean():+.4f}')
    print(f'early attn   : {highfreq[attn_idx][early].mean():+.4f}   early ffn: {highfreq[ffn_idx][early].mean():+.4f}')
    print(f'late  attn   : {highfreq[attn_idx][late].mean():+.4f}   late  ffn: {highfreq[ffn_idx][late].mean():+.4f}')

    print('\n== Per-path scale (mean L1 norm per patch token) ==')
    print(f'conv         : {l1_vals[conv_idx].mean():.4f}')
    print(f'all attn avg : {l1_vals[attn_idx].mean():.4f}')
    print(f'all ffn  avg : {l1_vals[ffn_idx].mean():.4f}')
    print(f'early attn   : {l1_vals[attn_idx][early].mean():.4f}   early ffn: {l1_vals[ffn_idx][early].mean():.4f}')
    print(f'late  attn   : {l1_vals[attn_idx][late].mean():.4f}   late  ffn: {l1_vals[ffn_idx][late].mean():.4f}')
    print('\nPer-path L1 norm:')
    for k in path_keys:
        print(f'  {k:18s}: {l1_norms[k]:.4f}')

    print('\n== Locality: self-similarity vs GT same-class AP (higher = more locally discriminative) ==')
    print(f'conv         : {ap_vals[conv_idx].mean():.4f}')
    print(f'all attn avg : {ap_vals[attn_idx].mean():.4f}')
    print(f'all ffn  avg : {ap_vals[ffn_idx].mean():.4f}')
    print(f'early attn   : {ap_vals[attn_idx][early].mean():.4f}   early ffn: {ap_vals[ffn_idx][early].mean():.4f}')
    print(f'late  attn   : {ap_vals[attn_idx][late].mean():.4f}   late  ffn: {ap_vals[ffn_idx][late].mean():.4f}')
    print('\nPer-path locality AP:')
    for k in path_keys:
        print(f'  {k:18s}: {locality_ap[k]:.4f}')

    print('\n== Single-path MaskCLIP text-alignment (zero-shot pixel accuracy vs GT) ==')
    print(f'conv         : {ta_vals[conv_idx].mean():.4f}')
    print(f'all attn avg : {ta_vals[attn_idx].mean():.4f}')
    print(f'all ffn  avg : {ta_vals[ffn_idx].mean():.4f}')
    print(f'early attn   : {ta_vals[attn_idx][early].mean():.4f}   early ffn: {ta_vals[ffn_idx][early].mean():.4f}')
    print(f'late  attn   : {ta_vals[attn_idx][late].mean():.4f}   late  ffn: {ta_vals[ffn_idx][late].mean():.4f}')
    print('\nPer-path text-alignment pixel accuracy:')
    for k in path_keys:
        print(f'  {k:18s}: {text_align[k]:.4f}')

    metrics = {
        'path_keys': path_keys,
        'depths': depths.tolist(),
        'highfreq': highfreq.tolist(),
        'l1_norm': l1_vals.tolist(),
        'locality_ap': ap_vals.tolist(),
        'text_align': ta_vals.tolist(),
    }
    with open(os.path.join(OUT_DIR, 'path_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'Saved: {OUT_DIR}/path_metrics.json')

    print(f'\nSaved: {OUT_DIR}/fourier_per_path_freq.png')
    print(f'Saved: {OUT_DIR}/fourier_path_depth.png (+ _combined.png)')
    print(f'Saved: {OUT_DIR}/l1_norm_path_depth.png (+ _combined.png)')
    print(f'Saved: {OUT_DIR}/locality_ap_path_depth.png (+ _combined.png)')
    print(f'Saved: {OUT_DIR}/text_align_path_depth.png (+ _combined.png)')


if __name__ == '__main__':
    main()
