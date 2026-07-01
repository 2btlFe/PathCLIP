#!/usr/bin/env python3
"""Comprehensive per-path analysis:

1. AP  : how well each path delta detects foreground objects
         (GT mask → patch labels → cosine-sim score → Average Precision)
2. Norm: mean L1 and L2 norms of path deltas
3. Freq: high-frequency power ratio via 2D-FFT
         (following "How do ViTs work?" – xxxnell/how-do-vits-work)
"""

import os, sys, math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from collections import defaultdict
from sklearn.metrics import average_precision_score

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import open_clip

# ── Config ─────────────────────────────────────────────────────────────────────
VOC_DIR   = '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012'
N_IMAGES  = 300
CROP      = 224
PATCH     = 16
GRID      = CROP // PATCH          # 14
BATCH     = 4
DEVICE    = 'cuda'

BACKBONES = {
    'openai':   ('ViT-B/16',          'openai'),
    'openclip': ('ViT-B-16',          'laion2b_s34b_b88k'),
    'metaclip': ('ViT-B-16-quickgelu','metaclip_fullcc'),
    'eva02':    ('EVA02-B-16',        'merged2b_s8b_b131k'),
}

# ── Capture policy ────────────────────────────────────────────────────────────
class PathCapture:
    """Records path deltas (raw tensors) and returns uniform weights.

    open_clip's own VisionTransformer (openai/openclip/metaclip backbones) builds
    paths in LND format (L, B, D) — needs permute to BLD before storing.
    timm-backed backbones (eva02) build paths already in BND format (B, N, D).
    """
    proj_fn = None
    def __init__(self, fmt='LND'):
        self.deltas = defaultdict(list)   # path → [(B,N,C), ...]
        self.fmt = fmt

    def compute_weights(self, paths, text_features=None):
        with torch.no_grad():
            for k, v in paths.items():
                stored = v.permute(1, 0, 2) if self.fmt == 'LND' else v
                self.deltas[k].append(stored.detach().cpu().half())
        return {k: 1.0 for k in paths}


# ── Data ──────────────────────────────────────────────────────────────────────
def load_data(n=N_IMAGES):
    # Try standard VOC layout first, fall back to flat layout
    txt = os.path.join(VOC_DIR, 'ImageSets', 'Segmentation', 'val.txt')
    if not os.path.exists(txt):
        txt = os.path.join(VOC_DIR, 'val.txt')
    with open(txt) as f:
        names = [l.strip() for l in f][:n]

    img_tfm = transforms.Compose([
        transforms.Resize((CROP, CROP)),
        transforms.ToTensor(),
        transforms.Normalize([0.48145466,0.4578275,0.40821073],
                             [0.26862954,0.26130258,0.27577711]),
    ])
    mask_tfm = transforms.Compose([
        transforms.Resize((GRID, GRID), interpolation=Image.NEAREST),
    ])

    imgs, masks = [], []
    for name in names:
        ip = os.path.join(VOC_DIR, 'JPEGImages',          f'{name}.jpg')
        mp = os.path.join(VOC_DIR, 'SegmentationClass',   f'{name}.png')
        if not (os.path.exists(ip) and os.path.exists(mp)):
            continue
        imgs.append(img_tfm(Image.open(ip).convert('RGB')))
        m = np.array(mask_tfm(Image.open(mp)))   # (14,14) values 0-20,255
        masks.append(m)
    print(f'Loaded {len(imgs)} images')
    return imgs, masks


# ── Text embeddings ───────────────────────────────────────────────────────────
@torch.no_grad()
def get_text_feats(model, tokenizer):
    texts = []
    for cls in VOC_CLASSES:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        texts.append(model.encode_text(toks).mean(0))
    feats = torch.stack(texts)                 # (20, D)
    return F.normalize(feats.float(), dim=-1)


# ── Frequency helpers (xxxnell / "How do ViTs work?") ─────────────────────────
def high_freq_ratio(delta_spatial):
    """
    delta_spatial: (B, C, H, W)
    Returns scalar: mean fraction of spectral energy in high-frequency region.
    High-freq = outside circle of radius floor(min(H,W)/2 * 0.5) in freq domain.
    """
    B, C, H, W = delta_spatial.shape
    # 2D FFT over spatial dims
    f = torch.fft.fft2(delta_spatial.float())
    power = f.abs().pow(2)                     # (B, C, H, W)

    # Build frequency radius mask
    fy = torch.fft.fftfreq(H).view(H, 1).expand(H, W)
    fx = torch.fft.fftfreq(W).view(1, W).expand(H, W)
    r  = (fx.pow(2) + fy.pow(2)).sqrt()       # (H, W) in [0, ~0.71]
    cutoff = 0.25                              # low-freq: r < 0.25 Nyquist
    high_mask = (r >= cutoff).to(power.device)

    total_power = power.sum(dim=(-2,-1))       # (B, C)
    high_power  = (power * high_mask).sum(dim=(-2,-1))
    ratio = (high_power / (total_power + 1e-8)).mean().item()
    return ratio


def radial_spectrum(delta_spatial):
    """
    Returns mean power per radial frequency bin (normalised).
    delta_spatial: (B, C, H, W)
    """
    B, C, H, W = delta_spatial.shape
    f = torch.fft.fft2(delta_spatial.float())
    power = f.abs().pow(2).mean(dim=(0,1))     # (H, W)

    H2, W2 = H//2, W//2
    power_shifted = torch.fft.fftshift(power)

    n_bins = min(H2, W2)
    bins = torch.zeros(n_bins)
    counts = torch.zeros(n_bins)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    r = ((yy - H//2).float().pow(2) + (xx - W//2).float().pow(2)).sqrt()
    for i in range(n_bins):
        mask = (r >= i) & (r < i+1)
        if mask.sum() > 0:
            bins[i]   = power_shifted[mask].mean().item()
            counts[i] = mask.sum().item()
    return bins


# ── Main analysis ─────────────────────────────────────────────────────────────
@torch.no_grad()
def analyze(imgs, masks, backbone='openai'):
    """
    Returns dict:
      { path_key: {'ap': float, 'l1': float, 'l2': float,
                   'hf_ratio': float, 'spectrum': tensor} }
    """
    model_type, pretrained = BACKBONES[backbone]
    model = open_clip.create_model(model_type, pretrained=pretrained,
                                   precision='fp16')
    model.eval().to(DEVICE)
    visual = model.visual
    visual.attn_type = 'csa'
    visual.active_paths = None

    capture = PathCapture(fmt='BND' if backbone == 'eva02' else 'LND')
    visual.weight_policy = capture
    visual.text_features_for_policy = None

    for i in range(0, len(imgs), BATCH):
        batch = torch.stack(imgs[i:i+BATCH]).to(DEVICE).half()
        try:
            model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        except Exception as e:
            print(f'  batch {i}: {e}')

    # Aggregate per-path statistics
    results = {}
    path_keys = list(capture.deltas.keys())

    # AP: accumulate scores + labels across all images/patches
    # Build patch-level GT class labels per image  (value 0=bg, 1-20=class, 255=ignore)
    mask_arrays = [m.ravel().astype(np.int32) for m in masks]  # list of (196,)

    print('Computing self-similarity AP per path ...')
    ap_scores = {}
    for k in path_keys:
        batches = capture.deltas[k]            # list of (B, N, C) half tensors
        all_deltas = torch.cat(batches, dim=0) # (N_images, N_tok, C)

        # Exclude CLS token (index 0), keep patch tokens
        patch_delta = all_deltas[:, 1:, :]    # (N_images, 196, C)
        N_img, N_patch, C = patch_delta.shape

        # -- Self-similarity AP --
        # For each image: compute (196×196) cosine-similarity matrix.
        # For each foreground query patch j:
        #   scores  = sim[j, :]  (196 values)
        #   labels  = 1 if same GT class AND target is foreground, else 0
        # Exclude ignore (255) from both queries and targets.
        # AP = mean over all valid query patches and images.
        per_image_aps = []
        d = patch_delta.float().to(DEVICE)     # (N_images, 196, C)
        d_norm = F.normalize(d, dim=-1)        # (N_images, 196, C)

        for n in range(N_img):
            feat = d_norm[n]                   # (196, C)
            sim_mat = feat @ feat.T            # (196, 196)
            lbl = mask_arrays[n]               # (196,)

            # Valid patches: not ignore (255)
            valid = lbl != 255
            # Foreground query patches: class > 0 and valid
            queries = np.where(valid & (lbl > 0))[0]
            if len(queries) == 0:
                continue

            scores_n  = sim_mat.cpu().numpy()  # (196, 196)
            image_aps = []
            for q in queries:
                # Positive: same class, valid, != query itself
                pos_mask = (lbl == lbl[q]) & valid
                pos_mask[q] = False            # exclude self
                neg_mask = (lbl != lbl[q]) & valid

                # Need at least one positive and one negative
                if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                    continue

                keep = pos_mask | neg_mask
                sc = scores_n[q][keep]
                lb = pos_mask[keep].astype(int)
                if lb.sum() == 0:
                    continue
                image_aps.append(average_precision_score(lb, sc))

            if image_aps:
                per_image_aps.append(np.mean(image_aps))

        ap = float(np.mean(per_image_aps)) if per_image_aps else 0.0
        ap_scores[k] = ap

        # -- Norms --
        delta_f = patch_delta.float()          # (N,196,C)  already defined above
        l1 = delta_f.abs().mean().item()
        l2 = delta_f.norm(dim=-1).mean().item()

        # -- Frequency --
        # Reshape patch tokens to spatial grid (N,C,14,14)
        spatial = delta_f.permute(0,2,1).reshape(N_img, C, GRID, GRID)
        # Use a chunk to save memory
        chunk = min(32, N_img)
        hf = high_freq_ratio(spatial[:chunk])
        spec = radial_spectrum(spatial[:chunk])

        results[k] = {
            'ap':       ap,
            'l1':       l1,
            'l2':       l2,
            'hf_ratio': hf,
            'spectrum': spec,
        }
        print(f'  {k:22s}  AP={ap:.4f}  L1={l1:.5f}  L2={l2:.5f}  HF={hf:.4f}')
        d = d.cpu(); torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()

    # Save scalar results for later re-use
    import json
    save = {k: {m: v for m, v in r.items() if m != 'spectrum'} for k, r in results.items()}
    save.update({k: {**save[k], 'spectrum': results[k]['spectrum'].tolist()} for k in save})
    with open(f'exp_results/path_analysis_results_{backbone}.json', 'w') as f:
        json.dump(save, f, indent=2)

    return results


# ── Report ────────────────────────────────────────────────────────────────────
def print_report(results, backbone='openai'):
    n_layers = max((int(k.split('_')[1]) for k in results if k.startswith('Layer_')),
                   default=-1) + 1
    keys = ['conv'] + [f'Layer_{i}_{t}' for i in range(n_layers)
                       for t in ['attn','ffn']]
    keys = [k for k in keys if k in results]

    third = max(1, n_layers // 3)
    early_idx  = range(0, third)
    middle_idx = range(third, 2 * third)
    late_idx   = range(2 * third, n_layers)

    W = 95
    print('\n' + '═'*W)
    print(f'  PER-PATH ANALYSIS  ({backbone}, VOC21 val, 300 images)')
    print('═'*W)
    print(f'{"Path":22s}  {"AP (↑)":>8s}  {"L1":>8s}  {"L2":>8s}  {"HF-ratio":>9s}  Region')
    print('─'*W)

    region_of = {}
    for i in early_idx:
        region_of[f'Layer_{i}_attn'] = 'early '
        region_of[f'Layer_{i}_ffn']  = 'early '
    for i in middle_idx:
        region_of[f'Layer_{i}_attn'] = 'middle'
        region_of[f'Layer_{i}_ffn']  = 'middle'
    for i in late_idx:
        region_of[f'Layer_{i}_attn'] = 'late  '
        region_of[f'Layer_{i}_ffn']  = 'late  '

    prev_region = None
    for k in keys:
        r = results[k]
        reg = region_of.get(k, 'conv  ')
        if reg != prev_region:
            if prev_region is not None:
                print('─'*W)
            prev_region = reg
        ptype = 'attn' if k.endswith('_attn') else ('ffn ' if k.endswith('_ffn') else 'conv')
        print(f'{k:22s}  {r["ap"]:8.4f}  {r["l1"]:8.5f}  {r["l2"]:8.5f}  '
              f'{r["hf_ratio"]:9.4f}  [{reg}|{ptype}]')

    # Region × Type breakdown
    print('\n' + '═'*W)
    print('  REGION × TYPE AVERAGES')
    print('═'*W)
    print(f'{"Group":18s}  {"AP (↑)":>8s}  {"L1":>8s}  {"L2":>8s}  {"HF-ratio":>9s}')
    print('─'*W)

    region_defs = [
        ('early',  early_idx),
        ('middle', middle_idx),
        ('late',   late_idx),
    ]
    for rname, ridx in region_defs:
        for t in ['attn', 'ffn']:
            group_keys = [f'Layer_{i}_{t}' for i in ridx if f'Layer_{i}_{t}' in results]
            if not group_keys:
                continue
            ap = np.mean([results[k]['ap']       for k in group_keys])
            l1 = np.mean([results[k]['l1']       for k in group_keys])
            l2 = np.mean([results[k]['l2']       for k in group_keys])
            hf = np.mean([results[k]['hf_ratio'] for k in group_keys])
            label = f'{rname}_{t}'
            print(f'{label:18s}  {ap:8.4f}  {l1:8.5f}  {l2:8.5f}  {hf:9.4f}')
        print('─'*W)

    # Overall attn vs ffn
    print(f'\n{"all_attn":18s}', end='')
    for metric in ['ap', 'l1', 'l2', 'hf_ratio']:
        tks = [k for k in keys if k.endswith('_attn')]
        print(f'  {np.mean([results[k][metric] for k in tks]):8.4f}', end='')
    print()
    print(f'{"all_ffn":18s}', end='')
    for metric in ['ap', 'l1', 'l2', 'hf_ratio']:
        tks = [k for k in keys if k.endswith('_ffn')]
        print(f'  {np.mean([results[k][metric] for k in tks]):8.4f}', end='')
    print()

    # Save spectra
    import json
    spec_data = {k: results[k]['spectrum'].tolist() for k in keys}
    with open(f'exp_results/path_spectra_{backbone}.json', 'w') as f:
        json.dump(spec_data, f)
    print(f'\nResults saved to exp_results/path_analysis_results_{backbone}.json')


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys, json, argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--backbone', default='openai', choices=list(BACKBONES.keys()))
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()

    os.makedirs('exp_results', exist_ok=True)

    saved = f'exp_results/path_analysis_results_{args.backbone}.json'
    if args.report_only and os.path.exists(saved):
        with open(saved) as f:
            raw = json.load(f)
        results = {k: {**v, 'spectrum': torch.tensor(v['spectrum'])} for k, v in raw.items()}
        print_report(results, backbone=args.backbone)
    else:
        imgs, masks = load_data()
        results = analyze(imgs, masks, backbone=args.backbone)
        print_report(results, backbone=args.backbone)
