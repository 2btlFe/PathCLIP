#!/usr/bin/env python3
"""Spatial variance analysis of path deltas.

For each path delta δ_i^{type} (shape B×N×C), computes:
    Var_patch(δ) = mean over B,C of var over N (patch tokens)

High variance → spatially discriminative (object boundaries visible)
Low variance  → spatially uniform (no spatial information)

Validates two hypotheses:
1. Early path variance < middle path variance  (constraint 1 justification)
2. Late attn variance < late FFN variance in CLIP  (constraint 2 justification)
   vs. EVA02 where attn variance stays high  (explains model-specific pattern)
"""

import os, sys
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from collections import defaultdict

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/ProxyCLIP')
import open_clip
from open_clip.path_weight_policy import PathWeightPolicy

VOC_DIR  = '/workspace/ssd0/gilhan/VOCdevkit/VOC2012'
N_IMAGES = 200
CROP     = 336
BATCH    = 4

# ── Variance-capture policy ────────────────────────────────────────────────────
class VarianceCapturePolicy:
    """Drop-in weight_policy that records spatial variance and returns uniform weights."""
    proj_fn = None  # satisfies eval.py interface

    def __init__(self):
        self.log = defaultdict(list)   # path_name → [var_per_image, ...]

    def compute_weights(self, paths, text_features=None):
        with torch.no_grad():
            for k, delta in paths.items():
                # delta: (B, N, C)
                # spatial variance across N patch tokens, averaged over B and C
                var = delta.float().var(dim=1).mean().item()
                self.log[k].append(var)
        return {k: 1.0 for k in paths}   # uniform — no effect on output

    def mean_variance(self):
        return {k: float(np.mean(v)) for k, v in self.log.items()}


# ── Data loading ───────────────────────────────────────────────────────────────
def load_images(n=N_IMAGES):
    txt = os.path.join(VOC_DIR, 'ImageSets', 'Segmentation', 'val.txt')
    with open(txt) as f:
        names = [l.strip() for l in f][:n]

    tfm = transforms.Compose([
        transforms.Resize((CROP, CROP)),
        transforms.ToTensor(),
        transforms.Normalize([0.48145466, 0.4578275, 0.40821073],
                             [0.26862954, 0.26130258, 0.27577711]),
    ])
    imgs = []
    for name in names:
        p = os.path.join(VOC_DIR, 'JPEGImages', f'{name}.jpg')
        if os.path.exists(p):
            imgs.append(tfm(Image.open(p).convert('RGB')))
    print(f'Loaded {len(imgs)} images')
    return imgs


# ── Per-model analysis ────────────────────────────────────────────────────────
def analyze(model_type, pretrained, label, imgs):
    print(f'\n>>> {label}  ({model_type} / {pretrained})')
    model = open_clip.create_model(model_type, pretrained=pretrained, precision='fp16')
    model.eval().cuda()

    visual = model.visual
    visual.attn_type = 'csa'      # path-decomposition mode (no VFM needed)
    visual.active_paths = None    # use all paths

    capture = VarianceCapturePolicy()
    visual.weight_policy = capture
    visual.text_features_for_policy = None

    with torch.no_grad():
        for i in range(0, len(imgs), BATCH):
            batch = torch.stack(imgs[i:i+BATCH]).cuda().half()
            try:
                model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
            except Exception as e:
                print(f'  batch {i}: {e}')

    del model
    torch.cuda.empty_cache()
    return capture.mean_variance()


# ── Pretty-print ──────────────────────────────────────────────────────────────
def bar(v, max_v, width=30):
    n = int(v / max_v * width)
    return '█' * n + '░' * (width - n)

def print_table(all_results, labels):
    path_order = ['conv'] + [f'Layer_{i}_{t}' for i in range(12) for t in ['attn', 'ffn']]
    path_order = [k for k in path_order if any(k in r for r in all_results)]

    max_v = max(v for r in all_results for v in r.values())

    # Header
    print(f'\n{"Path":22s}', end='')
    for lbl in labels:
        print(f'{lbl:>14s}', end='')
    print(f'  {"(OpenAI)":>10s}')
    print('─' * (22 + 14 * len(labels) + 12))

    for k in path_order:
        depth_tag = ''
        if k == 'conv':
            depth_tag = '[early]'
        elif any(k == f'Layer_{i}_{t}' for i in range(4) for t in ['attn','ffn']):
            depth_tag = '[early]'
        elif any(k == f'Layer_{i}_{t}' for i in range(4,8) for t in ['attn','ffn']):
            depth_tag = '[middle]'
        else:
            depth_tag = '[late]'

        print(f'{k:22s}', end='')
        vals = [r.get(k) for r in all_results]
        for v in vals:
            print(f'{v:14.5f}' if v is not None else f'{"N/A":>14s}', end='')
        # bar for first model
        if vals[0] is not None:
            print(f'  {bar(vals[0], max_v, 20)} {depth_tag}')
        else:
            print()

    # Summary: early / middle / late averages
    print('\n── Average by depth region ──────────────────────────────────────')
    print(f'{"Region":12s}', end='')
    for lbl in labels:
        print(f'{lbl:>14s}', end='')
    print()

    regions = {
        'early (0-3)': [f'Layer_{i}_{t}' for i in range(4) for t in ['attn','ffn']],
        'middle(4-7)': [f'Layer_{i}_{t}' for i in range(4,8) for t in ['attn','ffn']],
        'late  (8-11)': [f'Layer_{i}_{t}' for i in range(8,12) for t in ['attn','ffn']],
    }
    for rname, keys in regions.items():
        print(f'{rname:12s}', end='')
        for r in all_results:
            vs = [r[k] for k in keys if k in r]
            print(f'{np.mean(vs):14.5f}' if vs else f'{"N/A":>14s}', end='')
        print()

    # attn vs ffn summary per model
    print('\n── Attn vs FFN average variance ────────────────────────────────')
    print(f'{"Type":12s}', end='')
    for lbl in labels:
        print(f'{lbl:>14s}', end='')
    print()
    for t in ['attn', 'ffn']:
        keys = [f'Layer_{i}_{t}' for i in range(12)]
        print(f'all {t:6s}  ', end='')
        for r in all_results:
            vs = [r[k] for k in keys if k in r]
            print(f'{np.mean(vs):14.5f}' if vs else f'{"N/A":>14s}', end='')
        print()
    for t in ['attn', 'ffn']:
        keys = [f'Layer_{i}_{t}' for i in range(8, 12)]
        print(f'late {t:5s}  ', end='')
        for r in all_results:
            vs = [r[k] for k in keys if k in r]
            print(f'{np.mean(vs):14.5f}' if vs else f'{"N/A":>14s}', end='')
        print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    imgs = load_images()

    MODELS = [
        ('ViT-B/16',     'openai',              'OpenAI CLIP'),
        ('ViT-B-16',     'laion2b_s34b_b88k',   'OpenCLIP'),
        ('ViT-B-16-quickgelu', 'metaclip_fullcc', 'MetaCLIP'),
        ('EVA02-B-16',   'merged2b_s8b_b131k',  'EVA02'),
    ]

    all_results = []
    labels = []
    for model_type, pretrained, label in MODELS:
        r = analyze(model_type, pretrained, label, imgs)
        all_results.append(r)
        labels.append(label)

    print('\n\n══════════════════════════════════════════════════════════════')
    print('  SPATIAL VARIANCE OF PATH DELTAS  (averaged over 200 images)')
    print('══════════════════════════════════════════════════════════════')
    print_table(all_results, labels)
