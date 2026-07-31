#!/usr/bin/env python3
"""
benchmark_path_weight.py

GPU memory and forward-speed overhead of ProxyCLIP path weighting.

Measures 4 configurations × N crop sizes:
  1. Baseline          : no path decomposition (visual or text)
  2. + Visual weight   : visual paths stored, text standard forward
  3. + Text weight     : visual standard forward, text paths stored
  4. Visual + Text     : both visual and text paths stored

Usage (see run_benchmark.sh for convenience wrapper):
  CUDA_VISIBLE_DEVICES=0 python benchmark_path_weight.py \
      --model vitb16 \
      --vis-weights-json path_analysis_results/path_weight_search_unsup_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json \
      --text-weights-json path_analysis_results/path_weight_search_unsup_text_vitb16_k5_L34_r5_anneal7-5-0-0-0_n150.json \
      --crop-sizes 224,336,448 \
      --warmup 10 --n-runs 100
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import open_clip
from open_clip.transformer import VisionTransformer


# ─── helpers ──────────────────────────────────────────────────────────────────

def load_weights_json(path):
    """Load weights dict from JSON. Supports both flat {'weights': {...}}
    and nested {'objectives': {'<key>': {'weights': {...}}}} formats."""
    if path is None:
        return None
    d = json.load(open(path))
    if 'weights' in d:
        return d['weights']
    if 'objectives' in d:
        # take first objective key
        first = next(iter(d['objectives'].values()))
        return first['weights']
    raise ValueError(f"Cannot find 'weights' key in {path}")


def print_image_info(asset_dir, crop_size):
    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    imgs = sorted(f for f in os.listdir(asset_dir) if f.lower().endswith(exts))
    for fname in imgs:
        pil = Image.open(os.path.join(asset_dir, fname)).convert('RGB')
        w, h = pil.size
        scale = max(crop_size / w, crop_size / h)
        nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
        stride = crop_size // 2
        nx = max(0, nw - crop_size) // stride + 1
        ny = max(0, nh - crop_size) // stride + 1
        print(f'      {fname}: {w}×{h}  →  {nw}×{nh}  (crops≈{nx * ny})')


# ─── baseline visual forward (no paths dict) ──────────────────────────────────

def _vis_forward_no_paths(self, x, ex_feats=None, beta=1.2, gamma=3.0, clip_type='ProxyCLIP'):
    """Standard cumulative ViT forward without storing intermediate path tensors."""
    B, nc, w, h = x.shape
    x = self.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([open_clip.transformer._expand_token(
        self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
    if x.shape[1] != self.positional_embedding.shape[0]:
        x = x + self.interpolate_pos_encoding(x, w, h).to(x.dtype)
    else:
        x = x + self.positional_embedding.to(x.dtype)
    x = self.patch_dropout(x)
    x = self.ln_pre(x)
    x = x.permute(1, 0, 2)
    for blk in self.transformer.resblocks[:-1]:
        x_n = blk.ln_1(x)
        attn = blk.ls_1(blk.attention(q_x=x_n))
        x = x + attn + blk.ls_2(blk.mlp(blk.ln_2(x + attn)))
    # Last block: MaskCLIP-style (no external VFM needed for benchmarking)
    blk = self.transformer.resblocks[-1]
    x_n = blk.ln_1(x)
    x = x + blk.ls_1(blk.attention(q_x=x_n))
    x = blk.ln_2(x)
    x = x.permute(1, 0, 2)[:, 1:, :]  # (B, N_patches, D)
    return x


def set_vis_mode(model, use_paths):
    """Toggle path-storing vs standard forward for the visual encoder."""
    try:
        del model.visual.__dict__['forward']
    except KeyError:
        pass
    if not use_paths:
        model.visual.__dict__['forward'] = lambda *a, **kw: _vis_forward_no_paths(
            model.visual, *a, **kw)


# ─── measurement ──────────────────────────────────────────────────────────────

def measure(fn, device, warmup=10, n=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize(device)
    peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2

    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(n):
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize(device)
        times.append(t0.elapsed_time(t1))

    return peak_mb, float(np.mean(times)), float(np.std(times))


# ─── per-model benchmark ──────────────────────────────────────────────────────

CLIP_MODEL_MAP = {
    'vitb16':         ('ViT-B-16', 'openai', 16),
    'vitl14':         ('ViT-L-14', 'openai', 14),
    'vitb16_openclip':('ViT-B-16', 'laion2b_s34b_b88k', 16),
    'vitb16_metaclip':('ViT-B-16-quickgelu', 'metaclip_400m', 16),
}

CONFIGS = [
    ('Baseline',        False, False),
    ('+ Visual weight', True,  False),
    ('+ Text weight',   False, True),
    ('Vis + Text',      True,  True),
]


def run_benchmark(args):
    device = torch.device(f'cuda:{args.gpu}')
    crop_sizes = [int(c) for c in args.crop_sizes.split(',')]

    clip_name, pretrained, patch_size = CLIP_MODEL_MAP[args.model]
    vis_weights  = load_weights_json(args.vis_weights_json)
    text_weights = load_weights_json(args.text_weights_json)

    print(f'\n{"#" * 70}')
    print(f'# Model : {clip_name} ({pretrained})')
    print(f'# GPU   : cuda:{args.gpu}')
    print(f'# Crops : {crop_sizes}')
    print(f'# Warmup: {args.warmup}   Runs: {args.n_runs}')
    print(f'{"#" * 70}')

    if args.asset_dir and os.path.isdir(args.asset_dir):
        print(f'\nImages in {args.asset_dir}:')
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
        for fname in sorted(f for f in os.listdir(args.asset_dir) if f.lower().endswith(exts)):
            pil = Image.open(os.path.join(args.asset_dir, fname)).convert('RGB')
            print(f'  {fname}: {pil.size[0]}×{pil.size[1]}')

    print('\nLoading model...')
    model, _, _ = open_clip.create_model_and_transforms(
        clip_name, pretrained=pretrained, device=device)
    model = model.eval().half()
    model.visual.attn_type = 'maskedclip'   # last block needs no external VFM

    tokenizer = open_clip.get_tokenizer(clip_name)
    text_tok = tokenizer(['a photo of a dog']).to(device)

    all_results = {}

    for crop_size in crop_sizes:
        n_patches = (crop_size // patch_size) ** 2
        print(f'\n  {"=" * 68}')
        print(f'  Crop {crop_size}×{crop_size}  |  patches: {n_patches}  |  fp16  batch=1')
        print(f'  {"=" * 68}')
        if args.asset_dir and os.path.isdir(args.asset_dir):
            print_image_info(args.asset_dir, crop_size)

        crop = torch.randn(1, 3, crop_size, crop_size, device=device, dtype=torch.float16)

        results = []
        for name, use_vis, use_text in CONFIGS:

            # visual encoder mode
            if use_vis and vis_weights is not None:
                from open_clip.path_weight_policy import PathWeightPolicy
                n_layers = len(model.visual.transformer.resblocks) - 1
                model.visual.weight_policy = PathWeightPolicy(
                    'custom', n_layers=n_layers, weights=vis_weights)
                set_vis_mode(model, use_paths=True)
            else:
                model.visual.weight_policy = None
                set_vis_mode(model, use_paths=False)

            # text encoder mode
            if use_text and text_weights is not None:
                model.transformer.text_path_weights = dict(text_weights)
                model.transformer.active_text_paths = None
            else:
                model.transformer.text_path_weights = None
                model.transformer.active_text_paths = None

            def vis_fn():
                with torch.no_grad():
                    model.visual(crop)

            def text_fn():
                with torch.no_grad():
                    model.encode_text(text_tok)

            def full_fn():
                with torch.no_grad():
                    model.visual(crop)
                    model.encode_text(text_tok)

            vis_mem,  vis_t,  vis_std  = measure(vis_fn,  device, args.warmup, args.n_runs)
            text_mem, text_t, text_std = measure(text_fn, device, args.warmup, args.n_runs)
            full_mem, full_t, full_std = measure(full_fn, device, args.warmup, args.n_runs)

            results.append(dict(
                name=name,
                vis_t=vis_t,   vis_std=vis_std,   vis_mem=vis_mem,
                text_t=text_t, text_std=text_std, text_mem=text_mem,
                full_t=full_t, full_std=full_std, full_mem=full_mem,
            ))

        all_results[crop_size] = results
        base = results[0]

        hdr = (f'\n  {"Config":<20s}'
               f'  {"Vis(ms)":>12s}  {"ΔVis%":>6s}'
               f'  {"Text(ms)":>11s}  {"ΔText%":>6s}'
               f'  {"Full(ms)":>11s}  {"ΔFull%":>6s}'
               f'  {"Mem(MB)":>8s}  {"ΔMem%":>6s}')
        print(hdr)
        print('  ' + '-' * 100)
        for r in results:
            dv = r['vis_t']   - base['vis_t']
            dt = r['text_t']  - base['text_t']
            df = r['full_t']  - base['full_t']
            dm = r['full_mem']- base['full_mem']
            pv = dv / base['vis_t']    * 100
            pt = dt / base['text_t']   * 100
            pf = df / base['full_t']   * 100
            pm = dm / base['full_mem'] * 100
            print(f'  {r["name"]:<20s}'
                  f'  {r["vis_t"]:>6.2f}±{r["vis_std"]:.2f}  {pv:>+5.1f}%'
                  f'  {r["text_t"]:>6.2f}±{r["text_std"]:.2f}  {pt:>+5.1f}%'
                  f'  {r["full_t"]:>6.2f}±{r["full_std"]:.2f}  {pf:>+5.1f}%'
                  f'  {r["full_mem"]:>7.1f}  {pm:>+5.1f}%')

    # cross-crop summary
    print(f'\n  SUMMARY [{clip_name}]  —  Full forward (ms) / Peak Mem (MB) / Δ vs Baseline')
    print('  ' + '=' * 80)
    print(f'  {"Config":<20s}' + ''.join(f'  {str(c)+"×"+str(c):^24s}' for c in crop_sizes))
    print('  ' + '-' * 80)
    for i, (name, _, _) in enumerate(CONFIGS):
        row = f'  {name:<20s}'
        for c in crop_sizes:
            r    = all_results[c][i]
            base = all_results[c][0]
            pf   = (r['full_t']   - base['full_t'])   / base['full_t']   * 100
            pm   = (r['full_mem'] - base['full_mem'])  / base['full_mem'] * 100
            row += f'  {r["full_t"]:>5.2f}ms {r["full_mem"]:>6.1f}MB ({pf:>+4.1f}%/{pm:>+4.1f}%)'
        print(row)
    print('  ' + '=' * 80)

    del model
    torch.cuda.empty_cache()
    return all_results


# ─── argument parsing ─────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Benchmark ProxyCLIP path weighting overhead')
    p.add_argument('--model', default='vitb16',
                   choices=list(CLIP_MODEL_MAP.keys()),
                   help='CLIP backbone (default: vitb16)')
    p.add_argument('--gpu', type=int, default=0,
                   help='GPU index (default: 0)')
    p.add_argument('--crop-sizes', default='224,336,448',
                   help='Comma-separated crop sizes (default: 224,336,448)')
    p.add_argument('--vis-weights-json', default=None,
                   help='Path to visual path weights JSON')
    p.add_argument('--text-weights-json', default=None,
                   help='Path to text path weights JSON')
    p.add_argument('--asset-dir', default='assets',
                   help='Directory with sample images for resize info (default: assets)')
    p.add_argument('--warmup', type=int, default=10,
                   help='Warmup iterations (default: 10)')
    p.add_argument('--n-runs', type=int, default=100,
                   help='Timing iterations (default: 100)')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_benchmark(args)
