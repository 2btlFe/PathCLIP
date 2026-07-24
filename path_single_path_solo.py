#!/usr/bin/env python3
"""
path_single_path_solo.py

VISION single-path SOLO contribution: for each path i, evaluate the value
functions with ONLY that path active (weight=1.0) and EVERY OTHER path fully
OFF (weight=0.0) -- i.e. v({i}), the singleton-coalition value in Shapley
terms. This is different from path_local_ig.py / path_shapley.py's marginal
"drop from a full/near-full coalition" framing (v(N) - v(N\{i}) or a partial
1.0->0.5 attenuation of one path against a baseline=1 background) -- here
every OTHER path is silenced, isolating what that ONE path can achieve on
its own.

Two value functions (background EXCLUDED from both, same convention as
path_shapley.py):
  v_locality(i)  = foreground IoU using ONLY path i's reconstructed patch
                   embeddings (with-background text prototypes).
  v_alignment(i) = MaskCLIP pixel accuracy using ONLY path i (no-background
                   text prototypes).

Also reports v_empty (all paths off) and v_full (all paths on, baseline)
for reference/context.

Usage:
  python path_single_path_solo.py --model vitb16 --dataset-size 300 --n-images 24
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from imagenet_s_utils import build_classes
from path_shapley import encode_classes, foreground_iou, pixel_acc_ratio

MODELS = pa.MODELS
BATCH  = pa.BATCH
DEVICE = pa.DEVICE


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}\n  {model_key} | VISION single-path SOLO | ImageNet-S{dataset_size} '
          f'| n_images={n_images}\n{"="*65}')

    print('[1/4] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/4] Loading CLIP + text prototypes ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    tf_withbg = encode_classes(model, tokenizer, classes_withbg)
    tf_nobg = encode_classes(model, tokenizer, classes_nobg)

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)
    n_paths = len(path_keys)
    print(f'  n_vis_blocks={n_vis_all}  n_paths={n_paths}')

    print('[3/4] Capturing paths ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].cpu())
        if (b0 // BATCH) % 5 == 0 or b1 == N:
            print(f'  CAP {b1}/{N}')
    gpu_paths = {k: torch.cat(v, dim=1).to(DEVICE) for k, v in all_paths.items()}
    D_internal = gpu_paths[path_keys[0]].shape[-1]
    n_patch = gpu_paths[path_keys[0]].shape[0]

    def evaluate(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_withbg = pa.run_maskclip(visual, full, tf_withbg)
        logits_nobg = pa.run_maskclip(visual, full, tf_nobg)
        v_loc = foreground_iou(logits_withbg, masks_locality)
        v_align = pixel_acc_ratio(logits_nobg, masks_clip)
        return v_loc, v_align

    print('[4/4] v(empty), v(full), v({i}) for every path i ...')
    zero_sum = torch.zeros((n_patch, N, D_internal), dtype=torch.float32, device=DEVICE)
    v0_loc, v0_align = evaluate(zero_sum)
    full_sum = sum(gpu_paths[k].float() for k in path_keys)
    vfull_loc, vfull_align = evaluate(full_sum)
    print(f'  v_empty: loc={v0_loc:.4f} align={v0_align:.4f}   v_full: loc={vfull_loc:.4f} align={vfull_align:.4f}')

    solo_loc, solo_align = {}, {}
    for k in path_keys:
        v_loc, v_align = evaluate(gpu_paths[k].float())
        solo_loc[k] = v_loc
        solo_align[k] = v_align
        print(f'  {k:16s} solo_locality={v_loc:.5f}  solo_alignment={v_align:.5f}')

    result = {
        '_n_images': N, '_dataset_size': dataset_size,
        'v_empty_locality': v0_loc, 'v_empty_alignment': v0_align,
        'v_full_locality': vfull_loc, 'v_full_alignment': vfull_align,
        'path_keys': path_keys,
        'solo_locality': solo_loc, 'solo_alignment': solo_align,
    }
    out_path = os.path.join(out_dir, f'path_single_path_solo_{model_key}_s{dataset_size}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()
    analyze(args.model, args.out_dir, args.dataset_size, args.n_images)
