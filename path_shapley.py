#!/usr/bin/env python3
"""
path_shapley.py

Monte Carlo Shapley values for visual paths on ImageNet-S (background-excluded
for the value functions' scope, per-image foreground-only), CLIP ViT-B/16,
ViT-L/14, ViT-H/14.

Two value functions per coalition S (subset of paths, rest zeroed out):
  v_locality(S)  = mean per-image foreground IoU, WITH a 'background' text
                   prompt among the candidates (mirrors path_analysis.py's
                   masks_locality convention: every image has exactly one
                   foreground synset, so "foreground IoU" is simply IoU of
                   (argmax == that image's own class) vs its GT mask).
  v_alignment(S) = MaskCLIP pixel accuracy, background EXCLUDED (no
                   'background' prompt, only foreground-class prompts,
                   scored only on foreground GT pixels) -- this is exactly
                   path_analysis.py's existing text-alignment metric.

Both come from ONE last-block MaskCLIP-style forward per coalition (the same
reconstructed patch embeddings are compared against two different text-
prototype sets), so the incremental-permutation trick below needs only
N_paths+1 "last block" forwards per permutation (not a full encoder re-run):
paths are captured ONCE up front (like path_interactions.py), then for each
Monte Carlo permutation we walk paths in a random order, maintaining a
running cumulative sum and evaluating both value functions after each
addition. Marginal contribution of a path = value after adding it minus
value before. Averaging that marginal contribution over K permutations is
the standard Monte Carlo Shapley value estimator.

Usage:
  python path_shapley.py --model vitb16 --dataset-size 300 --n-images 24 --n-perms 100
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from imagenet_s_utils import build_classes

MODELS    = pa.MODELS
TEMPLATES = pa.TEMPLATES
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE


def encode_classes(model, tokenizer, classes):
    feats = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    return torch.stack(feats).to(DEVICE)


def foreground_iou(logits, masks_locality):
    """
    logits: (B, N_patch, n_fg+1) WITH-background logits (argmax may predict
            'background', index 0).
    masks_locality: list of B (H,W) numpy arrays, 0=bg, 1..n_fg=fg (that
            image's own class), 255=ignore. Every image has at most one
            nonzero, non-255 label value.
    Returns mean per-image foreground IoU (images with no valid fg pixels
    are skipped, matching path_analysis.py's Locality AP convention).
    """
    preds = logits.argmax(dim=-1).cpu().numpy()
    ious = []
    for b, gt in enumerate(masks_locality):
        gt_flat = gt.ravel()
        valid = gt_flat != 255
        fg_vals = np.unique(gt_flat[valid])
        fg_vals = fg_vals[fg_vals != 0]
        if len(fg_vals) == 0:
            continue
        cls = int(fg_vals[0])
        gt_fg = (gt_flat == cls) & valid
        pred_fg = (preds[b] == cls) & valid
        inter = int((gt_fg & pred_fg).sum())
        union = int((gt_fg | pred_fg).sum())
        if union == 0:
            continue
        ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def pixel_acc_ratio(logits, masks):
    c, t = pa.pixel_acc(logits, masks)
    return c / t if t > 0 else 0.0


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300,
            n_images=24, n_perms=100, seed=0):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    rng = np.random.RandomState(seed)

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  '
          f'n_images={n_images}  n_perms={n_perms}')
    print(f'{"="*65}')

    print('[1/5] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    # include_background=False -> masks_clip is no-bg labeled, masks_locality
    # is always with-bg labeled -- gives us both conventions from one call.
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/5] Loading CLIP + text prototypes ...')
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
    print(f'  n_vis_blocks={n_vis_all}  n_paths={n_paths}  '
          f'evaluations={n_perms}*{n_paths}+1={n_perms*n_paths+1}')

    print('[3/5] Capturing paths ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].cpu())   # drop CLS row, keep LND
        if (b0 // BATCH) % 5 == 0 or b1 == N:
            print(f'  CAP {b1}/{N}')
    for k in path_keys:
        all_paths[k] = all_paths[k]  # list of (N_patch, batch, D) CPU fp16 chunks
    # concat into single (N_patch, N, D) fp16 tensors, then move to GPU once
    gpu_paths = {}
    for k in path_keys:
        full = torch.cat(all_paths[k], dim=1).to(DEVICE)   # (N_patch, N, D) fp16
        gpu_paths[k] = full
    D_internal = gpu_paths[path_keys[0]].shape[-1]
    n_patch = gpu_paths[path_keys[0]].shape[0]

    def evaluate(cumsum_fp32):
        """cumsum_fp32: (N_patch, N, D) fp32 GPU. Returns (v_locality, v_alignment)."""
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)   # (N_tok, N, D)
        logits_withbg = pa.run_maskclip(visual, full, tf_withbg)
        logits_nobg = pa.run_maskclip(visual, full, tf_nobg)
        v_loc = foreground_iou(logits_withbg, masks_locality)
        v_align = pixel_acc_ratio(logits_nobg, masks_clip)
        return v_loc, v_align

    print('[4/5] v(empty coalition) ...')
    zero_sum = torch.zeros((n_patch, N, D_internal), dtype=torch.float32, device=DEVICE)
    v0_loc, v0_align = evaluate(zero_sum)
    print(f'  v_locality(empty)={v0_loc:.4f}  v_alignment(empty)={v0_align:.4f}')

    print(f'[5/5] {n_perms} Monte Carlo permutations ...')
    shapley_loc = {k: 0.0 for k in path_keys}
    shapley_align = {k: 0.0 for k in path_keys}
    v_full_loc_check, v_full_align_check = [], []

    for p in range(n_perms):
        perm = path_keys.copy()
        rng.shuffle(perm)
        cumsum = torch.zeros((n_patch, N, D_internal), dtype=torch.float32, device=DEVICE)
        prev_loc, prev_align = v0_loc, v0_align
        for key in perm:
            cumsum = cumsum + gpu_paths[key].float()
            cur_loc, cur_align = evaluate(cumsum)
            shapley_loc[key] += (cur_loc - prev_loc)
            shapley_align[key] += (cur_align - prev_align)
            prev_loc, prev_align = cur_loc, cur_align
        v_full_loc_check.append(prev_loc)
        v_full_align_check.append(prev_align)
        if (p + 1) % 10 == 0 or p == n_perms - 1:
            print(f'  PERM {p+1}/{n_perms}  (last full-set v_loc={prev_loc:.4f} v_align={prev_align:.4f})')

    for k in path_keys:
        shapley_loc[k] /= n_perms
        shapley_align[k] /= n_perms

    # sanity check: sum of Shapley values should equal v(full) - v(empty) (efficiency axiom)
    v_full_loc_mean = float(np.mean(v_full_loc_check))
    v_full_align_mean = float(np.mean(v_full_align_check))
    sum_shap_loc = sum(shapley_loc.values())
    sum_shap_align = sum(shapley_align.values())
    print(f'\n  [sanity] sum(shapley_loc)={sum_shap_loc:.4f}  vs  v(full)-v(empty)={v_full_loc_mean - v0_loc:.4f}')
    print(f'  [sanity] sum(shapley_align)={sum_shap_align:.4f}  vs  v(full)-v(empty)={v_full_align_mean - v0_align:.4f}')

    result = {
        '_n_images': N,
        '_n_perms': n_perms,
        '_v_empty_locality': v0_loc,
        '_v_empty_alignment': v0_align,
        '_v_full_locality': v_full_loc_mean,
        '_v_full_alignment': v_full_align_mean,
        'path_keys': path_keys,
        'shapley_locality': shapley_loc,
        'shapley_alignment': shapley_align,
    }
    out_path = os.path.join(out_dir, f'path_shapley_{model_key}_s{dataset_size}_k{n_perms}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--n-perms', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size,
            n_images=args.n_images, n_perms=args.n_perms, seed=args.seed)
