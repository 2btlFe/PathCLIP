#!/usr/bin/env python3
"""
path_conditional_importance_continuous.py

Stage 2 of the Conditional Path Importance pilot: continuous extension of
path_conditional_importance_exhaustive.py's binary {0,1}^4 corners.

Instead of only the 16 exhaustive binary corners, sample M configurations
w_-i ~ Latin Hypercube over [0,1]^|P| for the focal path set P (default:
Layer_8_attn, Layer_9_attn, Layer_10_attn, Layer_10_ffn), and at each
sampled point compute a LOCAL finite-difference sensitivity for each focal
path i (holding every other focal path -- and every non-focal path -- at
its sampled/baseline value):

  C_i^local(w) = [S(w_i - delta, w_-i) - S(w_i + delta, w_-i)] / (2*delta)

This is a genuine black-box (non-gradient) local sensitivity on the actual
discrete mIoU/alignment response surface (not a differentiable surrogate),
matching the user's specification. Aggregating C_i^local(w) over the M
samples gives:

  mean_i = E[C_i^local]      -- average suppression benefit
  std_i  = Std[C_i^local]    -- sensitivity to other paths' configuration
  p_i    = P(C_i^local > 0)  -- fraction of realistic configurations where
                                suppressing path i helps

Also supports restricting the sampling range (e.g. Uniform(0.5, 1) instead
of the full [0,1], matching the "realistic deployment range" suggestion).

Works for BOTH the real segmentation datasets (VOC21/Cityscapes/etc, via
--dataset) AND ImageNet-S300 (via --dataset imagenet_s), using the same
underlying mIoU value function for a fair, direct comparison across
dataset TYPES (single-object ImageNet-S vs multi-object real datasets).

Usage:
  python path_conditional_importance_continuous.py --model vitb16 --dataset voc21 \
      --n-images 24 --n-samples 150 --range-lo 0.0 --range-hi 1.0
  python path_conditional_importance_continuous.py --model vitb16 --dataset imagenet_s \
      --n-images 24 --n-samples 150
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
from path_interaction_surface_optimize import setup as setup_realdata
from path_interaction_surface_optimize import DATASETS as REALDATA_DATASETS
from realdata_common import mean_iou, pixel_acc
from imagenet_s_utils import build_classes

MODELS = pa.MODELS
BATCH  = pa.BATCH
DEVICE = pa.DEVICE

FOCAL_PATHS = ['Layer_8_attn', 'Layer_9_attn', 'Layer_10_attn', 'Layer_10_ffn']


def setup_imagenet_s(model_key, n_images, dataset_size=300):
    """Mirrors path_interaction_surface_optimize.setup()'s return signature
    (path_keys, gpu_paths, base_sum, evaluate) but for ImageNet-S300 instead
    of a real multi-object dataset -- lets the SAME sampling/finite-diff
    logic below run on either dataset TYPE unmodified."""
    import open_clip

    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    wnids, classes_withbg = build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    @torch.no_grad()
    def encode_classes(classes):
        import torch.nn.functional as F
        feats = []
        for cls in classes:
            toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
            f = model.encode_text(toks).float()
            feats.append(F.normalize(f.mean(0), dim=-1))
        return torch.stack(feats).to(DEVICE)

    tf_withbg = encode_classes(classes_withbg)
    tf_nobg = encode_classes(classes_nobg)

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)

    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    def evaluate(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_withbg = pa.run_maskclip(visual, full, tf_withbg)
        logits_nobg = pa.run_maskclip(visual, full, tf_nobg)
        v_miou = mean_iou(logits_withbg, masks_locality, n_classes_withbg, ignore_index=255)
        c, t = pixel_acc(logits_nobg, masks_clip, ignore_index=255)
        v_align = c / t if t > 0 else 0.0
        return v_miou, v_align

    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    return path_keys, gpu_paths, base_sum, evaluate


def run_continuous(model_key, dataset_key, n_images, n_samples, out_dir, focal_paths=FOCAL_PATHS,
                    range_lo=0.0, range_hi=1.0, delta=0.05, seed=0):
    if dataset_key == 'imagenet_s':
        path_keys, gpu_paths, base_sum, evaluate = setup_imagenet_s(model_key, n_images)
    else:
        path_keys, gpu_paths, base_sum, evaluate = setup_realdata(model_key, dataset_key, n_images)

    all_paths_mode = focal_paths is None
    if all_paths_mode:
        focal_paths = path_keys  # ALL paths (conv + every layer's attn/ffn)

    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | continuous conditional importance '
          f'(M={n_samples}, P={len(focal_paths)} paths, range=[{range_lo},{range_hi}], delta={delta})\n{"="*65}')

    deltas = {k: gpu_paths[k].float() for k in focal_paths}
    P = len(focal_paths)

    from scipy.stats import qmc
    sampler = qmc.LatinHypercube(d=P, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    samples = range_lo + unit_samples * (range_hi - range_lo)   # (M, P) in [range_lo, range_hi]

    baseline_v = evaluate(base_sum)
    print(f'  baseline (all=1): mIoU={baseline_v[0]:.3f} align={baseline_v[1]:.4f}')

    def eval_at(w_vec):
        cumsum = base_sum.clone()
        for k, w in zip(focal_paths, w_vec):
            cumsum = cumsum - (1.0 - w) * deltas[k]
        return evaluate(cumsum)

    store_context = P <= 8  # full w_-i context is only compact/useful for small focal sets
    per_path_samples = {p: [] for p in focal_paths}
    for m in range(n_samples):
        w = samples[m].copy()
        for i, path in enumerate(focal_paths):
            w_minus, w_plus = w.copy(), w.copy()
            w_minus[i] = max(0.0, w[i] - delta)
            w_plus[i] = min(1.0, w[i] + delta)
            v_minus = eval_at(w_minus)   # S at w_i - delta (path attenuated a bit MORE)
            v_plus = eval_at(w_plus)     # S at w_i + delta (path attenuated a bit LESS)
            denom = (w_plus[i] - w_minus[i]) if w_plus[i] != w_minus[i] else 2 * delta
            # positive = S decreases as w_i increases locally = suppressing path i helps here
            gain_miou = (v_minus[0] - v_plus[0]) / denom
            gain_align = (v_minus[1] - v_plus[1]) / denom
            entry = {'w_i': float(w[i]), 'gain_miou_local': float(gain_miou), 'gain_alignment_local': float(gain_align)}
            if store_context:
                entry['w_context'] = {focal_paths[j]: float(w[j]) for j in range(P) if j != i}
            per_path_samples[path].append(entry)
        if (m + 1) % 25 == 0 or m == n_samples - 1:
            print(f'  sample {m+1}/{n_samples}')

    summary = {}
    for path in focal_paths:
        vals = np.array([s['gain_miou_local'] for s in per_path_samples[path]])
        summary[path] = {
            'mean_gain_miou': float(vals.mean()),
            'std_gain_miou': float(vals.std()),
            'p_positive': float((vals > 0).mean()),
            'min_gain_miou': float(vals.min()),
            'max_gain_miou': float(vals.max()),
        }
        print(f'  {path:16s} mean={summary[path]["mean_gain_miou"]:+.3f}  std={summary[path]["std_gain_miou"]:.3f}  '
              f'P(>0)={summary[path]["p_positive"]:.2f}  range=[{summary[path]["min_gain_miou"]:+.3f}, '
              f'{summary[path]["max_gain_miou"]:+.3f}]')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images, '_n_samples': n_samples,
        '_focal_paths': focal_paths, '_range': [range_lo, range_hi], '_delta': delta,
        'baseline': {'miou': baseline_v[0], 'alignment': baseline_v[1]},
        'per_path_samples': per_path_samples,
        'summary': summary,
    }
    suffix = '_allpaths' if all_paths_mode else ''
    out_path = os.path.join(out_dir, f'path_cond_continuous{suffix}_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(REALDATA_DATASETS.keys()) + ['imagenet_s'])
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--n-samples', type=int, default=150)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--paths', default=','.join(FOCAL_PATHS),
                         help="comma-separated path keys, or 'all' for every vision path (conv + all layers' attn/ffn)")
    parser.add_argument('--range-lo', type=float, default=0.0)
    parser.add_argument('--range-hi', type=float, default=1.0)
    parser.add_argument('--delta', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    focal_paths = None if args.paths == 'all' else args.paths.split(',')
    run_continuous(args.model, args.dataset, args.n_images, args.n_samples, args.out_dir,
                    focal_paths, args.range_lo, args.range_hi, args.delta, args.seed)
