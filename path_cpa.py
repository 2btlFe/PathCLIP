#!/usr/bin/env python3
"""
path_cpa.py

Continuous Path Attribution (CPA): instead of asking "does this path help"
(Shapley, binary in/out), sweep each path's own weight alpha in [0,1] while
holding every other path at its baseline weight 1.0, and trace out three
response curves per path:
  L_i(alpha) = Locality value   (mean per-image foreground IoU, background
               included among candidate classes -- same convention as
               path_shapley.py)
  A_i(alpha) = Alignment value  (MaskCLIP pixel accuracy, background excluded)
  S_i(alpha) = Segmentation value (standard multi-class mIoU, confusion-matrix
               accumulated over the whole image batch, background included
               among classes -- the more holistic "how good is dense
               prediction overall" counterpart to the single-foreground-class
               Locality metric)

alpha = 1.0 (every path at its own baseline weight simultaneously) is shared
across every path's curve, so it's computed once, not once per path.
alpha in {0.0, 0.1, ..., 0.9} is unique per path: cumsum = baseline_sum -
(1-alpha) * path_delta, an O(1) tensor op reusing the captured path tensors,
so the whole sweep costs N_paths*10 + 1 "last block" evaluations -- no
permutations, no repeats, cheaper than path_shapley.py's Monte Carlo loop.

Per-path summary stats, computed from each response curve (see module
docstring discussion -- 'S' below stands for whichever curve, computed for
all three: locality, alignment, segmentation):
  Importance        = trapz(S(alpha), alpha) over [0,1]
  Optimal Weight     = argmax_alpha S(alpha)
  Sensitivity         = (S(1.0) - S(0.9)) / 0.1   (local slope at the
                        current baseline weight=1; positive = reducing the
                        weight would hurt, negative = the path is currently
                        over-weighted)
  Saturation Weight   = min{alpha : S(alpha) >= 0.95 * max(S)} (smallest
                        weight that already captures 95% of this path's peak
                        contribution)

Usage:
  python path_cpa.py --model vitb16 --dataset-size 300 --n-images 24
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

ALPHAS = [round(0.1 * i, 1) for i in range(11)]   # 0.0 .. 1.0


def encode_classes(model, tokenizer, classes):
    feats = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    return torch.stack(feats).to(DEVICE)


def foreground_iou(logits, masks_locality):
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


def mean_iou(logits, masks, n_classes):
    """Standard confusion-matrix mIoU, accumulated over the whole batch (not
    averaged per-image), background included as one of the n_classes. Returns
    a percentage (0-100), matching the segmentation-mIoU scale used elsewhere
    in this project."""
    preds = logits.argmax(dim=-1).cpu().numpy()
    all_p, all_g = [], []
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid = gt_flat != 255
        all_p.append(preds[b][valid])
        all_g.append(gt_flat[valid])
    p = np.concatenate(all_p).astype(np.int64)
    g = np.concatenate(all_g).astype(np.int64)
    idx = g * n_classes + p
    cm = np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    # Only average over classes that actually appear in this batch's GT --
    # with n_classes~300 but only ~24 images (~24 distinct GT classes),
    # including classes that are merely mispredicted somewhere (never
    # present in GT at all) as phantom 0-IoU entries would crush the mean.
    gt_present = cm.sum(1) > 0
    if not gt_present.any():
        return 0.0
    ious = inter[gt_present] / union[gt_present]
    return float(ious.mean()) * 100.0


def curve_stats(alphas, values):
    """alphas, values: parallel lists, alphas sorted ascending 0..1."""
    alphas = np.array(alphas)
    values = np.array(values)
    importance = float(np.trapz(values, alphas))
    best_idx = int(np.argmax(values))
    optimal_weight = float(alphas[best_idx])
    s_max = float(values[best_idx])
    idx_09 = list(alphas).index(0.9)
    idx_10 = list(alphas).index(1.0)
    sensitivity = float((values[idx_10] - values[idx_09]) / 0.1)
    thresh = 0.95 * s_max
    above = np.where(values >= thresh)[0]
    saturation_weight = float(alphas[above[0]]) if len(above) else optimal_weight
    return {
        'importance': importance,
        'optimal_weight': optimal_weight,
        'sensitivity': sensitivity,
        'saturation_weight': saturation_weight,
        's_max': s_max,
    }


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  n_images={n_images}')
    print(f'{"="*65}')

    print('[1/5] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    n_classes_withbg = len(classes_withbg)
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
    n_evals = n_paths * (len(ALPHAS) - 1) + 1
    print(f'  n_vis_blocks={n_vis_all}  n_paths={n_paths}  evaluations={n_evals}')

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
            all_paths[k].append(paths[k][1:, :, :].cpu())
        if (b0 // BATCH) % 5 == 0 or b1 == N:
            print(f'  CAP {b1}/{N}')
    gpu_paths = {}
    for k in path_keys:
        gpu_paths[k] = torch.cat(all_paths[k], dim=1).to(DEVICE)   # (N_patch, N, D) fp16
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
        v_seg = mean_iou(logits_withbg, masks_locality, n_classes_withbg)
        return v_loc, v_align, v_seg

    print('[4/5] Baseline (all weights=1, shared alpha=1.0 point) ...')
    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    v_loc_1, v_align_1, v_seg_1 = evaluate(base_sum)
    print(f'  locality={v_loc_1:.4f}  alignment={v_align_1:.4f}  segmentation(mIoU%)={v_seg_1:.2f}')

    print(f'[5/5] Sweeping {n_paths} paths x {len(ALPHAS)-1} alphas ...')
    curves = {}
    for i, key in enumerate(path_keys):
        loc_vals, align_vals, seg_vals = [], [], []
        delta = gpu_paths[key].float()
        for alpha in ALPHAS:
            if alpha == 1.0:
                v_loc, v_align, v_seg = v_loc_1, v_align_1, v_seg_1
            else:
                cumsum = base_sum - (1.0 - alpha) * delta
                v_loc, v_align, v_seg = evaluate(cumsum)
            loc_vals.append(v_loc); align_vals.append(v_align); seg_vals.append(v_seg)
        curves[key] = {'locality': loc_vals, 'alignment': align_vals, 'segmentation': seg_vals}
        if (i + 1) % 5 == 0 or i == n_paths - 1:
            print(f'  PATH {i+1}/{n_paths}  ({key})')

    summary = {}
    for key in path_keys:
        c = curves[key]
        summary[key] = {
            'locality': curve_stats(ALPHAS, c['locality']),
            'alignment': curve_stats(ALPHAS, c['alignment']),
            'segmentation': curve_stats(ALPHAS, c['segmentation']),
        }

    result = {
        '_n_images': N,
        '_alphas': ALPHAS,
        '_baseline_locality': v_loc_1,
        '_baseline_alignment': v_align_1,
        '_baseline_segmentation': v_seg_1,
        'path_keys': path_keys,
        'curves': curves,
        'summary': summary,
    }
    out_path = os.path.join(out_dir, f'path_cpa_{model_key}_s{dataset_size}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')

    # quick printout
    print('\n  path             importance(seg)  optimal_w(seg)  sensitivity(seg)  saturation_w(seg)')
    for key in path_keys:
        s = summary[key]['segmentation']
        print(f'  {key:16s} {s["importance"]:>14.3f}  {s["optimal_weight"]:>14.2f}  {s["sensitivity"]:>16.3f}  {s["saturation_weight"]:>17.2f}')

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images)
