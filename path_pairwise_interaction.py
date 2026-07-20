#!/usr/bin/env python3
"""
path_pairwise_interaction.py

Stage 1 of the Continuous Path Interaction (CPI) proposal: pairwise
finite-difference interaction at the four corners (both paths at their
baseline weight 1, or dropped to 0), for every pair of paths:

  I_ij = v(1,1) - v(1,0) - v(0,1) + v(0,0)

  > 0 : synergy   -- the pair together beats what you'd expect from adding
                     each path's own single-path drop effect
  < 0 : redundancy/antagonism -- worse than the additive expectation
  ~ 0 : roughly independent

v(1,1) = the shared full-model baseline.
v(1,0), v(0,1) = each path's own drop-to-zero value -- already computed by
                 path_cpa.py as the alpha=0.0 endpoint of that path's curve,
                 so this script reuses path_cpa_{model}_s{size}.json instead
                 of recomputing them.
v(0,0) = BOTH paths dropped to zero simultaneously, all other paths held at
         their baseline weight 1.0 -- the one new quantity per pair, cheap
         via the same base_sum-minus-two-deltas trick used elsewhere.

For N paths this needs only C(N,2) new evaluations (253 for a 23-path
model), not 4*C(N,2).

Usage:
  python path_pairwise_interaction.py --model vitb16 --dataset-size 300 --n-images 24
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
    gt_present = cm.sum(1) > 0
    if not gt_present.any():
        return 0.0
    ious = inter[gt_present] / union[gt_present]
    return float(ious.mean()) * 100.0


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24, clip_type='MaskCLIP'):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  n_images={n_images}  |  {clip_type}')
    print(f'{"="*65}')

    ct_tag = '' if clip_type == 'MaskCLIP' else f'_{clip_type.lower()}'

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
    n_pairs = n_paths * (n_paths - 1) // 2
    print(f'  n_paths={n_paths}  n_pairs={n_pairs}')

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
        gpu_paths[k] = torch.cat(all_paths[k], dim=1).to(DEVICE)
    D_internal = gpu_paths[path_keys[0]].shape[-1]
    n_patch = gpu_paths[path_keys[0]].shape[0]

    def evaluate(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_withbg = pa.run_maskclip(visual, full, tf_withbg, clip_type=clip_type)
        logits_nobg = pa.run_maskclip(visual, full, tf_nobg, clip_type=clip_type)
        v_loc = foreground_iou(logits_withbg, masks_locality)
        v_align = pixel_acc_ratio(logits_nobg, masks_clip)
        v_seg = mean_iou(logits_withbg, masks_locality, n_classes_withbg)
        return {'locality': v_loc, 'alignment': v_align, 'segmentation': v_seg}

    base_sum = sum(gpu_paths[k].float() for k in path_keys)

    print('[4/6] v_full and single-path v_drop (fresh, same capture as everything else) ...')
    v_full = evaluate(base_sum)
    v_drop = {}
    for k in path_keys:
        v_drop[k] = evaluate(base_sum - gpu_paths[k].float())
    print(f'  v_full: locality={v_full["locality"]:.4f}  alignment={v_full["alignment"]:.4f}  '
          f'segmentation(mIoU%)={v_full["segmentation"]:.2f}')

    print(f'[5/6] v(0,0) for all {n_pairs} pairs ...')
    interactions = {}
    for idx, (ki, kj) in enumerate(__import__('itertools').combinations(path_keys, 2)):
        cumsum = base_sum - gpu_paths[ki].float() - gpu_paths[kj].float()
        v00 = evaluate(cumsum)
        entry = {}
        for m in ['locality', 'alignment', 'segmentation']:
            entry[m] = v_full[m] - v_drop[ki][m] - v_drop[kj][m] + v00[m]
        interactions[f'{ki}|{kj}'] = entry
        if (idx + 1) % 50 == 0 or (idx + 1) == n_pairs:
            print(f'  PAIR {idx+1}/{n_pairs}')

    print('[5/5] Ranking ...')
    result = {
        '_n_images': N,
        '_v_full': v_full,
        'path_keys': path_keys,
        'interactions': interactions,
    }
    out_path = os.path.join(out_dir, f'path_pairwise_interaction_{model_key}_s{dataset_size}{ct_tag}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')

    ranked = sorted(interactions.items(), key=lambda x: -x[1]['segmentation'])
    print('\n  top 10 SYNERGY pairs (segmentation):')
    for pk, v in ranked[:10]:
        print(f'    {pk:35s} I_ij={v["segmentation"]:+.3f}  (loc={v["locality"]:+.4f} align={v["alignment"]:+.4f})')
    print('  top 10 REDUNDANCY/ANTAGONISM pairs (segmentation):')
    for pk, v in ranked[-10:]:
        print(f'    {pk:35s} I_ij={v["segmentation"]:+.3f}  (loc={v["locality"]:+.4f} align={v["alignment"]:+.4f})')

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--clip-type', default='MaskCLIP', choices=['MaskCLIP', 'ClearCLIP', 'SCLIP'])
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            clip_type=args.clip_type)
