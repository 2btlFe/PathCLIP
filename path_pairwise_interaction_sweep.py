#!/usr/bin/env python3
"""
path_pairwise_interaction_sweep.py

Stage 2 of the Continuous Path Interaction (CPI) proposal: for a small set
of pairs (i,j) selected from Stage 1's |I_ij| ranking (see
path_pairwise_interaction.py), sweep BOTH paths over a finer 5x5 continuous
grid {0, 0.25, 0.5, 0.75, 1.0} (all other paths held at baseline weight
1.0), instead of just the 4 corners.

For each pair this gives the interaction SURFACE

  R_ij(a,b) = v(a,b) - v(a,0) - v(0,b) + v(0,0)

which we integrate over the whole [0,1]x[0,1] region via 2D trapz to get a
continuous synergy score, and inspect where in (a,b) the interaction peaks
-- whether it's consistent across the region (real, scale-robust
complementarity/redundancy) or concentrated only near one corner (possibly
an artifact of both paths being small / near their own saturation points).

Usage:
  python path_pairwise_interaction_sweep.py --model vitb16 --dataset-size 300 \
      --n-images 24 --top-k 15
"""
import os, sys, json, argparse, itertools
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

GRID_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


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
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            clip_type='MaskCLIP', top_k=15, metric_for_ranking='segmentation'):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    ct_tag = '' if clip_type == 'MaskCLIP' else f'_{clip_type.lower()}'

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  n_images={n_images}  |  {clip_type}')
    print(f'{"="*65}')

    # Load Stage-1 results to pick the top_k pairs by |I_ij|
    s1_path = os.path.join(out_dir, f'path_pairwise_interaction_{model_key}_s{dataset_size}{ct_tag}.json')
    s1 = json.load(open(s1_path))
    ranked = sorted(s1['interactions'].items(), key=lambda kv: -abs(kv[1][metric_for_ranking]))
    top_pairs = [tuple(pk.split('|')) for pk, _ in ranked[:top_k]]
    print(f'  Stage-1 top {top_k} pairs by |I_ij| ({metric_for_ranking}):')
    for (ki, kj), (pk, v) in zip(top_pairs, ranked[:top_k]):
        print(f'    {pk:35s} I_ij={v[metric_for_ranking]:+.3f}')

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

    print(f'[4/5] 5x5 grid for {len(top_pairs)} pairs ({5*5} pts each, some reusable) ...')
    pair_results = {}
    for pidx, (ki, kj) in enumerate(top_pairs):
        di = gpu_paths[ki].float()
        dj = gpu_paths[kj].float()
        grid = {m: [[None]*5 for _ in range(5)] for m in ['locality', 'alignment', 'segmentation']}
        for ia, a in enumerate(GRID_ALPHAS):
            for jb, b in enumerate(GRID_ALPHAS):
                cumsum = base_sum - (1.0 - a) * di - (1.0 - b) * dj
                v = evaluate(cumsum)
                for m in grid:
                    grid[m][ia][jb] = v[m]

        summary = {}
        for m in grid:
            g = np.array(grid[m])
            v00 = g[0, 0]
            score_i_only = g[:, 0]   # b=0, a varies
            score_j_only = g[0, :]   # a=0, b varies
            interaction = g - score_i_only[:, None] - score_j_only[None, :] + v00
            mean_interaction = np.trapz(np.trapz(interaction, GRID_ALPHAS, axis=1), GRID_ALPHAS, axis=0)
            # normalize by area (1.0) -- trapz over [0,1]x[0,1] already integrates to the
            # right units, dividing by area=1 is a no-op but kept explicit for clarity
            corner_I = g[4, 4] - g[4, 0] - g[0, 4] + g[0, 0]   # Stage-1 4-corner value, sanity check
            summary[m] = {
                'grid': g.tolist(),
                'interaction_surface': interaction.tolist(),
                'integrated_interaction': float(mean_interaction),
                'corner_interaction_check': float(corner_I),
                'peak_interaction_point': [GRID_ALPHAS[i] for i in
                                            np.unravel_index(np.argmax(np.abs(interaction)), interaction.shape)],
                'peak_interaction_value': float(interaction.flat[np.argmax(np.abs(interaction))]),
            }
        pair_results[f'{ki}|{kj}'] = summary
        print(f'  [{pidx+1}/{len(top_pairs)}] {ki}|{kj}  '
              f'integrated_I(seg)={summary["segmentation"]["integrated_interaction"]:+.3f}  '
              f'corner_check={summary["segmentation"]["corner_interaction_check"]:+.3f}')

    print('[5/5] Saving ...')
    result = {
        '_n_images': N,
        '_grid_alphas': GRID_ALPHAS,
        'top_pairs': [f'{ki}|{kj}' for ki, kj in top_pairs],
        'pairs': pair_results,
    }
    out_path = os.path.join(out_dir, f'path_pairwise_interaction_sweep_{model_key}_s{dataset_size}{ct_tag}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')

    ranked2 = sorted(pair_results.items(), key=lambda kv: -abs(kv[1]['segmentation']['integrated_interaction']))
    print('\n  pair                                 integrated_I(seg)  corner_I(seg)  peak_point       peak_val')
    for pk, v in ranked2:
        s = v['segmentation']
        print(f'  {pk:35s} {s["integrated_interaction"]:>+16.3f}  {s["corner_interaction_check"]:>+12.3f}  '
              f'{str(s["peak_interaction_point"]):>15s}  {s["peak_interaction_value"]:>+8.3f}')

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--clip-type', default='MaskCLIP', choices=['MaskCLIP', 'ClearCLIP', 'SCLIP'])
    parser.add_argument('--top-k', type=int, default=15)
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            clip_type=args.clip_type, top_k=args.top_k)
