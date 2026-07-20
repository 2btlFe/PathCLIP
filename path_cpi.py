#!/usr/bin/env python3
"""
path_cpi.py  --  Continuous Path Interaction (CPI), Stage 3

Context-averaged Shapley-style interaction for a small set of top pairs
(selected from path_pairwise_interaction.py's Stage-1 ranking):

  CPI_ij = E_c[ v_c(1,1) - v_c(1,0) - v_c(0,1) + v_c(0,0) ]

where c is a randomly sampled "context": a weight for every OTHER path
k not in {i,j}, drawn as

  w_k = clip(optimal_weight_k + Uniform(-0.1, 0.1), 0, 1)

with optimal_weight_k taken from path_cpa_{model}_s{size}.json's per-path
CPA summary (segmentation metric) -- i.e. contexts are sampled AROUND each
path's own empirically-best single-path weight, not uniformly at random,
per the "more realistic" preference: this keeps the background state close
to a plausible operating point instead of an arbitrary/unrealistic one.

Unlike Stage 1/2 (which fix every other path at exactly baseline=1.0), this
averages the (i,j) 4-corner interaction over many such backgrounds, which
is much closer to the actual Shapley-interaction philosophy (marginal
contribution averaged over all possible "contexts" the pair could be
added into), while still only using 4 corners per context (not a full
grid) to keep the added cost tractable.

NOTE (methodological caveat, per user's own framing): this is an
approximate, context-averaged INTERACTION ANALYSIS, not an exact Shapley
(or Shapley-Taylor) decomposition -- it does not enumerate the exhaustive
set of coalitions/permutations that the exact definition requires; it
instead samples plausible contexts. Report it as "interaction analysis",
not as "the Shapley interaction value".

Usage:
  python path_cpi.py --model vitb16 --dataset-size 300 --n-images 24 \
      --top-k 5 --n-contexts 30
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
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            clip_type='MaskCLIP', top_k=5, n_contexts=30, seed=0):
    rng = np.random.default_rng(seed)
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    ct_tag = '' if clip_type == 'MaskCLIP' else f'_{clip_type.lower()}'

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  n_images={n_images}  |  {clip_type}')
    print(f'  CPI Stage 3: top_k={top_k}  n_contexts={n_contexts}')
    print(f'{"="*65}')

    s1_path = os.path.join(out_dir, f'path_pairwise_interaction_{model_key}_s{dataset_size}{ct_tag}.json')
    s1 = json.load(open(s1_path))
    ranked = sorted(s1['interactions'].items(), key=lambda kv: -abs(kv[1]['segmentation']))
    top_pairs = [tuple(pk.split('|')) for pk, _ in ranked[:top_k]]
    print(f'  Top {top_k} pairs (Stage-1 |I_ij| segmentation):')
    for (ki, kj), (pk, v) in zip(top_pairs, ranked[:top_k]):
        print(f'    {pk:35s} I_ij={v["segmentation"]:+.3f}')

    cpa_path = os.path.join(out_dir, f'path_cpa_{model_key}_s{dataset_size}{ct_tag}.json')
    cpa = json.load(open(cpa_path))
    path_keys = cpa['path_keys']
    opt_w = {k: cpa['summary'][k]['segmentation']['optimal_weight'] for k in path_keys}
    print(f'  optimal_weight range: [{min(opt_w.values()):.2f}, {max(opt_w.values()):.2f}]')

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
    assert path_keys == pa.vis_keys(n_vis_all)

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

    def weighted_sum(weights):
        # weights: dict path_key -> float
        total = None
        for k in path_keys:
            term = gpu_paths[k].float() * weights[k]
            total = term if total is None else total + term
        return total

    print(f'[4/5] {len(top_pairs)} pairs x {n_contexts} contexts x 4 corners ...')
    pair_results = {}
    for pidx, (ki, kj) in enumerate(top_pairs):
        samples = {'locality': [], 'alignment': [], 'segmentation': []}
        for c in range(n_contexts):
            ctx_w = {}
            for k in path_keys:
                if k in (ki, kj):
                    continue
                noise = rng.uniform(-0.1, 0.1)
                ctx_w[k] = float(np.clip(opt_w[k] + noise, 0.0, 1.0))

            corner_v = {}
            for a, b in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]:
                w = dict(ctx_w)
                w[ki] = a
                w[kj] = b
                corner_v[(a, b)] = evaluate(weighted_sum(w))

            for m in ['locality', 'alignment', 'segmentation']:
                r = (corner_v[(1.0, 1.0)][m] - corner_v[(1.0, 0.0)][m]
                     - corner_v[(0.0, 1.0)][m] + corner_v[(0.0, 0.0)][m])
                samples[m].append(r)

        summary = {}
        for m in samples:
            arr = np.array(samples[m])
            summary[m] = {
                'cpi_mean': float(arr.mean()),
                'cpi_std': float(arr.std()),
                'cpi_min': float(arr.min()),
                'cpi_max': float(arr.max()),
                'frac_same_sign_as_mean': float((np.sign(arr) == np.sign(arr.mean())).mean()) if arr.mean() != 0 else None,
                'samples': arr.tolist(),
            }
        pair_results[f'{ki}|{kj}'] = summary
        s = summary['segmentation']
        print(f'  [{pidx+1}/{len(top_pairs)}] {ki}|{kj}  '
              f'CPI(seg)={s["cpi_mean"]:+.3f} +/- {s["cpi_std"]:.3f}  '
              f'[{s["cpi_min"]:+.3f}, {s["cpi_max"]:+.3f}]  '
              f'sign_consistency={s["frac_same_sign_as_mean"]:.0%}')

    print('[5/5] Saving ...')
    result = {
        '_n_images': N,
        '_n_contexts': n_contexts,
        '_context_sampling': 'optimal_weight +/- U(-0.1, 0.1), clipped to [0,1]',
        'top_pairs': [f'{ki}|{kj}' for ki, kj in top_pairs],
        'pairs': pair_results,
    }
    out_path = os.path.join(out_dir, f'path_cpi_{model_key}_s{dataset_size}{ct_tag}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')

    print('\n  Stage-1 (fixed baseline context) vs Stage-3 (context-averaged CPI), segmentation:')
    print('  pair                                 Stage1_I_ij   CPI_mean     CPI_std   sign_consistency')
    s1_map = dict(s1['interactions'])
    for pk in result['top_pairs']:
        s1v = s1_map[pk]['segmentation']
        s3 = pair_results[pk]['segmentation']
        print(f'  {pk:35s} {s1v:>+11.3f}  {s3["cpi_mean"]:>+9.3f}  {s3["cpi_std"]:>9.3f}  '
              f'{s3["frac_same_sign_as_mean"]:>15.0%}')

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--clip-type', default='MaskCLIP', choices=['MaskCLIP', 'ClearCLIP', 'SCLIP'])
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--n-contexts', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            clip_type=args.clip_type, top_k=args.top_k, n_contexts=args.n_contexts, seed=args.seed)
