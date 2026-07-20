#!/usr/bin/env python3
"""
path_interactions.py

Inter-path interaction analysis for CLIP ViT-B/16, ViT-L/14, ViT-H/14 on
ImageNet-S300 (background-excluded), extending path_analysis.py's per-path
methodology to look at how paths interact rather than just their individual
contribution.

Visual-path interaction axes:
  1. Drop-path Locality  — Locality AP computed from (s_base - path_k) instead
                           of path_k alone: how much does removing this one
                           path hurt the *whole model's* spatial locality
                           (complements path_analysis.py's drop-path
                           Text-Alignment, which measures classification
                           accuracy rather than clustering quality).
  2. Path-wise cosine sim — mean cosine similarity between every pair of
                           paths' own patch-token directions, averaged over
                           all patches/images. High = the two paths point in
                           similar directions (redundant); low = distinct
                           (complementary) directions.
  3. Two-path Locality / Text-Alignment — for every pair of paths (i, j),
                           reconstruct path_i + path_j and measure Locality
                           AP and MaskCLIP Text-Alignment pixel accuracy from
                           that pair alone, same metrics as the single-path
                           analysis but for a 2-path combination. Compares
                           against the single-path values to see whether
                           pairs are super-/sub-additive.

Uses far fewer images than path_analysis.py (all-pairs is O(n_paths^2), so
image count is capped low by default) but reuses the exact same data
pipeline, path-capture mechanism and Locality-AP convention (scored against
the with-background mask, see path_analysis.py's load_data docstring).

Usage:
  python path_interactions.py --model vitb16 --dataset-size 300 --n-images 40
"""
import os, sys, json, argparse, itertools
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from collections import defaultdict

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip

MODELS   = pa.MODELS
TEMPLATES = pa.TEMPLATES
BATCH    = pa.BATCH
DEVICE   = pa.DEVICE


def locality_ap_for_tensor(patch_tok, bmasks_loc):
    """
    patch_tok : (N_patch, B, D) LND, already excludes CLS row.
    bmasks_loc: list of B (H,W) numpy arrays, always with-background convention
                (see path_analysis.py's load_data docstring).
    Returns mean Locality AP over the batch (0.0 if no valid queries at all).
    """
    pf = F.normalize(patch_tok.permute(1, 0, 2).float(), dim=-1)  # (B, N_patch, D)
    aps_all = []
    for n in range(pf.shape[0]):
        feat = pf[n]
        sim  = (feat @ feat.T).cpu().numpy()
        gt   = bmasks_loc[n].ravel()
        valid   = gt != 255
        queries = np.where(valid & (gt > 0))[0]
        if len(queries) == 0:
            continue
        aps = []
        for q in queries:
            pos = (gt == gt[q]) & valid; pos[q] = False
            neg = (gt != gt[q]) & valid
            if pos.sum() == 0 or neg.sum() == 0:
                continue
            keep = pos | neg
            lb   = pos[keep].astype(int)
            if lb.sum() > 0:
                aps.append(average_precision_score(lb, sim[q][keep]))
        if aps:
            aps_all.append(np.mean(aps))
    return float(np.mean(aps_all)) if aps_all else 0.0


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300,
            n_images=40, include_background=False):
    cfg   = MODELS[model_key]
    root  = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  n_images={n_images}')
    print(f'{"="*65}')

    print('[1/4] Loading data ...')
    wnids, classes = pa.build_classes(root, include_background)
    n_cls = len(classes)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background)
    N = len(imgs)

    print('[2/4] Loading CLIP ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual

    n_vis_all = len(visual.transformer.resblocks)
    v_keys = pa.vis_keys(n_vis_all)
    n_paths = len(v_keys)
    n_pairs = n_paths * (n_paths - 1) // 2
    print(f'  n_vis_blocks={n_vis_all}  n_paths={n_paths}  n_pairs={n_pairs}')

    print('[3/4] Baseline text features ...')
    visual.attn_type = 'maskedclip'
    tf_base = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        tf_base.append(F.normalize(f.mean(0), dim=-1))
    tf_base = torch.stack(tf_base).to(DEVICE)

    capture = pa.VisCapture()
    visual.weight_policy = capture
    visual.attn_type = 'maskedclip'

    # ── accumulate captured raw path tensors on CPU (fp16) ──────────────────────
    all_paths = defaultdict(list)   # key -> list of (N_patch, B, D) CPU tensors, per batch
    all_masks_loc, all_masks_clip = [], []

    print('[4/4] Capturing paths + baseline text-align ...')
    tb_c = tb_t = 0
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        s_base = sum(paths.values())

        c, t = pa.pixel_acc(pa.run_maskclip(visual, s_base, tf_base), masks_clip[b0:b1])
        tb_c += c; tb_t += t

        for k in v_keys:
            all_paths[k].append(paths[k][1:, :, :].cpu())   # drop CLS row, keep LND
        all_masks_loc  += masks_locality[b0:b1]
        all_masks_clip += masks_clip[b0:b1]

        if (b0 // BATCH) % 5 == 0 or b1 == N:
            print(f'  CAP {b1}/{N}')

    base_vis_acc = tb_c / max(tb_t, 1)
    print(f'  baseline_text_align_acc={base_vis_acc:.4f}')

    # concat batches back into single (N_patch, N_total_images, D) per path
    for k in v_keys:
        all_paths[k] = torch.cat(all_paths[k], dim=1)   # (N_patch, N, D) CPU fp16
    s_base_full = sum(all_paths.values())               # (N_patch, N, D)

    # ── Axis 1: Drop-path Locality AP ───────────────────────────────────────────
    print('\n[Axis 1] Drop-path Locality AP ...')
    drop_locality = {}
    base_locality = locality_ap_for_tensor(s_base_full, all_masks_loc)
    for k in v_keys:
        dropped = s_base_full - all_paths[k]
        drop_locality[k] = locality_ap_for_tensor(dropped, all_masks_loc)
    print(f'  baseline_locality_ap(full)={base_locality:.4f}')

    # ── Axis 2: Path-wise cosine similarity matrix ──────────────────────────────
    print('[Axis 2] Path-wise cosine similarity matrix ...')
    # stack -> (n_paths, N_patch*N_images, D), L2-normalize, then P x P Gram matrix.
    # Done on GPU in fp32 (CPU einsum on a tensor this size would be slow; fp16
    # accumulation over D leaves the diagonal visibly off from an exact 1.0).
    D = s_base_full.shape[-1]
    stacked = torch.stack([all_paths[k].reshape(-1, D) for k in v_keys], dim=0)  # (P, M, D) CPU fp16
    stacked = stacked.to(DEVICE).float()
    stacked = F.normalize(stacked, dim=-1)
    M = stacked.shape[1]
    cos_matrix = torch.einsum('pmd,qmd->pq', stacked, stacked) / M  # (P, P)
    cos_matrix = cos_matrix.cpu().numpy()
    del stacked
    torch.cuda.empty_cache()

    # ── Axis 3: Two-path Locality + Text-Alignment (all pairs) ─────────────────
    print(f'[Axis 3] Two-path Locality + Text-Align, all {n_pairs} pairs ...')
    two_path = {}
    for idx, (ki, kj) in enumerate(itertools.combinations(v_keys, 2)):
        pair_sum_cpu = all_paths[ki] + all_paths[kj]          # (N_patch, N, D) CPU
        loc = locality_ap_for_tensor(pair_sum_cpu, all_masks_loc)

        # Text-alignment needs the CLS row back + last-block forward, batch by BATCH
        c_sum = t_sum = 0
        cls_row = s_base_full[:1] * 0  # placeholder zero CLS row, same dtype/device pattern
        for b0 in range(0, N, BATCH):
            b1 = min(b0 + BATCH, N)
            patch_slice = pair_sum_cpu[:, b0:b1, :].to(DEVICE).half()
            cls_slice = torch.zeros((1, b1 - b0, D), dtype=patch_slice.dtype, device=DEVICE)
            full = torch.cat([cls_slice, patch_slice], dim=0)   # (N_tok, B, D)
            c, t = pa.pixel_acc(pa.run_maskclip(visual, full, tf_base), all_masks_clip[b0:b1])
            c_sum += c; t_sum += t
        text_align = c_sum / max(t_sum, 1)

        two_path[f'{ki}|{kj}'] = {'locality_ap': loc, 'text_align': float(text_align)}
        if (idx + 1) % 50 == 0 or (idx + 1) == n_pairs:
            print(f'  PAIR {idx+1}/{n_pairs}')

    result = {
        '_n_images': N,
        '_baseline_locality_ap': base_locality,
        '_baseline_text_align_acc': float(base_vis_acc),
        'path_keys': v_keys,
        'drop_path_locality': drop_locality,
        'path_cosine_similarity': cos_matrix.tolist(),
        'two_path': two_path,
    }
    bg_tag = '' if include_background else '_nobg'
    out_path = os.path.join(out_dir, f'path_interactions_{model_key}_s{dataset_size}{bg_tag}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',        required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images',     type=int, default=40)
    parser.add_argument('--out-dir',      default='path_analysis_results')
    parser.add_argument('--with-background', action='store_true')
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size,
             n_images=args.n_images, include_background=args.with_background)
