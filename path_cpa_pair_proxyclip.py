#!/usr/bin/env python3
"""
path_cpa_pair_proxyclip.py

ProxyCLIP variant of path_cpa_pair.py -- same per-layer attn/ffn 2D weight
grid and decoupling_gain analysis, but the last-block reconstruction uses
ProxyCLIP's mechanism (external DINO ViT-B/8 self-similarity as the
attention pattern) instead of MaskCLIP/ClearCLIP's self-contained one.

Key differences from path_cpa_pair.py:
  - Attention weights come purely from DINO patch self-similarity (see
    VisionTransformer.custom_attn's 'ProxyCLIP' branch) -- independent of
    the path weights being swept. Only the "value" (v, reshaped from the
    weighted path sum and bilinearly interpolated onto DINO's grid) changes
    per grid point.
  - Output resolution is therefore DINO's patch grid (crop//8), not CLIP's
    (crop//patch) -- so ground truth must be resized to DINO's grid too.
    load_data() is called twice (include_background=True and False) to get
    masks_dino in both the always-with-background convention (locality) and
    the background-excluded convention (alignment); image order is
    deterministic and independent of include_background, so both calls
    return the same N images in the same order.

Usage:
  python path_cpa_pair_proxyclip.py --model vitb16 --dataset-size 300 --n-images 24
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
CLIP_MEAN, CLIP_STD = pa.CLIP_MEAN, pa.CLIP_STD
DINO_MEAN, DINO_STD = pa.DINO_MEAN, pa.DINO_STD

ALPHAS = [round(0.1 * i, 1) for i in range(11)]


def encode_classes(model, tokenizer, classes):
    feats = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    return torch.stack(feats).to(DEVICE)


@torch.no_grad()
def compute_dino_feats(dino, batch_gpu, crop):
    """batch_gpu: (B,3,H,W) CLIP-normalized fp16 on GPU. Returns (B,C,H,W) fp16
    DINO patch-grid features (same normalization as path_analysis.py's
    proxyclip_vis_feats, without the full model.encode_image call)."""
    cm = CLIP_MEAN.to(DEVICE).view(1, 3, 1, 1).half()
    cs = CLIP_STD.to(DEVICE).view(1, 3, 1, 1).half()
    dm = DINO_MEAN.to(DEVICE).view(1, 3, 1, 1).half()
    ds = DINO_STD.to(DEVICE).view(1, 3, 1, 1).half()
    imgs_dino = ((batch_gpu * cs + cm) - dm) / ds
    feat = dino.get_intermediate_layers(imgs_dino.float())[0]
    patch_size = dino.patch_embed.patch_size
    dino_grid = crop // patch_size
    B = feat.shape[0]
    ex_feats = feat[:, 1:].reshape(B, dino_grid, dino_grid, -1).permute(0, 3, 1, 2).half()
    return ex_feats


@torch.no_grad()
def run_proxyclip(visual, s_lnd, text_feats, ex_feats, token_size, beta=1.2, gamma=3.0):
    """s_lnd: (L, B, D_int) LND. ex_feats: (B, C, H, W) DINO features.
    Returns (B, H*W, N_cls) logits, at DINO's grid resolution."""
    last_blk = visual.transformer.resblocks[-1]
    x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s_lnd), clip_type='ProxyCLIP',
                            ex_feats=ex_feats, beta=beta, gamma=gamma, token_size=token_size)
    x = x.permute(1, 0, 2)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()
    return F.normalize(x, dim=-1) @ text_feats.T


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
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}  |  n_images={n_images}  |  ProxyCLIP')
    print(f'{"="*65}')

    print('[1/6] Loading data (both mask conventions, DINO resolution) ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip_nobg, masks_dino_nobg, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    _, masks_clip_withbg, masks_dino_withbg, _ = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=True)
    N = len(imgs)
    dino_grid = crop // 8

    print('[2/6] Loading CLIP + text prototypes ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'   # irrelevant during capture, see path_cpa.py note

    tf_withbg = encode_classes(model, tokenizer, classes_withbg)
    tf_nobg = encode_classes(model, tokenizer, classes_nobg)

    print('[3/6] Loading DINO ViT-B/8 ...')
    dino = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8', verbose=False)
    dino.eval().to(DEVICE)

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)
    n_layers = n_vis_all - 1
    n_evals = n_layers * (len(ALPHAS) ** 2 - 1) + 1
    print(f'  n_vis_blocks={n_vis_all}  n_layers={n_layers}  dino_grid={dino_grid}  evaluations={n_evals}')

    print('[4/6] Capturing paths + DINO features ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    all_ex_feats = []
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].cpu())
        all_ex_feats.append(compute_dino_feats(dino, batch, crop).cpu())
        if (b0 // BATCH) % 5 == 0 or b1 == N:
            print(f'  CAP {b1}/{N}')
    del dino
    torch.cuda.empty_cache()

    gpu_paths = {}
    for k in path_keys:
        gpu_paths[k] = torch.cat(all_paths[k], dim=1).to(DEVICE)
    D_internal = gpu_paths[path_keys[0]].shape[-1]
    n_patch = gpu_paths[path_keys[0]].shape[0]
    ex_feats_all = torch.cat(all_ex_feats, dim=0).to(DEVICE)   # (N, C, dino_grid, dino_grid)
    token_size = (crop // patch, crop // patch)

    def evaluate(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_withbg = run_proxyclip(visual, full, tf_withbg, ex_feats_all, token_size)
        logits_nobg = run_proxyclip(visual, full, tf_nobg, ex_feats_all, token_size)
        v_loc = foreground_iou(logits_withbg, masks_dino_withbg)
        v_align = pixel_acc_ratio(logits_nobg, masks_dino_nobg)
        v_seg = mean_iou(logits_withbg, masks_dino_withbg, n_classes_withbg)
        return v_loc, v_align, v_seg

    print('[5/6] Baseline (all weights=1) ...')
    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    v_loc_1, v_align_1, v_seg_1 = evaluate(base_sum)
    print(f'  locality={v_loc_1:.4f}  alignment={v_align_1:.4f}  segmentation(mIoU%)={v_seg_1:.2f}')

    print(f'[6/6] Sweeping {n_layers} layers x {len(ALPHAS)}x{len(ALPHAS)} attn/ffn grid ...')
    layer_results = {}
    for i in range(n_layers):
        attn_key = f'Layer_{i}_attn'
        ffn_key = f'Layer_{i}_ffn'
        attn_delta = gpu_paths[attn_key].float()
        ffn_delta = gpu_paths[ffn_key].float()

        grid = {'locality': [[None]*11 for _ in range(11)],
                'alignment': [[None]*11 for _ in range(11)],
                'segmentation': [[None]*11 for _ in range(11)]}
        for ia, a_attn in enumerate(ALPHAS):
            for jf, a_ffn in enumerate(ALPHAS):
                if a_attn == 1.0 and a_ffn == 1.0:
                    v_loc, v_align, v_seg = v_loc_1, v_align_1, v_seg_1
                else:
                    cumsum = base_sum - (1.0 - a_attn) * attn_delta - (1.0 - a_ffn) * ffn_delta
                    v_loc, v_align, v_seg = evaluate(cumsum)
                grid['locality'][ia][jf] = v_loc
                grid['alignment'][ia][jf] = v_align
                grid['segmentation'][ia][jf] = v_seg

        summary = {}
        for metric in ['locality', 'alignment', 'segmentation']:
            g = np.array(grid[metric])
            coupled_curve = [g[k, k] for k in range(11)]
            attn_only_curve = [g[k, 10] for k in range(11)]
            ffn_only_curve = [g[10, k] for k in range(11)]
            coupled_best = float(np.max(coupled_curve))
            decoupled_best = float(g.max())
            best_idx = np.unravel_index(np.argmax(g), g.shape)
            summary[metric] = {
                'coupled_curve': coupled_curve,
                'attn_only_curve': attn_only_curve,
                'ffn_only_curve': ffn_only_curve,
                'coupled_best': coupled_best,
                'decoupled_best': decoupled_best,
                'decoupling_gain': decoupled_best - coupled_best,
                'best_point': [ALPHAS[best_idx[0]], ALPHAS[best_idx[1]]],
            }
        layer_results[f'Layer_{i}'] = {'grid': grid, 'summary': summary}
        print(f'  Layer_{i}  seg_decoupling_gain={summary["segmentation"]["decoupling_gain"]:+.3f}  '
              f'best_point(attn,ffn)={summary["segmentation"]["best_point"]}')

    result = {
        '_n_images': N,
        '_alphas': ALPHAS,
        '_baseline_locality': v_loc_1,
        '_baseline_alignment': v_align_1,
        '_baseline_segmentation': v_seg_1,
        'n_layers': n_layers,
        'layers': layer_results,
    }
    out_path = os.path.join(out_dir, f'path_cpa_pair_{model_key}_s{dataset_size}_proxyclip.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')

    print('\n  layer    seg_decoupling_gain  loc_decoupling_gain  align_decoupling_gain')
    for i in range(n_layers):
        s = layer_results[f'Layer_{i}']['summary']
        print(f'  Layer_{i:<3d}  {s["segmentation"]["decoupling_gain"]:>19.3f}  {s["locality"]["decoupling_gain"]:>20.4f}  {s["alignment"]["decoupling_gain"]:>22.4f}')

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images)
