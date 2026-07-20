#!/usr/bin/env python3
"""
path_cpa_pair.py

Extends path_cpa.py to test attn/ffn coupling within the same layer: for
each layer i, sweep BOTH Layer_i_attn's weight (alpha_attn) and
Layer_i_ffn's weight (alpha_ffn) over an 11x11 grid (every other path held
at baseline weight 1.0, exactly like path_cpa.py), tracing Locality/
Alignment/Segmentation as a 2D response SURFACE instead of a 1D curve.

From that surface, per layer:
  coupled_curve   = the diagonal (alpha_attn == alpha_ffn) -- "reduce both by
                     the same amount", directly comparable to slope-style
                     weight schemes that never split attn from ffn.
  attn_only_curve = the row where alpha_ffn=1.0 (only attn varies) -- should
                     closely match path_cpa.py's own Layer_i_attn curve, a
                     built-in sanity check.
  ffn_only_curve  = the column where alpha_attn=1.0 (only ffn varies) --
                     likewise should match path_cpa.py's Layer_i_ffn curve.
  coupled_best    = max over the diagonal
  decoupled_best  = max over the WHOLE grid
  decoupling_gain = decoupled_best - coupled_best -- how much extra
                     performance is left on the table by forcing attn_i and
                     ffn_i to share one weight. ~0 means it's safe to tie
                     them together; a large positive value means they
                     genuinely need independent weights.
  best_point      = (alpha_attn*, alpha_ffn*) that achieves decoupled_best

Usage:
  python path_cpa_pair.py --model vitb16 --dataset-size 300 --n-images 24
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
    n_layers = n_vis_all - 1
    n_evals = n_layers * (len(ALPHAS) ** 2 - 1) + 1
    print(f'  n_vis_blocks={n_vis_all}  n_layers={n_layers}  evaluations={n_evals}')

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
        return v_loc, v_align, v_seg

    print('[4/5] Baseline (all weights=1) ...')
    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    v_loc_1, v_align_1, v_seg_1 = evaluate(base_sum)
    print(f'  locality={v_loc_1:.4f}  alignment={v_align_1:.4f}  segmentation(mIoU%)={v_seg_1:.2f}')

    print(f'[5/5] Sweeping {n_layers} layers x {len(ALPHAS)}x{len(ALPHAS)} attn/ffn grid ...')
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
            g = np.array(grid[metric])   # g[ia][jf]
            coupled_curve = [g[k, k] for k in range(11)]
            attn_only_curve = [g[k, 10] for k in range(11)]   # ffn=1.0, attn=alpha
            ffn_only_curve = [g[10, k] for k in range(11)]    # attn=1.0, ffn=alpha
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
    ct_tag = '' if clip_type == 'MaskCLIP' else f'_{clip_type.lower()}'
    out_path = os.path.join(out_dir, f'path_cpa_pair_{model_key}_s{dataset_size}{ct_tag}.json')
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
    parser.add_argument('--clip-type', default='MaskCLIP', choices=['MaskCLIP', 'ClearCLIP', 'SCLIP'])
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            clip_type=args.clip_type)
