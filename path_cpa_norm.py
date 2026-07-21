#!/usr/bin/env python3
"""
path_cpa_norm.py

Norm-normalized Local IG: disentangles "Layer 10 matters because its
activation is large" from "Layer 10 is genuinely more sensitive to a
same-size perturbation."

path_cpa.py's `sensitivity` is a local finite-difference slope in RAW WEIGHT
space: (S(w=1.0) - S(w=0.9)) / 0.1, i.e. -dS/dw_l evaluated with a step of
Delta_w = 0.1 IDENTICAL for every path regardless of that path's own
activation scale. Since the actual perturbation injected into the residual
stream is Delta_w * delta_l (delta_l = that path's raw captured activation),
a path with 5x the activation norm gets a 5x larger absolute nudge for the
"same" Delta_w=0.1 step -- so raw sensitivity conflates "intrinsically more
fragile" with "just has a bigger dial."

Fix: freeze a per-path norm

    n_l = sqrt( mean( patch_path[:, 1:, :]**2 ) )      # CLS excluded

pooled over the WHOLE attribution dataset (not per-image, not per-alpha --
computed once from the same captured tensors path_cpa.py already holds in
memory, then held fixed for every delta step below).

Then parameterize the ablation by an ABSOLUTE, common-across-layers
perturbation size delta (same units as activation magnitude, same physical
size for every layer):

    w_l(delta) = 1 - delta / n_l

so delta/n_l is the FRACTION of that path's own norm being removed. A common
delta_step (same real value for every layer) translates into a *different*
w_l step per layer automatically -- large-norm layers get a smaller nominal
w-step for the same real nudge, small-norm layers get a bigger one. That is
exactly the correction we want.

  norm_sensitivity_l = (S(delta=0) - S(delta=delta_step)) / delta_step
                      = -(1/n_l) * dS/dw_l          (chain rule, see docstring
                        discussion in the conversation this script answers)

A short delta-sweep (K points, 0..delta_max) is also evaluated per path so a
robust local slope (linear-regression fit, less noisy than one 2-point
secant) and a norm-fair "importance" (trapz of S(delta) on the now-common
delta axis) can be reported alongside the single-step estimate.

Case interpretation (see conversation): compare norm_sensitivity ranking to
the EXISTING raw w-space sensitivity ranking already saved in
path_cpa_{model}_s{size}.json (loaded here, not recomputed):
  Case 1: Layer 10 (esp. ffn) still ranks on top after norm-fixing
          -> magnitude was NOT the explanation, Layer 10 is genuinely most
             attenuation-sensitive per unit of real signal removed.
  Case 2: Layer 9 and 10 become comparable
          -> some of the old ranking was a magnitude artifact, but the
             late-attn-block trend broadly survives.
  Case 3: Layer 10's edge disappears / ranking reshuffles a lot
          -> the old Local IG was largely explained by activation norm.

Usage:
  python path_cpa_norm.py --model vitb16 --dataset-size 300 --n-images 24
  python path_cpa_norm.py --model vitb16_metaclip
  python path_cpa_norm.py --model vitb16_openclip
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import path_cpa as cpa
import open_clip

MODELS = cpa.MODELS
BATCH = cpa.BATCH
DEVICE = cpa.DEVICE


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            step_frac=0.1, max_frac=0.5, n_grid=5):
    """
    step_frac : delta_step = step_frac * min_l(n_l)   (single-step estimator)
    max_frac  : delta_max  = max_frac  * min_l(n_l)   (multi-point sweep ceiling)
    n_grid    : number of delta points (incl. 0) used for the robust-slope /
                norm-fair-importance sweep.
    Using min_l(n_l) as the reference keeps w_l = 1 - delta/n_l >= 1-max_frac
    for EVERY path (the smallest-norm path sees the largest fractional cut,
    every larger-norm path a smaller one) -- never overshoots into negative
    weight territory for any path.
    """
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    print(f'\n{"="*70}')
    print(f'  path_cpa_norm  |  {model_key}  |  {cfg["model_type"]}  |  ImageNet-S{dataset_size}')
    print(f'{"="*70}')

    print('[1/6] Loading data ...')
    wnids, classes_withbg = pa.build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/6] Loading CLIP + text prototypes ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    tf_withbg = cpa.encode_classes(model, tokenizer, classes_withbg)
    tf_nobg = cpa.encode_classes(model, tokenizer, classes_nobg)

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)
    n_paths = len(path_keys)

    print('[3/6] Capturing paths ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].cpu())   # CLS already excluded here
        if (b0 // BATCH) % 5 == 0 or b1 == N:
            print(f'  CAP {b1}/{N}')
    gpu_paths = {}
    for k in path_keys:
        gpu_paths[k] = torch.cat(all_paths[k], dim=1).to(DEVICE)   # (N_patch, N, D) fp16
    D_internal = gpu_paths[path_keys[0]].shape[-1]

    print('[4/6] Freezing per-path dataset-pooled RMS norm n_l ...')
    n_l = {}
    for k in path_keys:
        v = gpu_paths[k].float()
        n_l[k] = float(v.pow(2).mean().sqrt().item())
    n_min = min(n_l.values())
    delta_step = step_frac * n_min
    delta_max = max_frac * n_min
    delta_grid = np.linspace(0.0, delta_max, n_grid).tolist()
    print(f'  n_l range: min={n_min:.5f}  max={max(n_l.values()):.5f}'
          f'  (ratio {max(n_l.values())/n_min:.2f}x)')
    print(f'  delta_step={delta_step:.5f}  delta_max={delta_max:.5f}  n_grid={n_grid}')

    def evaluate(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_withbg = pa.run_maskclip(visual, full, tf_withbg)
        logits_nobg = pa.run_maskclip(visual, full, tf_nobg)
        v_loc = cpa.foreground_iou(logits_withbg, masks_locality)
        v_align = cpa.pixel_acc_ratio(logits_nobg, masks_clip)
        v_seg = cpa.mean_iou(logits_withbg, masks_locality, n_classes_withbg)
        return v_loc, v_align, v_seg

    print('[5/6] Baseline (delta=0 for every path, shared point) ...')
    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    v_loc_0, v_align_0, v_seg_0 = evaluate(base_sum)
    print(f'  locality={v_loc_0:.4f}  alignment={v_align_0:.4f}  segmentation(mIoU%)={v_seg_0:.2f}')

    print(f'[6/6] Norm-fixed delta-sweep: {n_paths} paths x {n_grid} points ...')
    curves = {}
    for i, key in enumerate(path_keys):
        delta = gpu_paths[key].float()
        nl = n_l[key]
        loc_vals, align_vals, seg_vals = [], [], []
        for d in delta_grid:
            if d == 0.0:
                v_loc, v_align, v_seg = v_loc_0, v_align_0, v_seg_0
            else:
                frac = d / nl              # = 1 - w_l(d)
                cumsum = base_sum - frac * delta
                v_loc, v_align, v_seg = evaluate(cumsum)
            loc_vals.append(v_loc); align_vals.append(v_align); seg_vals.append(v_seg)
        curves[key] = {'delta_grid': delta_grid, 'n_l': nl,
                        'locality': loc_vals, 'alignment': align_vals, 'segmentation': seg_vals}
        if (i + 1) % 5 == 0 or i == n_paths - 1:
            print(f'  PATH {i+1}/{n_paths}  ({key})  n_l={nl:.5f}')

    def stats_for(curve_key):
        summ = {}
        for key in path_keys:
            vals = np.array(curves[key][curve_key])
            d = np.array(delta_grid)
            # single-step estimator (matches path_cpa's 2-point convention, but delta-normalized)
            step_sens = float((vals[0] - vals[1]) / (d[1] - d[0]))
            # robust local slope: linear-regression fit over the whole delta grid
            slope, intercept = np.polyfit(d, vals, 1)
            # norm-fair importance: trapz of S(delta) on the common delta axis
            norm_importance = float(np.trapz(vals, d))
            summ[key] = {
                'n_l': curves[key]['n_l'],
                'norm_sensitivity_step': step_sens,
                'norm_sensitivity_slope': float(-slope),   # sign convention: + = "removing this path hurts"
                'norm_importance': norm_importance,
                's_at_0': float(vals[0]),
                's_at_max': float(vals[-1]),
            }
        return summ

    summary = {ck: stats_for(ck) for ck in ('locality', 'alignment', 'segmentation')}

    result = {
        '_n_images': N, '_delta_grid': delta_grid, '_n_min': n_min,
        '_delta_step': delta_step, '_delta_max': delta_max,
        '_baseline_locality': v_loc_0, '_baseline_alignment': v_align_0,
        '_baseline_segmentation': v_seg_0,
        'path_keys': path_keys, 'n_l': n_l, 'curves': curves, 'summary': summary,
    }
    out_path = os.path.join(out_dir, f'path_cpa_norm_{model_key}_s{dataset_size}.json')
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')

    # ---- side-by-side vs the EXISTING (raw, un-normalized) path_cpa.py output ----
    raw_path = os.path.join(out_dir, f'path_cpa_{model_key}_s{dataset_size}.json')
    raw_sens = None
    if os.path.exists(raw_path):
        with open(raw_path) as f:
            raw = json.load(f)
        raw_sens = {k: raw['summary'][k]['segmentation']['sensitivity'] for k in path_keys}

    seg = summary['segmentation']
    print(f'\n  {"path":16s} {"n_l":>8s} {"raw_sens(w)":>12s} {"norm_sens(step)":>16s} {"norm_sens(slope)":>17s}')
    for key in path_keys:
        s = seg[key]
        rs = f'{raw_sens[key]:>12.3f}' if raw_sens else f'{"--":>12s}'
        print(f'  {key:16s} {s["n_l"]:>8.4f} {rs} {s["norm_sensitivity_step"]:>16.3f} {s["norm_sensitivity_slope"]:>17.3f}')

    if raw_sens:
        raw_rank = sorted(path_keys, key=lambda k: -raw_sens[k])
        norm_rank = sorted(path_keys, key=lambda k: -seg[k]['norm_sensitivity_slope'])
        print(f'\n  raw-sensitivity  top-5: {raw_rank[:5]}')
        print(f'  norm-sensitivity top-5: {norm_rank[:5]}')
        l9a, l10a = seg.get('Layer_9_attn'), seg.get('Layer_10_attn')
        l9f, l10f = seg.get('Layer_9_ffn'), seg.get('Layer_10_ffn')
        if l10f:
            print(f'\n  Layer_10_ffn : raw={raw_sens["Layer_10_ffn"]:+.3f}  norm(slope)={l10f["norm_sensitivity_slope"]:+.3f}')
        if l9f:
            print(f'  Layer_9_ffn  : raw={raw_sens["Layer_9_ffn"]:+.3f}  norm(slope)={l9f["norm_sensitivity_slope"]:+.3f}')
        if l10a:
            print(f'  Layer_10_attn: raw={raw_sens["Layer_10_attn"]:+.3f}  norm(slope)={l10a["norm_sensitivity_slope"]:+.3f}')
        if l9a:
            print(f'  Layer_9_attn : raw={raw_sens["Layer_9_attn"]:+.3f}  norm(slope)={l9a["norm_sensitivity_slope"]:+.3f}')

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--step-frac', type=float, default=0.1)
    parser.add_argument('--max-frac', type=float, default=0.5)
    parser.add_argument('--n-grid', type=int, default=5)
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            step_frac=args.step_frac, max_frac=args.max_frac, n_grid=args.n_grid)
