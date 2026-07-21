#!/usr/bin/env python3
"""
path_vision_shapley_ig_coupled.py

VISION-side counterpart to path_text_shapley_ig_coupled.py: Shapley value
(K=100 Monte Carlo permutation, using the standard HARD locality/alignment
metrics from path_shapley.py) AND Local Integrated Gradients (weight 1.0 ->
0.5, using the differentiable soft-IoU/cosine surrogates from
path_local_ig.py), computed with attn_i and ffn_i of the SAME vision layer
COUPLED into one group instead of treated as two independent paths --
mirrors the text-side question ("does coupling attn+ffn hide or preserve
each one's individual importance?") but for vision, and is directly
comparable against this session's earlier CPA-Pair decoupling_gain results
and the individual-path path_shapley.py / path_local_ig.py runs.

Groups: ['conv', 'Layer_0', ..., 'Layer_{L-1}'] (conv stays a singleton;
every other group = {Layer_i_attn, Layer_i_ffn} sharing ONE weight).

Usage:
  python path_vision_shapley_ig_coupled.py --model vitb16 --dataset-size 300 --n-images 24 \
      --n-perms 100 --target-value 0.5 --n-steps 50
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from imagenet_s_utils import build_classes
from path_local_ig import encode_classes, _capture_paths, build_score_fns, local_integrated_gradients

MODELS    = pa.MODELS
TEMPLATES = pa.TEMPLATES
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE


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


def make_group_expander(path_keys, groups, group_to_paths):
    P = len(path_keys)
    idx_of_path = {k: i for i, k in enumerate(path_keys)}
    membership = [[idx_of_path[pk] for pk in group_to_paths[g]] for g in groups]

    def expand(group_w):
        path_w = torch.zeros(P, device=group_w.device, dtype=group_w.dtype)
        for gi, member_idxs in enumerate(membership):
            for pi in member_idxs:
                path_w[pi] = group_w[gi]
        return path_w

    return expand


@torch.no_grad()
def run_shapley_coupled(visual, gpu_paths, path_keys, groups, expand, tf_withbg, tf_nobg,
                         masks_locality, masks_clip, n_perms=100, seed=0):
    rng = np.random.RandomState(seed)
    G = len(groups)
    idx_of = {g: i for i, g in enumerate(groups)}
    N_patch, N, D = gpu_paths[path_keys[0]].shape
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)  # (P, N_patch, N, D) fp32

    def evaluate(group_w):
        path_w = expand(group_w)
        s = torch.einsum('p, p n b d -> n b d', path_w, stacked).half()
        cls_row = torch.zeros((1, N, D), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_withbg = pa.run_maskclip(visual, full, tf_withbg)
        logits_nobg = pa.run_maskclip(visual, full, tf_nobg)
        v_loc = foreground_iou(logits_withbg, masks_locality)
        v_align = pixel_acc_ratio(logits_nobg, masks_clip)
        return v_loc, v_align

    zero_w = torch.zeros(G, device=DEVICE)
    one_w = torch.ones(G, device=DEVICE)
    v0_loc, v0_align = evaluate(zero_w)
    v1_loc, v1_align = evaluate(one_w)
    print(f'  v(empty): loc={v0_loc:.4f}  align={v0_align:.4f}')
    print(f'  v(full):  loc={v1_loc:.4f}  align={v1_align:.4f}')

    shap_loc = {g: 0.0 for g in groups}
    shap_align = {g: 0.0 for g in groups}

    for p in range(n_perms):
        perm = groups.copy()
        rng.shuffle(perm)
        w = torch.zeros(G, device=DEVICE)
        prev_loc, prev_align = v0_loc, v0_align
        for g in perm:
            w[idx_of[g]] = 1.0
            cur_loc, cur_align = evaluate(w)
            shap_loc[g] += (cur_loc - prev_loc)
            shap_align[g] += (cur_align - prev_align)
            prev_loc, prev_align = cur_loc, cur_align
        if (p + 1) % 20 == 0 or p == n_perms - 1:
            print(f'  PERM {p+1}/{n_perms}  (full: loc={prev_loc:.4f} align={prev_align:.4f})')

    for g in groups:
        shap_loc[g] /= n_perms
        shap_align[g] /= n_perms
    return {'v_empty_loc': v0_loc, 'v_full_loc': v1_loc,
            'v_empty_align': v0_align, 'v_full_align': v1_align,
            'shapley_locality': shap_loc, 'shapley_alignment': shap_align}


def run_local_ig_coupled(diff_locality, diff_alignment, expand, groups, target_value=0.5, n_steps=50):
    G = len(groups)
    reference = torch.ones(G, device=DEVICE)

    def score_loc(gw):
        return diff_locality(expand(gw))

    def score_align(gw):
        return diff_alignment(expand(gw))

    individual = {}
    for idx, g in enumerate(groups):
        target = reference.clone()
        target[idx] = target_value
        r_loc = local_integrated_gradients(score_loc, reference, target, n_steps)
        r_align = local_integrated_gradients(score_align, reference, target, n_steps)
        individual[g] = {
            'locality': {'lig': r_loc['attribution'][idx].item(), 'score_diff': r_loc['score_difference'],
                         'completeness_error': r_loc['completeness_error']},
            'alignment': {'lig': r_align['attribution'][idx].item(), 'score_diff': r_align['score_difference'],
                          'completeness_error': r_align['completeness_error']},
        }
        print(f'  {g:12s} loc_LIG={r_loc["attribution"][idx].item():+.5f} (err={r_loc["completeness_error"]:+.1e})   '
              f'align_LIG={r_align["attribution"][idx].item():+.5f} (err={r_align["completeness_error"]:+.1e})')
    return individual


def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            n_perms=100, target_value=0.5, n_steps=50, seed=0):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  VISION Shapley+LIG COUPLED (attn_i+ffn_i as one group)')
    print(f'  n_images={n_images}  n_perms={n_perms}  target={target_value}  n_steps={n_steps}')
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
    groups = ['conv'] + [f'Layer_{i}' for i in range(n_layers)]
    group_to_paths = {'conv': ['conv']}
    for i in range(n_layers):
        group_to_paths[f'Layer_{i}'] = [f'Layer_{i}_attn', f'Layer_{i}_ffn']
    print(f'  n_vis_blocks={n_vis_all}  n_paths={len(path_keys)}  n_groups={len(groups)}')

    print('[3/5] Capturing paths (fp32) ...')
    gpu_paths = _capture_paths(model, visual, path_keys, imgs, N)
    expand = make_group_expander(path_keys, groups, group_to_paths)

    print(f'[4a/5] Shapley (coupled groups, {n_perms} permutations) ...')
    shap = run_shapley_coupled(visual, gpu_paths, path_keys, groups, expand, tf_withbg, tf_nobg,
                                masks_locality, masks_clip, n_perms=n_perms, seed=seed)
    eff_loc = sum(shap['shapley_locality'].values())
    eff_align = sum(shap['shapley_alignment'].values())
    print(f'  efficiency check: sum(shapley_locality)={eff_loc:.5f} vs v_full-v_empty='
          f'{shap["v_full_loc"]-shap["v_empty_loc"]:.5f}')
    print(f'  efficiency check: sum(shapley_alignment)={eff_align:.5f} vs v_full-v_empty='
          f'{shap["v_full_align"]-shap["v_empty_align"]:.5f}')

    print(f'[4b/5] Local IG (coupled groups, target={target_value}, n_steps={n_steps}) ...')
    diff_locality, diff_alignment = build_score_fns(
        visual, gpu_paths, path_keys, tf_withbg, tf_nobg, masks_locality, masks_clip, n_classes_withbg)
    lig = run_local_ig_coupled(diff_locality, diff_alignment, expand, groups,
                                target_value=target_value, n_steps=n_steps)

    result = {'_n_images': N, '_n_perms': n_perms, '_target_value': target_value, '_n_steps': n_steps,
              'groups': groups, 'shapley': shap, 'local_ig': lig}
    out_path = os.path.join(out_dir, f'path_vision_shapley_ig_coupled_{model_key}_s{dataset_size}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--n-perms', type=int, default=100)
    parser.add_argument('--target-value', type=float, default=0.5)
    parser.add_argument('--n-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            n_perms=args.n_perms, target_value=args.target_value, n_steps=args.n_steps, seed=args.seed)
