#!/usr/bin/env python3
"""
path_text_shapley_ig_coupled.py

Same methodology as path_text_shapley_ig.py (TEXT-path Shapley value K=100
+ Local IG, using visual_alignment and neg_interclass_sim as value
functions), but with attn_i and ffn_i of the SAME text layer COUPLED into
one group instead of treated as two independent paths -- mirrors the
vision-side CPA-Pair question ("does the same layer's attn/ffn need
independent weights, or is moving them together just as good?"), this time
for the text encoder.

Groups: ['embed', 'Layer_0', 'Layer_1', ..., 'Layer_{L-1}'] (embed stays a
singleton; every other group = {Layer_i_attn, Layer_i_ffn} sharing ONE
weight). Shapley coalitions and Local IG attenuation are defined over these
G = L+1 groups instead of the P = 2L+1 individual paths -- a group's weight
is applied identically to both its attn and ffn member paths when
reconstructing the text embedding.

Usage:
  python path_text_shapley_ig_coupled.py --model vitb16 --dataset-size 300 --n-images 24 \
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
from path_local_ig_text import capture_text_paths
from path_text_shapley_ig import (
    get_fixed_vision_embeddings, build_reconstruct_fn, build_value_fns,
    local_integrated_gradients,
)

MODELS    = pa.MODELS
TEMPLATES = pa.TEMPLATES
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE


def make_group_expander(path_keys, groups, group_to_paths):
    """Returns expand(group_w) -> path_w, mapping each group's scalar weight
    onto all its member paths' positions in path_keys order."""
    P = len(path_keys)
    G = len(groups)
    idx_of_path = {k: i for i, k in enumerate(path_keys)}
    # membership[g] = list of path indices belonging to group g
    membership = [[idx_of_path[pk] for pk in group_to_paths[g]] for g in groups]

    def expand(group_w):
        path_w = torch.zeros(P, device=group_w.device, dtype=group_w.dtype)
        for gi, member_idxs in enumerate(membership):
            for pi in member_idxs:
                path_w[pi] = group_w[gi]
        return path_w

    return expand


@torch.no_grad()
def run_shapley_coupled(visual_align_fn, interclass_fn, expand, groups, n_perms=100, seed=0):
    rng = np.random.RandomState(seed)
    G = len(groups)
    idx_of = {g: i for i, g in enumerate(groups)}

    zero_w = torch.zeros(G, device=DEVICE)
    one_w = torch.ones(G, device=DEVICE)
    v0_align = visual_align_fn(expand(zero_w)).item()
    v0_ic = interclass_fn(expand(zero_w)).item()
    v1_align = visual_align_fn(expand(one_w)).item()
    v1_ic = interclass_fn(expand(one_w)).item()
    print(f'  v(empty): align={v0_align:.5f}  interclass={v0_ic:.5f}')
    print(f'  v(full):  align={v1_align:.5f}  interclass={v1_ic:.5f}')

    shap_align = {g: 0.0 for g in groups}
    shap_ic = {g: 0.0 for g in groups}

    for p in range(n_perms):
        perm = groups.copy()
        rng.shuffle(perm)
        w = torch.zeros(G, device=DEVICE)
        prev_align, prev_ic = v0_align, v0_ic
        for g in perm:
            w[idx_of[g]] = 1.0
            pw = expand(w)
            cur_align = visual_align_fn(pw).item()
            cur_ic = interclass_fn(pw).item()
            shap_align[g] += (cur_align - prev_align)
            shap_ic[g] += (cur_ic - prev_ic)
            prev_align, prev_ic = cur_align, cur_ic
        if (p + 1) % 20 == 0 or p == n_perms - 1:
            print(f'  PERM {p+1}/{n_perms}  (full: align={prev_align:.5f} ic={prev_ic:.5f})')

    for g in groups:
        shap_align[g] /= n_perms
        shap_ic[g] /= n_perms
    return {'v_empty_align': v0_align, 'v_full_align': v1_align,
            'v_empty_interclass': v0_ic, 'v_full_interclass': v1_ic,
            'shapley_align': shap_align, 'shapley_interclass': shap_ic}


def run_local_ig_coupled(visual_align_fn, interclass_fn, expand, groups, target_value=0.5, n_steps=50):
    G = len(groups)
    reference = torch.ones(G, device=DEVICE)

    def score_align(gw):
        return visual_align_fn(expand(gw))

    def score_ic(gw):
        return interclass_fn(expand(gw))

    individual = {}
    for idx, g in enumerate(groups):
        target = reference.clone()
        target[idx] = target_value
        r_align = local_integrated_gradients(score_align, reference, target, n_steps)
        r_ic = local_integrated_gradients(score_ic, reference, target, n_steps)
        individual[g] = {
            'visual_alignment': {'lig': r_align['attribution'][idx].item(), 'score_diff': r_align['score_difference'],
                                  'completeness_error': r_align['completeness_error']},
            'interclass': {'lig': r_ic['attribution'][idx].item(), 'score_diff': r_ic['score_difference'],
                            'completeness_error': r_ic['completeness_error']},
        }
        print(f'  {g:12s} align_LIG={r_align["attribution"][idx].item():+.5f} '
              f'(err={r_align["completeness_error"]:+.1e})   '
              f'ic_LIG={r_ic["attribution"][idx].item():+.5f} (err={r_ic["completeness_error"]:+.1e})')
    return individual


def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            n_perms=100, target_value=0.5, n_steps=50, seed=0):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  TEXT Shapley+LIG COUPLED (attn_i+ffn_i as one group)')
    print(f'  n_images={n_images}  n_perms={n_perms}  target={target_value}  n_steps={n_steps}')
    print(f'{"="*65}')

    print('[1/5] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/5] Loading CLIP ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    print('[3/5] Fixed vision embeddings (vision paths at baseline=1.0) ...')
    fixed_img_emb_nobg = get_fixed_vision_embeddings(model, visual, imgs, N)

    print('[4/5] Capturing text paths (fp32) ...')
    paths, toks, n_cls_wb, n_tmpl = capture_text_paths(model, tokenizer, classes_withbg)
    n_text_layers = len(model.transformer.resblocks)
    path_keys = ['embed'] + [f'Layer_{i}_{t}' for i in range(n_text_layers) for t in ('attn', 'ffn')]
    groups = ['embed'] + [f'Layer_{i}' for i in range(n_text_layers)]
    group_to_paths = {'embed': ['embed']}
    for i in range(n_text_layers):
        group_to_paths[f'Layer_{i}'] = [f'Layer_{i}_attn', f'Layer_{i}_ffn']
    print(f'  n_text_layers={n_text_layers}  n_paths={len(path_keys)}  n_groups={len(groups)}')

    reconstruct_text = build_reconstruct_fn(model, paths, toks, n_cls_wb, n_tmpl, path_keys)
    visual_align_fn, interclass_fn = build_value_fns(reconstruct_text, fixed_img_emb_nobg, masks_clip)
    expand = make_group_expander(path_keys, groups, group_to_paths)

    print(f'[5a/5] Shapley (coupled groups, {n_perms} permutations) ...')
    shap = run_shapley_coupled(visual_align_fn, interclass_fn, expand, groups, n_perms=n_perms, seed=seed)
    eff_align = sum(shap['shapley_align'].values())
    eff_ic = sum(shap['shapley_interclass'].values())
    print(f'  efficiency check: sum(shapley_align)={eff_align:.5f} vs v_full-v_empty='
          f'{shap["v_full_align"]-shap["v_empty_align"]:.5f}')
    print(f'  efficiency check: sum(shapley_interclass)={eff_ic:.5f} vs v_full-v_empty='
          f'{shap["v_full_interclass"]-shap["v_empty_interclass"]:.5f}')

    print(f'[5b/5] Local IG (coupled groups, target={target_value}, n_steps={n_steps}) ...')
    lig = run_local_ig_coupled(visual_align_fn, interclass_fn, expand, groups,
                                target_value=target_value, n_steps=n_steps)

    result = {'_n_images': N, '_n_perms': n_perms, '_target_value': target_value, '_n_steps': n_steps,
              'groups': groups, 'shapley': shap, 'local_ig': lig}
    out_path = os.path.join(out_dir, f'path_text_shapley_ig_coupled_{model_key}_s{dataset_size}.json')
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
