#!/usr/bin/env python3
"""
path_single_path_solo_text.py

TEXT single-path SOLO contribution: for each text path i (embed + every
layer's attn/ffn), evaluate visual_alignment and neg_interclass_sim with
ONLY that path active (weight=1.0) and every OTHER text path OFF (0.0) --
vision paths stay at their fixed baseline=1.0 reconstruction throughout
(same convention as path_text_shapley_ig.py). This is v({i}), the
singleton-coalition value, NOT the marginal drop-from-full-set framing.

Usage:
  python path_single_path_solo_text.py --model vitb16 --dataset-size 300 --n-images 24
"""
import os, sys, json, argparse
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from imagenet_s_utils import build_classes
from path_local_ig_text import capture_text_paths
from path_text_shapley_ig import get_fixed_vision_embeddings, build_reconstruct_fn, build_value_fns

MODELS = pa.MODELS
DEVICE = pa.DEVICE


@torch.no_grad()
def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}\n  {model_key} | TEXT single-path SOLO | ImageNet-S{dataset_size} '
          f'| n_images={n_images}\n{"="*65}')

    print('[1/4] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/4] Loading CLIP ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    print('[3/4] Fixed vision embeddings + capturing text paths ...')
    fixed_img_emb_nobg = get_fixed_vision_embeddings(model, visual, imgs, N)
    paths, toks, n_cls_wb, n_tmpl = capture_text_paths(model, tokenizer, classes_withbg)
    n_text_layers = len(model.transformer.resblocks)
    path_keys = ['embed'] + [f'Layer_{i}_{t}' for i in range(n_text_layers) for t in ('attn', 'ffn')]
    P = len(path_keys)
    print(f'  n_text_layers={n_text_layers}  n_paths={P}')

    reconstruct_text = build_reconstruct_fn(model, paths, toks, n_cls_wb, n_tmpl, path_keys)
    visual_align_fn, interclass_fn = build_value_fns(reconstruct_text, fixed_img_emb_nobg, masks_clip)

    print('[4/4] v(empty), v(full), v({i}) for every text path i ...')
    zero_w = torch.zeros(P, device=DEVICE)
    v0_align = visual_align_fn(zero_w).item()
    v0_ic = interclass_fn(zero_w).item()
    full_w = torch.ones(P, device=DEVICE)
    vfull_align = visual_align_fn(full_w).item()
    vfull_ic = interclass_fn(full_w).item()
    print(f'  v_empty: align={v0_align:.4f} interclass={v0_ic:.4f}   '
          f'v_full: align={vfull_align:.4f} interclass={vfull_ic:.4f}')

    solo_align, solo_ic = {}, {}
    for i, k in enumerate(path_keys):
        w = torch.zeros(P, device=DEVICE)
        w[i] = 1.0
        v_align = visual_align_fn(w).item()
        v_ic = interclass_fn(w).item()
        solo_align[k] = v_align
        solo_ic[k] = v_ic
        print(f'  {k:16s} solo_visual_align={v_align:.5f}  solo_interclass={v_ic:.5f}')

    result = {
        '_n_images': N, '_dataset_size': dataset_size,
        'v_empty_align': v0_align, 'v_empty_interclass': v0_ic,
        'v_full_align': vfull_align, 'v_full_interclass': vfull_ic,
        'path_keys': path_keys,
        'solo_visual_align': solo_align, 'solo_interclass': solo_ic,
    }
    out_path = os.path.join(out_dir, f'path_single_path_solo_text_{model_key}_s{dataset_size}.json')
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
    args = parser.parse_args()
    analyze(args.model, args.out_dir, args.dataset_size, args.n_images)
