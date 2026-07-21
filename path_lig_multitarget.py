#!/usr/bin/env python3
"""
path_lig_multitarget.py

Tests whether Local IG's target_value=0.5 (a fairly aggressive attenuation)
is what's causing its "don't reduce ffn" signal to disagree with the
empirically-best ProxyCLIP weight (which DOES reduce both attn and ffn a
bit). Computes LIG at several target values (e.g. 0.9, 0.7, 0.5, 0.3) for a
small set of key paths only (to keep this cheap), on a real segmentation
dataset (reuses path_shapley_ig_realdata.py's data loading and
differentiable score functions).

If LIG's sign/magnitude for ffn paths shifts meaningfully as target moves
from 0.9 (near-baseline local slope, ~ CPA's "sensitivity") toward 0.5/0.3
(further attenuation), that's direct evidence the v(w) response curve is
non-monotonic / saturating rather than simply linear-negative, which would
explain the apparent conflict with the real weight-search result.

Usage:
  python path_lig_multitarget.py --model vitb16 --dataset voc21 --n-images 24 \
      --targets 0.9,0.7,0.5,0.3 --paths Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn
"""
import os, sys, json, argparse
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_shapley_ig_realdata import (
    DATASETS, _read_classes, load_seg_data, encode_classes, local_integrated_gradients,
)

MODELS = pa.MODELS
BATCH  = pa.BATCH
DEVICE = pa.DEVICE
LOGIT_SCALE = 40.0


def analyze(model_key, dataset_key, out_dir='path_analysis_results', n_images=24,
            targets=(0.9, 0.7, 0.5, 0.3), n_steps=50,
            path_subset=('Layer_9_attn', 'Layer_9_ffn', 'Layer_10_attn', 'Layer_10_ffn')):
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {dataset_key}  |  Multi-target Local IG')
    print(f'  targets={targets}  paths={path_subset}  n_images={n_images}')
    print(f'{"="*65}')

    print('[1/4] Loading data ...')
    imgs, masks = load_seg_data(dataset_key, n_images, crop, patch)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)

    print('[2/4] Loading CLIP + text prototypes ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    tf_all = encode_classes(model, tokenizer, classes)
    if dcfg['has_background']:
        tf_align = tf_all[1:]
        align_offset = 1
    else:
        tf_align = tf_all
        align_offset = 0

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)
    P = len(path_keys)

    print('[3/4] Capturing paths (fp32) ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())
        print(f'  CAP {b1}/{N}')
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    last_blk = visual.transformer.resblocks[-1]
    last_blk.float()
    visual.ln_post.float()
    proj_f32 = visual.proj.float()
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)

    import numpy as np
    gt_valid = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
    gt_cls_all = torch.zeros(N, N_patch, dtype=torch.long, device=DEVICE)
    for b in range(N):
        gt = masks[b].ravel()
        valid = gt != dcfg['ignore_index']
        gt_valid[b] = torch.from_numpy(valid).to(DEVICE)
        gt_safe = gt.copy(); gt_safe[~valid] = 0
        gt_cls_all[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)

    if dcfg['has_background']:
        align_valid = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
        gt_cls_align = torch.zeros(N, N_patch, dtype=torch.long, device=DEVICE)
        for b in range(N):
            gt = masks[b].ravel()
            valid = (gt != dcfg['ignore_index']) & (gt != 0)
            align_valid[b] = torch.from_numpy(valid).to(DEVICE)
            gt_safe = np.where(valid, gt - 1, 0)
            gt_cls_align[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)
    else:
        align_valid = gt_valid
        gt_cls_align = gt_cls_all

    def reconstruct(weights):
        s = torch.einsum('p, p n b d -> n b d', weights, stacked)
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        x = visual.custom_attn(last_blk.attn, last_blk.ln_1(full), clip_type='MaskCLIP')
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x)
        x = x @ proj_f32
        return torch.nn.functional.normalize(x, dim=-1)

    def diff_miou(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_all.T
        probs = torch.nn.functional.softmax(logits * LOGIT_SCALE, dim=-1)
        p_true = probs.gather(2, gt_cls_all.unsqueeze(-1)).squeeze(-1)
        return p_true[gt_valid].mean()

    def diff_align(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_align.T
        cos = logits.gather(2, gt_cls_align.unsqueeze(-1)).squeeze(-1)
        return cos[align_valid].mean()

    print(f'[4/4] Multi-target Local IG ...')
    reference = torch.ones(P, device=DEVICE)
    result = {}
    for pk in path_subset:
        idx = path_keys.index(pk)
        result[pk] = {}
        for tval in targets:
            target = reference.clone()
            target[idx] = tval
            r_miou = local_integrated_gradients(diff_miou, reference, target, n_steps)
            r_align = local_integrated_gradients(diff_align, reference, target, n_steps)
            result[pk][tval] = {
                'miou': {'lig': r_miou['attribution'][idx].item(), 'score_diff': r_miou['score_difference']},
                'alignment': {'lig': r_align['attribution'][idx].item(), 'score_diff': r_align['score_difference']},
                # normalized "average slope" over the [target,1.0] interval, comparable across
                # different target values since raw LIG scales with (1-target)
                'miou_avg_slope': r_miou['score_difference'] / (tval - 1.0),
                'align_avg_slope': r_align['score_difference'] / (tval - 1.0),
            }
            print(f'  {pk:16s} target={tval:.2f}  miou_LIG={r_miou["attribution"][idx].item():+.5f}  '
                  f'(avg_slope={result[pk][tval]["miou_avg_slope"]:+.5f})   '
                  f'align_LIG={r_align["attribution"][idx].item():+.5f}  '
                  f'(avg_slope={result[pk][tval]["align_avg_slope"]:+.5f})')
        print()

    out_path = os.path.join(out_dir, f'path_lig_multitarget_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump({'_n_images': N, '_targets': list(targets), '_n_steps': n_steps, 'result': result}, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--targets', default='0.9,0.7,0.5,0.3')
    parser.add_argument('--n-steps', type=int, default=50)
    parser.add_argument('--paths', default='Layer_9_attn,Layer_9_ffn,Layer_10_attn,Layer_10_ffn')
    args = parser.parse_args()
    targets = tuple(float(t) for t in args.targets.split(','))
    path_subset = tuple(args.paths.split(','))
    analyze(args.model, args.dataset, out_dir=args.out_dir, n_images=args.n_images,
            targets=targets, n_steps=args.n_steps, path_subset=path_subset)
