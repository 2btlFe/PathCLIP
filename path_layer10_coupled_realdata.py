#!/usr/bin/env python3
"""
path_layer10_coupled_realdata.py

Tests what happens when Layer_10_attn and Layer_10_ffn are changed
TOGETHER (as one coupled unit) instead of independently, on the real
segmentation datasets -- directly following up on the finding that
Layer_10_attn is universally over-weighted (positive LIG) while
Layer_10_ffn is universally important (negative LIG) except on Cityscapes.

For each dataset, reuses path_shapley_ig_realdata.py's capture + score
machinery to compute:
  v_full            : baseline (all paths = 1.0)
  v_drop_attn        : Layer_10_attn -> 0, everything else at baseline
  v_drop_ffn         : Layer_10_ffn -> 0, everything else at baseline
  v_drop_both        : BOTH -> 0, everything else at baseline
  I_pair = v_full - v_drop_attn - v_drop_ffn + v_drop_both
           (CPI-style pairwise interaction: >0 = synergy/complementary,
           <0 = redundancy/mutual backup -- see this session's earlier
           Continuous Path Interaction analysis)
  coupled Local IG   : both Layer_10_attn and Layer_10_ffn attenuated
                       1.0 -> target_value SIMULTANEOUSLY, reporting the
                       GROUP's total attribution (sum of both indices'
                       gradient-integrated contributions along that joint
                       path) -- directly comparable against the sum of the
                       two paths' INDIVIDUAL Local IG values already
                       computed (attn positive, ffn negative almost
                       everywhere).

Usage:
  python path_layer10_coupled_realdata.py --model vitb16 --dataset voc21 --n-images 24 \
      --target-value 0.5 --n-steps 50
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_shapley_ig_realdata import (
    DATASETS, _read_classes, load_seg_data, encode_classes,
    mean_iou, pixel_acc, local_integrated_gradients, LOGIT_SCALE,
)

MODELS = pa.MODELS
BATCH  = pa.BATCH
DEVICE = pa.DEVICE


def analyze(model_key, dataset_key, out_dir='path_analysis_results', n_images=24,
            target_value=0.5, n_steps=50):
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {dataset_key}  |  Layer_10 attn+ffn coupled test')
    print(f'{"="*65}')

    print('[1/5] Loading data ...')
    imgs, masks = load_seg_data(dataset_key, n_images, crop, patch)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)

    print('[2/5] Loading CLIP + text prototypes ...')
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
    idx_attn = path_keys.index('Layer_10_attn')
    idx_ffn = path_keys.index('Layer_10_ffn')

    print('[3/5] Capturing paths (fp32) ...')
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
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    def evaluate_discrete(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_all = pa.run_maskclip(visual, full, tf_all)
        logits_align = pa.run_maskclip(visual, full, tf_align)
        v_miou = mean_iou(logits_all, masks, n_classes, dcfg['ignore_index'])
        if dcfg['has_background']:
            align_masks = [np.where(m == 0, dcfg['ignore_index'], m - align_offset) for m in masks]
        else:
            align_masks = masks
        c, t = pixel_acc(logits_align, align_masks, dcfg['ignore_index'])
        v_align = c / t if t > 0 else 0.0
        return v_miou, v_align

    print('[4/5] Corner values (v_full, v_drop_attn, v_drop_ffn, v_drop_both) ...')
    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    attn_delta = gpu_paths['Layer_10_attn'].float()
    ffn_delta = gpu_paths['Layer_10_ffn'].float()

    v_full = evaluate_discrete(base_sum)
    v_drop_attn = evaluate_discrete(base_sum - attn_delta)
    v_drop_ffn = evaluate_discrete(base_sum - ffn_delta)
    v_drop_both = evaluate_discrete(base_sum - attn_delta - ffn_delta)

    interaction = {
        'miou': v_full[0] - v_drop_attn[0] - v_drop_ffn[0] + v_drop_both[0],
        'alignment': v_full[1] - v_drop_attn[1] - v_drop_ffn[1] + v_drop_both[1],
    }
    print(f'  v_full:       mIoU={v_full[0]:.3f}  align={v_full[1]:.4f}')
    print(f'  v_drop_attn:  mIoU={v_drop_attn[0]:.3f}  align={v_drop_attn[1]:.4f}')
    print(f'  v_drop_ffn:   mIoU={v_drop_ffn[0]:.3f}  align={v_drop_ffn[1]:.4f}')
    print(f'  v_drop_both:  mIoU={v_drop_both[0]:.3f}  align={v_drop_both[1]:.4f}')
    print(f'  I_pair (interaction): mIoU={interaction["miou"]:+.3f}  align={interaction["alignment"]:+.4f}')
    print(f'    (>0 synergy/complementary, <0 redundancy/mutual backup)')

    print(f'[5/5] Coupled Local IG (both -> {target_value} simultaneously, n_steps={n_steps}) ...')
    last_blk = visual.transformer.resblocks[-1]
    last_blk.float()
    visual.ln_post.float()
    proj_f32 = visual.proj.float()
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)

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
        return F.normalize(x, dim=-1)

    def diff_miou(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_all.T
        probs = F.softmax(logits * LOGIT_SCALE, dim=-1)
        p_true = probs.gather(2, gt_cls_all.unsqueeze(-1)).squeeze(-1)
        return p_true[gt_valid].mean()

    def diff_align(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_align.T
        cos = logits.gather(2, gt_cls_align.unsqueeze(-1)).squeeze(-1)
        return cos[align_valid].mean()

    reference = torch.ones(P, device=DEVICE)
    target = reference.clone()
    target[idx_attn] = target_value
    target[idx_ffn] = target_value

    r_miou = local_integrated_gradients(diff_miou, reference, target, n_steps)
    r_align = local_integrated_gradients(diff_align, reference, target, n_steps)

    coupled_lig = {
        'miou': {
            'attn_share': r_miou['attribution'][idx_attn].item(),
            'ffn_share': r_miou['attribution'][idx_ffn].item(),
            'total': r_miou['attribution'][idx_attn].item() + r_miou['attribution'][idx_ffn].item(),
            'score_diff': r_miou['score_difference'],
            'completeness_error': r_miou['completeness_error'],
        },
        'alignment': {
            'attn_share': r_align['attribution'][idx_attn].item(),
            'ffn_share': r_align['attribution'][idx_ffn].item(),
            'total': r_align['attribution'][idx_attn].item() + r_align['attribution'][idx_ffn].item(),
            'score_diff': r_align['score_difference'],
            'completeness_error': r_align['completeness_error'],
        },
    }
    print(f'  miou:      attn_share={coupled_lig["miou"]["attn_share"]:+.5f}  '
          f'ffn_share={coupled_lig["miou"]["ffn_share"]:+.5f}  '
          f'total={coupled_lig["miou"]["total"]:+.5f}  '
          f'(Δv={coupled_lig["miou"]["score_diff"]:+.5f}, err={coupled_lig["miou"]["completeness_error"]:+.1e})')
    print(f'  alignment: attn_share={coupled_lig["alignment"]["attn_share"]:+.5f}  '
          f'ffn_share={coupled_lig["alignment"]["ffn_share"]:+.5f}  '
          f'total={coupled_lig["alignment"]["total"]:+.5f}  '
          f'(Δv={coupled_lig["alignment"]["score_diff"]:+.5f}, err={coupled_lig["alignment"]["completeness_error"]:+.1e})')

    result = {
        '_n_images': N, '_target_value': target_value, '_n_steps': n_steps, '_dataset': dataset_key,
        'v_full': {'miou': v_full[0], 'alignment': v_full[1]},
        'v_drop_attn': {'miou': v_drop_attn[0], 'alignment': v_drop_attn[1]},
        'v_drop_ffn': {'miou': v_drop_ffn[0], 'alignment': v_drop_ffn[1]},
        'v_drop_both': {'miou': v_drop_both[0], 'alignment': v_drop_both[1]},
        'interaction': interaction,
        'coupled_local_ig': coupled_lig,
    }
    out_path = os.path.join(out_dir, f'path_layer10_coupled_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'\n  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--target-value', type=float, default=0.5)
    parser.add_argument('--n-steps', type=int, default=50)
    args = parser.parse_args()
    analyze(args.model, args.dataset, out_dir=args.out_dir, n_images=args.n_images,
            target_value=args.target_value, n_steps=args.n_steps)
