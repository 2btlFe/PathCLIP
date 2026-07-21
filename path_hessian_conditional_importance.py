#!/usr/bin/env python3
"""
path_hessian_conditional_importance.py

Second-order Taylor expansion of the differentiable score S(w) around the
baseline w=1 (all paths at weight 1.0):

  S(1 + delta) ~= S(1) + g^T delta + 1/2 delta^T H delta

  g_i = dS/dw_i |_{w=1}           (the "main effect" of path i)
  H_ij = d^2S/(dw_i dw_j) |_{w=1} (the full pairwise interaction matrix)

Both computed EXACTLY via autograd (first- and second-order), not by
finite differences over many discrete corner evaluations -- a single
backward pass gives g, and torch.autograd.functional.hessian gives the
full n x n H in one shot (n = number of vision paths, ~23-24), reusing
the same cached-path/differentiable-reconstruction machinery as every
other script in this suite.

Conditional Path Importance follows directly from this local quadratic
model: the importance of path i, CONDITIONED on every other path sitting
at some weight vector w (not necessarily the baseline), is

  I_i(w) = g_i + sum_j H_ij * (w_j - 1)

i.e. exactly the gradient of the quadratic approximation evaluated at w.
This lets us recompute "how important is Layer_10_ffn if Layer_8_attn=0,
Layer_9_attn=1, Layer_10_attn=0" etc. for ANY conditioning context, for
free, from the SAME g/H computed once -- no new capture or evaluation
needed per context.

Usage:
  python path_hessian_conditional_importance.py --model vitb16 --dataset voc21 --n-images 24
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_shapley_ig_realdata import DATASETS, _read_classes, load_seg_data, encode_classes, LOGIT_SCALE

MODELS = pa.MODELS
BATCH  = pa.BATCH
DEVICE = pa.DEVICE


def build_diff_fns(visual, gpu_paths, path_keys, tf_all, tf_align, masks, dcfg, n_classes):
    last_blk = visual.transformer.resblocks[-1]
    last_blk.float()
    visual.ln_post.float()
    proj_f32 = visual.proj.float()
    N_patch, N, D = gpu_paths[path_keys[0]].shape
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)

    fg_valid = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
    fg_cls = torch.zeros(N, N_patch, dtype=torch.long, device=DEVICE)
    for b in range(N):
        gt = masks[b].ravel()
        valid = gt != dcfg['ignore_index']
        fg_valid[b] = torch.from_numpy(valid).to(DEVICE)
        gt_safe = gt.copy(); gt_safe[~valid] = 0
        fg_cls[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)

    if dcfg['has_background']:
        align_valid = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
        align_cls = torch.zeros(N, N_patch, dtype=torch.long, device=DEVICE)
        for b in range(N):
            gt = masks[b].ravel()
            valid = (gt != dcfg['ignore_index']) & (gt != 0)
            align_valid[b] = torch.from_numpy(valid).to(DEVICE)
            gt_safe = np.where(valid, gt - 1, 0)
            align_cls[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)
    else:
        align_valid = fg_valid
        align_cls = fg_cls

    def reconstruct(weights):
        s = torch.einsum('p, p n b d -> n b d', weights, stacked)
        cls_row = torch.zeros((1, N, D), dtype=s.dtype, device=DEVICE)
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
        p_true = probs.gather(2, fg_cls.unsqueeze(-1)).squeeze(-1)
        return p_true[fg_valid].mean()

    def diff_align(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_align.T
        cos = logits.gather(2, align_cls.unsqueeze(-1)).squeeze(-1)
        return cos[align_valid].mean()

    return diff_miou, diff_align


def analyze(model_key, dataset_key, out_dir='path_analysis_results', n_images=24):
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | Hessian + Conditional Path Importance\n{"="*65}')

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
    tf_align = tf_all[1:] if dcfg['has_background'] else tf_all

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)
    P = len(path_keys)
    print(f'  n_paths={P}')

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

    diff_miou, diff_align = build_diff_fns(visual, gpu_paths, path_keys, tf_all, tf_align, masks, dcfg, n_classes)

    print('[4/5] Gradient g (main effect) + Hessian H (interaction matrix) via autograd ...')
    w0 = torch.ones(P, device=DEVICE, requires_grad=True)

    def compute_g_H(score_fn):
        s0 = score_fn(w0)
        g, = torch.autograd.grad(s0, w0, create_graph=True)
        H = torch.zeros(P, P, device=DEVICE)
        for i in range(P):
            gi = g[i]
            row, = torch.autograd.grad(gi, w0, retain_graph=(i < P - 1))
            H[i] = row.detach()
        return s0.item(), g.detach(), H

    s0_miou, g_miou, H_miou = compute_g_H(diff_miou)
    s0_align, g_align, H_align = compute_g_H(diff_align)
    print(f'  S(baseline) miou={s0_miou:.5f}  align={s0_align:.5f}')
    print(f'  |g_miou| top5: ', sorted(zip(path_keys, g_miou.tolist()), key=lambda x: -abs(x[1]))[:5])
    off_diag = H_miou - torch.diag(torch.diag(H_miou))
    idx = torch.argmax(torch.abs(off_diag))
    i0, j0 = idx // P, idx % P
    print(f'  strongest off-diag H_miou: {path_keys[i0]} x {path_keys[j0]} = {H_miou[i0,j0].item():+.5f}')

    print('[5/5] Conditional Importance demo ...')

    def conditional_importance(g, H, w_context, path):
        idx_i = path_keys.index(path)
        delta = w_context - 1.0
        return (g[idx_i] + (H[idx_i] * delta).sum()).item()

    demo_contexts = {
        'baseline (all=1.0)': torch.ones(P, device=DEVICE),
    }
    ctx2 = torch.ones(P, device=DEVICE)
    for k in ['Layer_8_attn', 'Layer_10_attn']:
        if k in path_keys:
            ctx2[path_keys.index(k)] = 0.0
    demo_contexts['Layer_8_attn=0, Layer_10_attn=0'] = ctx2

    demo_results = {}
    for name, ctx in demo_contexts.items():
        val = conditional_importance(g_miou, H_miou, ctx, 'Layer_10_ffn')
        demo_results[name] = val
        print(f'  I(Layer_10_ffn | {name}) [quadratic model] = {val:+.5f}')

    result = {
        '_n_images': N, '_dataset': dataset_key, '_model': model_key, 'path_keys': path_keys,
        'S_baseline': {'miou': s0_miou, 'alignment': s0_align},
        'g_miou': g_miou.tolist(), 'g_alignment': g_align.tolist(),
        'H_miou': H_miou.tolist(), 'H_alignment': H_align.tolist(),
        'conditional_importance_demo_Layer_10_ffn': demo_results,
    }
    out_path = os.path.join(out_dir, f'path_hessian_{dataset_key}_{model_key}.json')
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
    args = parser.parse_args()
    analyze(args.model, args.dataset, out_dir=args.out_dir, n_images=args.n_images)
