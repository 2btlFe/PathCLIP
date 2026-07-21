#!/usr/bin/env python3
"""
path_local_ig.py

Local Integrated Gradients (Local IG) over path weights, following the
user's own specification: instead of a binary Shapley on/off ablation,
measure the effect of a SMALL, differentiable attenuation of each path's
scalar weight (default: 1.0 -> 0.5), by integrating the gradient
dv/dw_i along the straight-line path w(alpha) = w_ref + alpha*(w_target -
w_ref), alpha in [0,1], via the trapezoidal rule:

  LIG_i = (w_i_target - w_i_ref) * integral_0^1  dv/dw_i(w(alpha)) dalpha

v must be differentiable in the path weights. mIoU/argmax are not, so two
differentiable surrogates are used instead of the hard segmentation
metrics used everywhere else in this analysis suite:

  diff_alignment : mean cosine similarity between each foreground-GT patch's
                   predicted embedding and its OWN ground-truth class's text
                   embedding (no argmax -- this is exactly the raw cosine
                   score MaskCLIP-style pixel accuracy is thresholded from).
  diff_locality  : soft IoU between the per-patch softmax probability
                   (temperature = logit_scale) of each image's single
                   relevant foreground class, and the binary foreground mask.

Both individual LIG (each path attenuated alone) and joint LIG (a chosen
GROUP of paths attenuated together, with attribution split back out per
path) are computed, since only the joint case is where IG differs
meaningfully from a simple v(w=0.5)-v(w=1) finite difference.

Usage:
  python path_local_ig.py --model vitb16 --dataset-size 300 --n-images 24 \
      --target-value 0.5 --n-steps 50 \
      --joint-group Layer_8_attn,Layer_9_attn,Layer_10_attn
"""
import os, sys, json, argparse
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
LOGIT_SCALE = 40.0


@torch.no_grad()
def encode_classes(model, tokenizer, classes):
    feats = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    return torch.stack(feats).to(DEVICE)


def local_integrated_gradients(score_fn, reference_weights, target_weights, n_steps=50):
    """score_fn: weights(requires_grad tensor, shape (P,)) -> scalar differentiable tensor."""
    delta = target_weights - reference_weights
    accum = torch.zeros_like(reference_weights)
    alphas = torch.linspace(0.0, 1.0, steps=n_steps + 1, device=reference_weights.device)

    for step, alpha in enumerate(alphas):
        w = (reference_weights + alpha * delta).detach().requires_grad_(True)
        score = score_fn(w)
        grad, = torch.autograd.grad(score, w)
        coeff = 0.5 if step in (0, n_steps) else 1.0
        accum += coeff * grad.detach()

    avg_grad = accum / n_steps
    attribution = delta * avg_grad

    with torch.no_grad():
        ref_score = score_fn(reference_weights.detach()).item()
        tgt_score = score_fn(target_weights.detach()).item()
    score_diff = tgt_score - ref_score
    completeness_error = attribution.sum().item() - score_diff

    return {
        'attribution': attribution.detach().cpu(),
        'reference_score': ref_score,
        'target_score': tgt_score,
        'score_difference': score_diff,
        'completeness_error': completeness_error,
    }


@torch.no_grad()
def _capture_paths(model, visual, path_keys, imgs, N):
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())  # drop CLS, to fp32
        print(f'  CAP {b1}/{N}')
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}  # (N_patch, N, D) fp32
    return gpu_paths


def build_score_fns(visual, gpu_paths, path_keys, tf_withbg, tf_nobg, masks_locality, masks_clip, n_classes_withbg):
    """Returns (diff_locality_fn, diff_alignment_fn), each: weights(P,) -> scalar tensor."""
    last_blk = visual.transformer.resblocks[-1]
    last_blk.float()
    visual.ln_post.float()
    proj_f32 = visual.proj.float()
    N_patch, N, D = gpu_paths[path_keys[0]].shape
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)  # (P, N_patch, N, D) fp32

    # precompute locality targets: per-image fg class id + binary fg mask, as tensors
    fg_class = torch.zeros(N, dtype=torch.long, device=DEVICE)
    fg_mask = torch.zeros(N, N_patch, device=DEVICE)
    for b in range(N):
        gt = masks_locality[b].ravel()
        valid = gt != 255
        fg_vals = [v for v in set(gt[valid].tolist()) if v != 0]
        c = int(fg_vals[0]) if fg_vals else 0
        fg_class[b] = c
        fg_mask[b] = torch.from_numpy((gt == c).astype('float32')).to(DEVICE)

    # precompute alignment targets: per-patch GT class id (nobg convention), validity mask
    align_valid = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
    align_cls = torch.zeros(N, N_patch, dtype=torch.long, device=DEVICE)
    for b in range(N):
        gt = masks_clip[b].ravel()
        valid = gt != 255
        align_valid[b] = torch.from_numpy(valid).to(DEVICE)
        gt_safe = gt.copy()
        gt_safe[~valid] = 0
        align_cls[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)

    def reconstruct(weights):
        # weights: (P,) requires_grad
        s = torch.einsum('p, p n b d -> n b d', weights, stacked)  # (N_patch, N, D)
        cls_row = torch.zeros((1, N, D), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        x = visual.custom_attn(last_blk.attn, last_blk.ln_1(full), clip_type='MaskCLIP')
        # custom_attn's MaskCLIP branch already operates on patch tokens only
        # (it strips the CLS row internally), so x is (N_patch, N, D) here --
        # no further CLS slicing needed.
        x = x.permute(1, 0, 2)  # (N, N_patch, D)
        x = visual.ln_post(x)
        x = x @ proj_f32
        return F.normalize(x, dim=-1)  # (N, N_patch, D_emb)

    def diff_locality(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_withbg.T  # (N, N_patch, n_cls_withbg)
        probs = F.softmax(logits * LOGIT_SCALE, dim=-1)
        p_fg = probs.gather(2, fg_class.view(N, 1, 1).expand(N, N_patch, 1)).squeeze(-1)  # (N, N_patch)
        inter = (p_fg * fg_mask).sum(dim=1)
        union = p_fg.sum(dim=1) + fg_mask.sum(dim=1) - inter
        soft_iou = inter / (union + 1e-6)
        return soft_iou.mean()

    def diff_alignment(weights):
        emb = reconstruct(weights)
        logits = emb @ tf_nobg.T  # (N, N_patch, n_cls_nobg)
        cos = logits.gather(2, align_cls.unsqueeze(-1)).squeeze(-1)  # (N, N_patch) cosine sim at GT class
        cos = cos[align_valid]
        return cos.mean()

    return diff_locality, diff_alignment


def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            target_value=0.5, n_steps=50, joint_group=None):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  Local IG  |  target={target_value}  n_steps={n_steps}  n_images={n_images}')
    print(f'{"="*65}')

    print('[1/4] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/4] Loading CLIP + text prototypes ...')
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
    P = len(path_keys)
    print(f'  n_paths={P}')

    print('[3/4] Capturing paths (fp32) ...')
    gpu_paths = _capture_paths(model, visual, path_keys, imgs, N)

    diff_locality, diff_alignment = build_score_fns(
        visual, gpu_paths, path_keys, tf_withbg, tf_nobg, masks_locality, masks_clip, n_classes_withbg)

    reference = torch.ones(P, device=DEVICE)

    print(f'[4/4] Individual Local IG (each path: 1.0 -> {target_value}), n_steps={n_steps} ...')
    individual = {}
    for idx, k in enumerate(path_keys):
        target = reference.clone()
        target[idx] = target_value
        r_loc = local_integrated_gradients(diff_locality, reference, target, n_steps)
        r_align = local_integrated_gradients(diff_alignment, reference, target, n_steps)
        individual[k] = {
            'locality': {
                'lig': r_loc['attribution'][idx].item(),
                'score_diff': r_loc['score_difference'],
                'completeness_error': r_loc['completeness_error'],
            },
            'alignment': {
                'lig': r_align['attribution'][idx].item(),
                'score_diff': r_align['score_difference'],
                'completeness_error': r_align['completeness_error'],
            },
        }
        print(f'  {k:16s} loc_LIG={r_loc["attribution"][idx].item():+.5f} (Δv={r_loc["score_difference"]:+.5f}, '
              f'err={r_loc["completeness_error"]:+.2e})   '
              f'align_LIG={r_align["attribution"][idx].item():+.5f} (Δv={r_align["score_difference"]:+.5f}, '
              f'err={r_align["completeness_error"]:+.2e})')

    result = {
        '_target_value': target_value, '_n_steps': n_steps, '_n_images': N,
        'path_keys': path_keys, 'individual': individual, 'joint': None,
    }

    if joint_group:
        print(f'\n  Joint Local IG for group={joint_group} ...')
        idxs = [path_keys.index(k) for k in joint_group]
        target = reference.clone()
        target[idxs] = target_value
        r_loc = local_integrated_gradients(diff_locality, reference, target, n_steps)
        r_align = local_integrated_gradients(diff_alignment, reference, target, n_steps)
        joint = {
            'group': joint_group,
            'locality': {'per_path': {k: r_loc['attribution'][path_keys.index(k)].item() for k in joint_group},
                         'score_diff': r_loc['score_difference'], 'completeness_error': r_loc['completeness_error']},
            'alignment': {'per_path': {k: r_align['attribution'][path_keys.index(k)].item() for k in joint_group},
                          'score_diff': r_align['score_difference'], 'completeness_error': r_align['completeness_error']},
        }
        result['joint'] = joint
        print(f'  locality  Δv={r_loc["score_difference"]:+.5f}  sum(LIG)={sum(joint["locality"]["per_path"].values()):+.5f}  '
              f'completeness_err={r_loc["completeness_error"]:+.2e}')
        for k in joint_group:
            print(f'    {k:16s} loc_LIG={joint["locality"]["per_path"][k]:+.5f}  align_LIG={joint["alignment"]["per_path"][k]:+.5f}')

    out_path = os.path.join(out_dir, f'path_local_ig_{model_key}_s{dataset_size}_t{str(target_value).replace(".","")}.json')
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
    parser.add_argument('--target-value', type=float, default=0.5)
    parser.add_argument('--n-steps', type=int, default=50)
    parser.add_argument('--joint-group', type=str, default='')
    args = parser.parse_args()
    joint_group = [s for s in args.joint_group.split(',') if s] if args.joint_group else None
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            target_value=args.target_value, n_steps=args.n_steps, joint_group=joint_group)
