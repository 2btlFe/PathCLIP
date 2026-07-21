#!/usr/bin/env python3
"""
path_shapley_ig_proxyclip_realdata.py

Same Shapley value (K=100 Monte Carlo) + Local Integrated Gradients
(weight 1.0 -> target) methodology as path_shapley_ig_realdata.py, but
using PROXYCLIP's last-block reconstruction (external DINO ViT-B/8
self-similarity as the attention pattern) instead of MaskCLIP -- directly
testing whether vision-path "importance" measured under MaskCLIP transfers
to the mechanism actually used by the real weight-search experiments
(ProxyCLIP).

Key differences from path_shapley_ig_realdata.py:
  - GT masks are resized to DINO's patch grid (crop // 8), not CLIP's
    (crop // patch), since ProxyCLIP's output resolution follows DINO's
    grid (see VisionTransformer.custom_attn's 'ProxyCLIP' branch).
  - Reconstruction uses visual.custom_attn(..., clip_type='ProxyCLIP',
    ex_feats=dino_feats, beta=1.2, gamma=3.0, token_size=(clip_grid,
    clip_grid)) instead of clip_type='MaskCLIP'.
  - DINO features are computed once per image batch (no_grad, fixed) --
    they never depend on path weights, only the "value" fed into ProxyCLIP's
    attention does, so this is still cheap to evaluate per Shapley
    coalition / LIG step (same capture-once-recombine-many-times pattern as
    every other script in this suite).

Usage:
  python path_shapley_ig_proxyclip_realdata.py --model vitb16 --dataset voc21 --n-images 24 \
      --n-perms 100 --target-value 0.5 --n-steps 50
"""
import os, sys, json, argparse, glob
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_shapley_ig_realdata import DATASETS, _read_classes, build_file_list, encode_classes

MODELS    = pa.MODELS
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE
LOGIT_SCALE = 40.0
CLIP_MEAN, CLIP_STD = pa.CLIP_MEAN, pa.CLIP_STD
DINO_MEAN, DINO_STD = pa.DINO_MEAN, pa.DINO_STD
DINO_PATCH = 8


@torch.no_grad()
def load_seg_data_dino(dataset_key, n_images, crop):
    """Same image loading as path_shapley_ig_realdata.load_seg_data, but GT
    masks are resized to DINO's patch grid (crop // 8) instead of CLIP's."""
    cfg = DATASETS[dataset_key]
    img_paths, mask_paths = build_file_list(cfg, n_images)
    grid = crop // DINO_PATCH
    img_tfm = T.Compose([T.Resize((crop, crop)), T.ToTensor(), T.Normalize(CLIP_MEAN.tolist(), CLIP_STD.tolist())])

    imgs, masks = [], []
    for ip, mp in zip(img_paths, mask_paths):
        img = Image.open(ip).convert('RGB')
        imgs.append(img_tfm(img))
        m = Image.open(mp)
        m = m.resize((grid, grid), resample=Image.NEAREST)
        m = np.array(m).astype(np.int64)
        if cfg.get('reduce_zero_label', False):
            m = np.where(m == 0, cfg['ignore_index'], m - 1)
        masks.append(m)
    return imgs, masks


@torch.no_grad()
def compute_dino_feats(dino, batch_gpu, crop):
    cm = CLIP_MEAN.to(DEVICE).view(1, 3, 1, 1).half()
    cs = CLIP_STD.to(DEVICE).view(1, 3, 1, 1).half()
    dm = DINO_MEAN.to(DEVICE).view(1, 3, 1, 1).half()
    ds = DINO_STD.to(DEVICE).view(1, 3, 1, 1).half()
    imgs_dino = ((batch_gpu * cs + cm) - dm) / ds
    feat = dino.get_intermediate_layers(imgs_dino.float())[0]
    dino_grid = crop // DINO_PATCH
    B = feat.shape[0]
    ex_feats = feat[:, 1:].reshape(B, dino_grid, dino_grid, -1).permute(0, 3, 1, 2).half()
    return ex_feats


def mean_iou(logits, masks, n_classes, ignore_index=255):
    preds = logits.argmax(dim=-1).cpu().numpy()
    all_p, all_g = [], []
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid = gt_flat != ignore_index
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


def pixel_acc(logits, masks, ignore_index=255):
    preds = logits.argmax(dim=-1).cpu().numpy()
    correct, total = 0, 0
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid = gt_flat != ignore_index
        correct += int((preds[b][valid] == gt_flat[valid]).sum())
        total += int(valid.sum())
    return correct, total


def local_integrated_gradients(score_fn, reference_weights, target_weights, n_steps=50):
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
    return {'attribution': attribution.detach().cpu(), 'reference_score': ref_score,
            'target_score': tgt_score, 'score_difference': score_diff,
            'completeness_error': completeness_error}


def analyze(model_key, dataset_key, out_dir='path_analysis_results', n_images=24,
            n_perms=100, target_value=0.5, n_steps=50, seed=0):
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']
    clip_grid = crop // patch
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {dataset_key}  |  ProxyCLIP Shapley(K={n_perms})+LocalIG(target={target_value})')
    print(f'  n_images={n_images}  has_background={dcfg["has_background"]}')
    print(f'{"="*65}')

    print('[1/7] Loading data (masks at DINO grid) ...')
    imgs, masks = load_seg_data_dino(dataset_key, n_images, crop)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)
    dino_grid = crop // DINO_PATCH
    print(f'  n_images={N}  n_classes={n_classes}  clip_grid={clip_grid}  dino_grid={dino_grid}')

    print('[2/7] Loading CLIP + text prototypes ...')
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
    print(f'  n_paths={P}')

    print('[3/7] Loading DINO ViT-B/8 + computing external features ...')
    dino = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8', verbose=False)
    dino.eval().to(DEVICE)
    dino_feats_chunks = []
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        dino_feats_chunks.append(compute_dino_feats(dino, batch, crop).float().cpu())
    dino_feats = torch.cat(dino_feats_chunks, dim=0).to(DEVICE)  # (N, C, dino_grid, dino_grid) fp32
    del dino
    torch.cuda.empty_cache()

    print('[4/7] Capturing vision paths (fp32) ...')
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
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}  # (N_patch, N, D) fp32
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    last_blk = visual.transformer.resblocks[-1]

    def reconstruct_discrete(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        ex_feats_half = dino_feats.half()
        x = visual.custom_attn(last_blk.attn, last_blk.ln_1(full), clip_type='ProxyCLIP',
                                ex_feats=ex_feats_half, beta=1.2, gamma=3.0,
                                token_size=(clip_grid, clip_grid))
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x.float())
        x = x @ visual.proj.float()
        return F.normalize(x, dim=-1)  # (N, dino_grid*dino_grid, D_emb)

    def evaluate_discrete(cumsum_fp32):
        emb = reconstruct_discrete(cumsum_fp32)
        logits_all = emb @ tf_all.T
        logits_align = emb @ tf_align.T
        v_miou = mean_iou(logits_all, masks, n_classes, dcfg['ignore_index'])
        if dcfg['has_background']:
            align_masks = [np.where(m == 0, dcfg['ignore_index'], m - align_offset) for m in masks]
        else:
            align_masks = masks
        c, t = pixel_acc(logits_align, align_masks, dcfg['ignore_index'])
        v_align = c / t if t > 0 else 0.0
        return v_miou, v_align

    print(f'[5/7] Shapley ({n_perms} permutations) ...')
    rng = np.random.RandomState(seed)
    zero_sum = torch.zeros((N_patch, N, D_internal), dtype=torch.float32, device=DEVICE)
    v0_miou, v0_align = evaluate_discrete(zero_sum)
    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    v1_miou, v1_align = evaluate_discrete(base_sum)
    print(f'  v(empty): mIoU={v0_miou:.3f}  align={v0_align:.4f}')
    print(f'  v(full):  mIoU={v1_miou:.3f}  align={v1_align:.4f}')

    shap_miou = {k: 0.0 for k in path_keys}
    shap_align = {k: 0.0 for k in path_keys}
    for p in range(n_perms):
        perm = path_keys.copy()
        rng.shuffle(perm)
        cumsum = torch.zeros((N_patch, N, D_internal), dtype=torch.float32, device=DEVICE)
        prev_miou, prev_align = v0_miou, v0_align
        for key in perm:
            cumsum = cumsum + gpu_paths[key].float()
            cur_miou, cur_align = evaluate_discrete(cumsum)
            shap_miou[key] += (cur_miou - prev_miou)
            shap_align[key] += (cur_align - prev_align)
            prev_miou, prev_align = cur_miou, cur_align
        if (p + 1) % 20 == 0 or p == n_perms - 1:
            print(f'  PERM {p+1}/{n_perms}  (full: mIoU={prev_miou:.3f} align={prev_align:.4f})')
    for k in path_keys:
        shap_miou[k] /= n_perms
        shap_align[k] /= n_perms
    eff_miou = sum(shap_miou.values())
    eff_align = sum(shap_align.values())
    print(f'  efficiency check: sum(shapley_miou)={eff_miou:.3f} vs v_full-v_empty={v1_miou-v0_miou:.3f}')
    print(f'  efficiency check: sum(shapley_align)={eff_align:.4f} vs v_full-v_empty={v1_align-v0_align:.4f}')

    print('[6/7] Building differentiable score fns ...')
    last_blk.float()
    visual.ln_post.float()
    proj_f32 = visual.proj.float()
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)
    ex_feats_f32 = dino_feats.float()

    n_dpatch = dino_grid * dino_grid
    gt_valid = torch.zeros(N, n_dpatch, dtype=torch.bool, device=DEVICE)
    gt_cls_all = torch.zeros(N, n_dpatch, dtype=torch.long, device=DEVICE)
    for b in range(N):
        gt = masks[b].ravel()
        valid = gt != dcfg['ignore_index']
        gt_valid[b] = torch.from_numpy(valid).to(DEVICE)
        gt_safe = gt.copy(); gt_safe[~valid] = 0
        gt_cls_all[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)

    if dcfg['has_background']:
        align_valid = torch.zeros(N, n_dpatch, dtype=torch.bool, device=DEVICE)
        gt_cls_align = torch.zeros(N, n_dpatch, dtype=torch.long, device=DEVICE)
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
        x = visual.custom_attn(last_blk.attn, last_blk.ln_1(full), clip_type='ProxyCLIP',
                                ex_feats=ex_feats_f32, beta=1.2, gamma=3.0,
                                token_size=(clip_grid, clip_grid))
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

    print(f'[7/7] Local IG (target={target_value}, n_steps={n_steps}) ...')
    reference = torch.ones(P, device=DEVICE)
    lig = {}
    for idx, k in enumerate(path_keys):
        target = reference.clone()
        target[idx] = target_value
        r_miou = local_integrated_gradients(diff_miou, reference, target, n_steps)
        r_align = local_integrated_gradients(diff_align, reference, target, n_steps)
        lig[k] = {
            'miou': {'lig': r_miou['attribution'][idx].item(), 'score_diff': r_miou['score_difference'],
                     'completeness_error': r_miou['completeness_error']},
            'alignment': {'lig': r_align['attribution'][idx].item(), 'score_diff': r_align['score_difference'],
                          'completeness_error': r_align['completeness_error']},
        }
        print(f'  {k:16s} miou_LIG={r_miou["attribution"][idx].item():+.5f} (err={r_miou["completeness_error"]:+.1e})  '
              f'align_LIG={r_align["attribution"][idx].item():+.5f} (err={r_align["completeness_error"]:+.1e})')

    result = {
        '_n_images': N, '_n_perms': n_perms, '_target_value': target_value, '_n_steps': n_steps,
        '_dataset': dataset_key, '_mechanism': 'ProxyCLIP', 'path_keys': path_keys,
        'shapley': {'v_empty_miou': v0_miou, 'v_full_miou': v1_miou, 'v_empty_align': v0_align,
                    'v_full_align': v1_align, 'shapley_miou': shap_miou, 'shapley_alignment': shap_align},
        'local_ig': lig,
    }
    out_path = os.path.join(out_dir, f'path_shapley_ig_proxyclip_{dataset_key}_{model_key}.json')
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
    parser.add_argument('--n-perms', type=int, default=100)
    parser.add_argument('--target-value', type=float, default=0.5)
    parser.add_argument('--n-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    analyze(args.model, args.dataset, out_dir=args.out_dir, n_images=args.n_images,
            n_perms=args.n_perms, target_value=args.target_value, n_steps=args.n_steps, seed=args.seed)
