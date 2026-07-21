#!/usr/bin/env python3
"""
path_shapley_ig_realdata.py

Re-runs the vision-path Shapley value (K=100 Monte Carlo permutation) and
Local Integrated Gradients (weight 1.0 -> 0.5) methodology from
path_shapley.py / path_local_ig.py, but on a REAL multi-object segmentation
dataset (VOC21 or Cityscapes) instead of ImageNet-S300.

Motivation (per user): ImageNet-S has essentially ONE relevant foreground
class per image, so the "locality" value function there is really just
"IoU of the one class this image is about" -- a single-object question.
Real segmentation datasets have MULTIPLE classes/objects per image, so:

  v_miou(S)  : standard multi-class mIoU (background included for VOC21,
               no background concept for Cityscapes), averaged only over
               classes actually PRESENT in the sampled images' GT --
               replaces the old single-class "locality" score with a
               genuine multi-object metric.
  v_align(S) : MaskCLIP-style pixel accuracy (background excluded for
               VOC21, all classes for Cityscapes) -- same definition as
               before, which was already inherently pixel-wise and never
               actually assumed one class per image, so it transfers
               directly.

Usage:
  python path_shapley_ig_realdata.py --model vitb16 --dataset voc21 --n-images 24 \
      --n-perms 100 --target-value 0.5 --n-steps 50
  python path_shapley_ig_realdata.py --model vitb16 --dataset cityscapes --n-images 24 \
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

MODELS    = pa.MODELS
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE
LOGIT_SCALE = 40.0
TEMPLATES = pa.TEMPLATES

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])


# ── Dataset definitions ──────────────────────────────────────────────────────
def _read_classes(path):
    lines = [l.strip() for l in open(path).read().splitlines() if l.strip()]
    return lines


DATASETS = {
    'voc21': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/SegmentationClass',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/ImageSets/Segmentation/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file='configs/cls_voc21.txt',
        has_background=True,   # class index 0 == background prompt (first line of cls file)
        ignore_index=255,
        reduce_zero_label=False,
    ),
    'cityscapes': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/cityscapes/leftImg8bit/val',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/cityscapes/gtFine/val',
        val_list=None,   # discovered via glob (recursive, city subfolders)
        img_ext='_leftImg8bit.png', mask_ext='_gtFine_labelTrainIds.png',
        classes_file='configs/cls_city_scapes.txt',
        has_background=False,
        ignore_index=255,
        reduce_zero_label=False,
    ),
    'ade20k': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/ADEChallengeData2016/images/validation',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/ADEChallengeData2016/annotations/validation',
        val_list=None,   # discovered via glob, filenames match 1:1 between img/mask dirs
        img_ext='.jpg', mask_ext='.png',
        classes_file='configs/cls_ade20k.txt',
        has_background=False,
        ignore_index=255,
        reduce_zero_label=True,   # raw 0=unlabeled -> ignore, raw 1..150 -> shift to 0..149
    ),
    'context59': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/SegmentationClassContext',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file='configs/cls_context59.txt',
        has_background=False,
        ignore_index=255,
        reduce_zero_label=True,   # raw 0=background -> ignore, raw 1..59 -> shift to 0..58
    ),
    'context60': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/SegmentationClassContext',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file='configs/cls_context60.txt',
        has_background=True,   # raw 0=background maps directly to class index 0, no shift
        ignore_index=255,
        reduce_zero_label=False,
    ),
}


def build_file_list(cfg, n_images):
    if cfg['val_list'] is not None:
        names = open(cfg['val_list']).read().split()[:n_images]
        img_paths = [os.path.join(cfg['img_dir'], n + cfg['img_ext']) for n in names]
        mask_paths = [os.path.join(cfg['mask_dir'], n + cfg['mask_ext']) for n in names]
    else:
        img_paths_all = sorted(glob.glob(os.path.join(cfg['img_dir'], '**', '*' + cfg['img_ext']), recursive=True))
        img_paths = img_paths_all[:n_images]
        mask_paths = [p.replace(cfg['img_dir'], cfg['mask_dir']).replace(cfg['img_ext'], cfg['mask_ext'])
                      for p in img_paths]
    return img_paths, mask_paths


@torch.no_grad()
def load_seg_data(dataset_key, n_images, crop, patch):
    cfg = DATASETS[dataset_key]
    img_paths, mask_paths = build_file_list(cfg, n_images)
    grid = crop // patch
    img_tfm = T.Compose([T.Resize((crop, crop)), T.ToTensor(), T.Normalize(CLIP_MEAN.tolist(), CLIP_STD.tolist())])

    imgs, masks = [], []
    for ip, mp in zip(img_paths, mask_paths):
        img = Image.open(ip).convert('RGB')
        imgs.append(img_tfm(img))
        m = Image.open(mp)
        m = m.resize((grid, grid), resample=Image.NEAREST)
        m = np.array(m).astype(np.int64)
        if cfg.get('reduce_zero_label', False):
            # raw 0 (background/unlabeled) -> ignore_index; raw 1..K -> shift down to 0..K-1
            m = np.where(m == 0, cfg['ignore_index'], m - 1)
        masks.append(m)
    return imgs, masks


@torch.no_grad()
def encode_classes(model, tokenizer, classes):
    feats = []
    for cls in classes:
        # classes may themselves contain ';'-separated synonyms (VOC's background prompt) --
        # expand each synonym x each template, then average all of them into one prototype.
        names = [c.strip() for c in cls.split(';')]
        toks = torch.cat([tokenizer(t.format(n)) for t in TEMPLATES for n in names]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    return torch.stack(feats).to(DEVICE)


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
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {dataset_key}  |  Shapley(K={n_perms})+LocalIG(target={target_value})')
    print(f'  n_images={n_images}  has_background={dcfg["has_background"]}')
    print(f'{"="*65}')

    print('[1/6] Loading data ...')
    imgs, masks = load_seg_data(dataset_key, n_images, crop, patch)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)
    print(f'  n_images={N}  n_classes={n_classes}  grid={crop//patch}')

    print('[2/6] Loading CLIP + text prototypes ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    tf_all = encode_classes(model, tokenizer, classes)
    if dcfg['has_background']:
        tf_align = tf_all[1:]  # exclude background for the alignment metric
        align_offset = 1
    else:
        tf_align = tf_all
        align_offset = 0

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)
    P = len(path_keys)
    print(f'  n_paths={P}')

    print('[3/6] Capturing paths (fp32) ...')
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

    # ---- discrete evaluate (Shapley) ----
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

    print(f'[4/6] Shapley ({n_perms} permutations) ...')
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

    # ---- differentiable evaluate (Local IG) ----
    print(f'[5/6] Building differentiable score fns ...')
    last_blk = visual.transformer.resblocks[-1]
    last_blk.float()
    visual.ln_post.float()
    proj_f32 = visual.proj.float()
    stacked = torch.stack([gpu_paths[k] for k in path_keys], dim=0)  # (P, N_patch, N, D) fp32

    # per-image per-patch GT tensors for the differentiable soft-mIoU-ish surrogate:
    # since real images can have MULTIPLE classes, use a per-patch one-hot GT (not a single fg
    # class) and score the mean softmax-probability assigned to the correct class at each patch --
    # this is the natural multi-class differentiable analogue of pixel accuracy, and doubles as a
    # soft version of the "mIoU" metric's per-pixel correctness (it doesn't decompose into a
    # literal soft-IoU per class, but it directly measures "how much probability mass lands on the
    # true class", which is a well-behaved differentiable stand-in for both v_miou and v_align).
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

    print(f'[6/6] Local IG (target={target_value}, n_steps={n_steps}) ...')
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
        '_dataset': dataset_key, 'path_keys': path_keys,
        'shapley': {'v_empty_miou': v0_miou, 'v_full_miou': v1_miou, 'v_empty_align': v0_align,
                    'v_full_align': v1_align, 'shapley_miou': shap_miou, 'shapley_alignment': shap_align},
        'local_ig': lig,
    }
    out_path = os.path.join(out_dir, f'path_shapley_ig_{dataset_key}_{model_key}.json')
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
