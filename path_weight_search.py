#!/usr/bin/env python3
"""
path_weight_search.py

Greedy autoregressive (cyclic coordinate ascent) search for the per-path
visual ensemble weights consumed by `eval.py --weight-policy custom
--visual-custom-weights '[...]'`.

Each visual path (the conv stem, plus each block's attn and ffn residual
branch) is captured ONCE for a small image subset; every candidate weight
vector afterwards only re-runs the last block's attention + projection on
the re-weighted sum of the already-captured deltas (no re-encoding), which
keeps the search cheap enough to do a full coordinate-ascent sweep.

Algorithm
---------
1. Order paths by |single-path drop gain| at baseline (largest first) --
   i.e. how much dropping that ONE path alone (others=1) changes mIoU.
2. Walking that order, for each path try a small candidate grid in [0,1],
   holding every OTHER path at its CURRENT value (already-decided ones at
   their chosen value, not-yet-decided ones still at baseline 1) -- pick
   the candidate that maximizes real mIoU, fix it, move to the next path.
3. Repeat for `--n-rounds` full sweeps (cyclic coordinate ascent) until the
   weight vector stops changing or the round budget is exhausted.

For comparison, also builds the NAIVE INDEPENDENT combo: each path's best
single-path value chosen in isolation (others=1), then all applied at once.
Comparing its real mIoU against the autoregressive result tests whether
sequential conditioning (path interactions) actually matters.

Usage:
  python path_weight_search.py --model vitb16 --dataset voc21 --n-images 24
  python path_weight_search.py --model vitb16 --dataset voc21 --n-images 24 \
      --anneal 0.2:0.7,0.8:0.4,1.0:0.0 --n-rounds 5
"""
import os
import json
import random
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

import open_clip

# ── Model configs ─────────────────────────────────────────────────────────────
MODELS = {
    'vitb16':          dict(model_type='ViT-B-16',           pretrained='openai',            crop=224, patch=16),
    'vitb16_metaclip': dict(model_type='ViT-B-16-quickgelu', pretrained='metaclip_fullcc',   crop=224, patch=16),
    'vitl14':          dict(model_type='ViT-L-14',           pretrained='openai',            crop=336, patch=14),
    'vith14':          dict(model_type='ViT-H-14',           pretrained='laion2b_s32b_b79k', crop=336, patch=14),
}

TEMPLATES = ['a photo of a {}.', 'a {}.']
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
BATCH = 4
DEVICE = 'cuda'

CANDIDATES = [0.0, 0.25, 0.5, 0.75, 1.0]
ORDER_MODES = ['gain_desc', 'gain_asc', 'natural', 'natural_rev', 'random']

_HERE = os.path.dirname(os.path.abspath(__file__))

# ── Dataset registry ──────────────────────────────────────────────────────────
DATASETS = {
    'voc21': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/SegmentationClass',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/ImageSets/Segmentation/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_voc21.txt'),
        has_background=True,
        ignore_index=255,
        reduce_zero_label=False,
    ),
    'cityscapes': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/cityscapes/leftImg8bit/val',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/cityscapes/gtFine/val',
        val_list=None,
        img_ext='_leftImg8bit.png', mask_ext='_gtFine_labelTrainIds.png',
        classes_file=os.path.join(_HERE, 'configs/cls_city_scapes.txt'),
        has_background=False,
        ignore_index=255,
        reduce_zero_label=False,
    ),
    'ade20k': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/ADEChallengeData2016/images/validation',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/ADEChallengeData2016/annotations/validation',
        val_list=None,
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_ade20k.txt'),
        has_background=False,
        ignore_index=255,
        reduce_zero_label=True,
    ),
    'context59': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/SegmentationClassContext',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_context59.txt'),
        has_background=False,
        ignore_index=255,
        reduce_zero_label=True,
    ),
    'context60': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/SegmentationClassContext',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_context60.txt'),
        has_background=True,
        ignore_index=255,
        reduce_zero_label=False,
    ),
}


def _read_classes(path):
    return [l.strip() for l in open(path).read().splitlines() if l.strip()]


def build_file_list(cfg, n_images):
    if cfg['val_list'] is not None:
        names = open(cfg['val_list']).read().split()[:n_images]
        img_paths = [os.path.join(cfg['img_dir'], n + cfg['img_ext']) for n in names]
        mask_paths = [os.path.join(cfg['mask_dir'], n + cfg['mask_ext']) for n in names]
    else:
        import glob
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
    img_tfm = T.Compose([T.Resize((crop, crop)), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    imgs, masks = [], []
    for ip, mp in zip(img_paths, mask_paths):
        imgs.append(img_tfm(Image.open(ip).convert('RGB')))
        m = Image.open(mp).resize((grid, grid), resample=Image.NEAREST)
        m = np.array(m).astype(np.int64)
        if cfg.get('reduce_zero_label', False):
            m = np.where(m == 0, cfg['ignore_index'], m - 1)
        masks.append(m)
    return imgs, masks


@torch.no_grad()
def encode_classes(model, tokenizer, classes):
    feats = []
    for cls in classes:
        # classes may contain ';'-separated synonyms (e.g. VOC's background
        # prompt) -- expand each synonym x each template and average.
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
    return float((inter[gt_present] / union[gt_present]).mean()) * 100.0


def pixel_acc(logits, masks, ignore_index=255):
    preds = logits.argmax(dim=-1).cpu().numpy()
    correct, total = 0, 0
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid = gt_flat != ignore_index
        correct += int((preds[b][valid] == gt_flat[valid]).sum())
        total += int(valid.sum())
    return correct, total


def vis_keys(n_all_blocks):
    """Keys for visual intermediate blocks 0..(n-2), plus 'conv'."""
    n = n_all_blocks - 1
    return ['conv'] + [f'Layer_{i}_{t}' for i in range(n) for t in ('attn', 'ffn')]


class VisCapture:
    """weight_policy that records path deltas and returns uniform weights."""

    def __init__(self):
        self.paths = {}

    def compute_weights(self, paths, text_features=None, cls_attn=None):
        self.paths = {k: v.detach() for k, v in paths.items()}
        return {k: 1.0 for k in paths}


@torch.no_grad()
def run_maskclip(visual, s_lnd, text_feats, clip_type='MaskCLIP'):
    """Re-run only the last block's attention + projection on an arbitrary
    (re-weighted) sum of already-captured path deltas.

    s_lnd     : (L, B, D_int) LND on GPU -- path sum before the last block.
    text_feats: (N_cls, D_emb) on GPU.
    Returns   : (B, N_patch, N_cls) logits.
    """
    last_blk = visual.transformer.resblocks[-1]
    x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s_lnd), clip_type=clip_type)
    x = x.permute(1, 0, 2)          # (B, N_patch, D_int)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()     # (B, N_patch, D_emb)
    return F.normalize(x, dim=-1) @ text_feats.T


def setup(model_key, dataset_key, n_images):
    """Build the model, capture every visual path ONCE, and return a cheap
    `evaluate(weighted_sum) -> (mIoU, alignment)` closure."""
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']

    imgs, masks = load_seg_data(dataset_key, n_images, crop, patch)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)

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
    path_keys = vis_keys(n_vis_all)

    capture = VisCapture()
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
    _, _, D_internal = gpu_paths[path_keys[0]].shape

    def evaluate(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_all = run_maskclip(visual, full, tf_all)
        logits_align = run_maskclip(visual, full, tf_align)
        v_miou = mean_iou(logits_all, masks, n_classes, dcfg['ignore_index'])
        if dcfg['has_background']:
            align_masks = [np.where(m == 0, dcfg['ignore_index'], m - align_offset) for m in masks]
        else:
            align_masks = masks
        c, t = pixel_acc(logits_align, align_masks, dcfg['ignore_index'])
        v_align = c / t if t > 0 else 0.0
        return v_miou, v_align

    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    return path_keys, gpu_paths, base_sum, evaluate


def anneal_candidates(fraction, anneal_stages, n_points):
    """fraction in (0,1]: position of this path within the visiting order (1/P .. P/P).
    anneal_stages: list of (threshold, floor) sorted ascending by threshold, e.g.
    [(0.2, 0.7), (0.8, 0.4), (1.0, 0.0)] -- the first stage whose threshold >= fraction
    determines the floor for this path; ceiling is always 1.0. Early-visited paths
    (small fraction) get the narrowest range so high-impact paths (visited first,
    since order is sorted by |gain| descending) can't overcommit to an extreme change
    before later paths' interactions are considered."""
    floor = anneal_stages[-1][1]
    for threshold, stage_floor in anneal_stages:
        if fraction <= threshold:
            floor = stage_floor
            break
    if n_points <= 1 or floor >= 1.0:
        return [1.0]
    return [round(floor + i * (1.0 - floor) / (n_points - 1), 4) for i in range(n_points)]


def run_greedy(model_key, dataset_key, n_images, out_dir, candidates=CANDIDATES, n_rounds=3,
               order_mode='gain_desc', seed=0, out_suffix='', anneal_stages=None, align_weight=0.0):
    """align_weight in [0,1]: the search score is
       (1-align_weight)*mIoU/100 + align_weight*alignment
       (mIoU normalized to [0,1] so it's commensurate with alignment before mixing).
       align_weight=0 (default) reproduces the original pure-mIoU search."""
    miou_weight = 1.0 - align_weight

    def score(v):
        return miou_weight * (v[0] / 100.0) + align_weight * v[1]

    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | greedy autoregressive weight construction '
          f'(grid={len(candidates)}, order={order_mode}, anneal={anneal_stages}, '
          f'score=miou*{miou_weight:.2f}+align*{align_weight:.2f})\n{"="*65}')

    path_keys, gpu_paths, base_sum, evaluate = setup(model_key, dataset_key, n_images)
    deltas = {k: gpu_paths[k].float() for k in path_keys}
    P = len(path_keys)

    def eval_w(w):
        cumsum = base_sum.clone()
        for k in path_keys:
            wk = w[k]
            if wk != 1.0:
                cumsum = cumsum - (1.0 - wk) * deltas[k]
        return evaluate(cumsum)

    w1 = {k: 1.0 for k in path_keys}
    baseline_v = eval_w(w1)
    print(f'  baseline (all=1): mIoU={baseline_v[0]:.3f} align={baseline_v[1]:.4f}')

    # --- ordering: |single-path drop gain| at baseline ---
    baseline_score = score(baseline_v)
    single_drop_gain = {}
    single_drop_best = {}
    for k in path_keys:
        best_val, best_score = 1.0, baseline_score
        for c in candidates:
            w = dict(w1)
            w[k] = c
            v = eval_w(w)
            if score(v) > best_score:
                best_score, best_val = score(v), c
        single_drop_gain[k] = best_score - baseline_score
        single_drop_best[k] = best_val

    if order_mode == 'gain_desc':
        order = sorted(path_keys, key=lambda k: -abs(single_drop_gain[k]))
    elif order_mode == 'gain_asc':
        order = sorted(path_keys, key=lambda k: abs(single_drop_gain[k]))
    elif order_mode == 'natural':
        order = list(path_keys)
    elif order_mode == 'natural_rev':
        order = list(reversed(path_keys))
    elif order_mode == 'random':
        order = list(path_keys)
        random.Random(seed).shuffle(order)
    else:
        raise ValueError(f'unknown order_mode {order_mode}')
    print(f'  path order (mode={order_mode}, seed={seed}), first 8: {order[:8]}')

    # --- naive independent combo: apply each path's best-alone value simultaneously ---
    naive_w = {k: single_drop_best[k] for k in path_keys}
    naive_v = eval_w(naive_w)
    print(f'  naive independent combo: mIoU={naive_v[0]:.3f} (baseline {baseline_v[0]:.3f}, '
          f'delta={naive_v[0]-baseline_v[0]:+.3f})')

    # --- per-path candidate list: annealed over BOTH position-in-order AND round number,
    # or fixed (same grid always) if anneal_stages is None. combined_fraction increases
    # monotonically from round 1 / first-in-order (narrowest) to the last round / last-in-order
    # (widest) -- a high-impact path visited first only gets a narrow nudge in round 1, but by
    # the final round it is revisited with the FULL range. Implements "start conservative, get
    # progressively bolder each round."
    n_points = len(candidates)

    def path_candidates(round_idx, pos_idx):
        if not anneal_stages:
            return candidates
        combined_fraction = (round_idx + (pos_idx + 1) / len(order)) / n_rounds
        return anneal_candidates(combined_fraction, anneal_stages, n_points)

    if anneal_stages:
        print('  annealed floors: round1/first={:.2f}  round1/last={:.2f}  '
              'round{}/first={:.2f}  round{}/last={:.2f}'.format(
                  path_candidates(0, 0)[0], path_candidates(0, len(order) - 1)[0],
                  n_rounds, path_candidates(n_rounds - 1, 0)[0],
                  n_rounds, path_candidates(n_rounds - 1, len(order) - 1)[0]))

    # --- autoregressive / greedy cyclic coordinate ascent ---
    w = {k: 1.0 for k in path_keys}
    history = []
    for rnd in range(n_rounds):
        changed = False
        for i, k in enumerate(order):
            cands = path_candidates(rnd, i)
            best_val, best_score = w[k], None
            for c in cands:
                w[k] = c
                v = eval_w(w)
                if best_score is None or score(v) > best_score:
                    best_score, best_val = score(v), c
            if abs(best_val - w[k]) > 1e-9:
                changed = True
            w[k] = best_val
        final_v = eval_w(w)
        print(f'  round {rnd+1}: mIoU={final_v[0]:.3f} align={final_v[1]:.4f} changed={changed}')
        history.append({'round': rnd + 1, 'weights': dict(w), 'miou': final_v[0], 'alignment': final_v[1]})
        if not changed and not anneal_stages:
            break  # with annealing, later rounds get wider ranges even if this round changed nothing

    final_v = eval_w(w)
    print(f'  FINAL autoregressive combo: mIoU={final_v[0]:.3f} align={final_v[1]:.4f} '
          f'score={score(final_v):.4f} (baseline score={baseline_score:.4f}, '
          f'delta={score(final_v)-baseline_score:+.4f})  vs naive score delta={score(naive_v)-baseline_score:+.4f}')
    suppressed = {k: v for k, v in w.items() if v < 0.9}
    print(f'  paths suppressed (w<0.9) in final combo: {len(suppressed)} / {P}')
    for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
        print(f'    {k:16s} w={v:.2f}')

    result = {
        '_model': model_key, '_dataset': dataset_key, '_n_images': n_images, '_path_keys': path_keys,
        '_candidates': candidates, '_n_rounds_budget': n_rounds, '_order_mode': order_mode, '_seed': seed,
        '_anneal_stages': anneal_stages, '_align_weight': align_weight,
        'baseline': {'miou': baseline_v[0], 'alignment': baseline_v[1]},
        'order': order,
        'single_drop_gain': single_drop_gain,
        'single_drop_best': single_drop_best,
        'naive_combo': {'weights': naive_w, 'miou': naive_v[0], 'alignment': naive_v[1]},
        'autoregressive_history': history,
        'autoregressive_final': {'weights': w, 'miou': final_v[0], 'alignment': final_v[1]},
    }
    suffix = out_suffix if out_suffix else (f'_grid{len(candidates)}_order{order_mode}'
                                             if (len(candidates) != 5 or order_mode != 'gain_desc') else '')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'path_greedy_autoregressive{suffix}_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--n-rounds', type=int, default=3)
    parser.add_argument('--grid-step', type=float, default=0.25,
                         help='number of candidate intervals spanning [min-weight, 1.0], e.g. 0.25 -> 5 points')
    parser.add_argument('--min-weight', type=float, default=0.0,
                         help='floor of the candidate grid (e.g. 0.1 to forbid fully zeroing out a path)')
    parser.add_argument('--order', default='gain_desc', choices=ORDER_MODES)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-suffix', default='')
    parser.add_argument('--anneal', default='', help='Annealed Coordinate Ascent stages as '
                         '"frac:floor,frac:floor,..." sorted ascending, e.g. "0.2:0.7,0.8:0.4,1.0:0.0" -- '
                         'paths visited early in the order (highest |single-path gain|) get a narrow '
                         'candidate range near 1.0, paths visited late get the full range. '
                         'Overrides --min-weight for the main search (min-weight still sets the floor '
                         'for the single-path-gain ranking step).')
    parser.add_argument('--align-weight', type=float, default=0.0,
                         help='0..1: search score = (1-w)*mIoU/100 + w*alignment (mIoU normalized to '
                              '[0,1] so both terms are commensurate). 0=pure mIoU (default), 0.5=equal mix.')
    args = parser.parse_args()

    n_steps = int(round(1.0 / args.grid_step))
    candidates = [round(args.min_weight + i * (1.0 - args.min_weight) / n_steps, 4) for i in range(n_steps + 1)]
    anneal_stages = None
    if args.anneal:
        anneal_stages = sorted(((float(a), float(b)) for a, b in
                                 (pair.split(':') for pair in args.anneal.split(','))), key=lambda x: x[0])

    run_greedy(args.model, args.dataset, args.n_images, args.out_dir, candidates, args.n_rounds,
               args.order, args.seed, args.out_suffix, anneal_stages, args.align_weight)
