#!/usr/bin/env python3
"""
path_realdata_proxyclip.py

TRUE ProxyCLIP variant of path_interaction_surface_optimize.py's setup() --
the rest of this whole analysis suite (path_cpa*, path_greedy_autoregressive*,
path_conditional_importance*) captures paths under attn_type='maskedclip'
(no DINO / no external features), which is a much weaker last-block
reconstruction than the real ProxyCLIP method (attn_type='proxyclip', DINO
proxy attention injected at the last block only) -- see the conversation for
how this was discovered (uniform baseline 43.20 vs the correct 61.22 on
VOC21/OpenAI).

Key fact this reuses (VisionTransformer.forward in open_clip/transformer.py):
the path decomposition itself (all blocks except the last) is IDENTICAL
regardless of attn_type/clip_type -- ex_feats (DINO) only changes how the
LAST block's attention is computed, via custom_attn(..., clip_type='ProxyCLIP',
ex_feats=ex_feats, ...). So the exact same "capture once, cheaply re-evaluate
any weight vector" trick used everywhere else in this suite is still valid;
we only need to (a) also capture DINO features once per image, (b) swap
run_maskclip's plain identity-attention last block for a real proxy-attention
one, and (c) evaluate against DINO-grid-resolution masks (crop//8) instead of
CLIP-grid masks (crop//patch), since ProxyCLIP's output tokens live on
DINO's spatial grid (custom_attn resamples V onto ex_feats' grid).

Usage (as a library):
  from path_realdata_proxyclip import setup_proxyclip
  path_keys, gpu_paths, base_sum, evaluate = setup_proxyclip('vitb16', 'voc21', 150)
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_shapley_ig_realdata import DATASETS, _read_classes, load_seg_data, encode_classes, mean_iou, pixel_acc

MODELS = pa.MODELS
BATCH = pa.BATCH
DEVICE = pa.DEVICE
DINO_PATCH = 8


@torch.no_grad()
def _dino_ex_feats(dino, batch_gpu, crop):
    """batch_gpu: (B,3,H,W) CLIP-normalized fp16 on GPU. Returns (B,C,dino_grid,dino_grid) fp16."""
    cm = pa.CLIP_MEAN.to(DEVICE).view(1, 3, 1, 1).half()
    cs = pa.CLIP_STD.to(DEVICE).view(1, 3, 1, 1).half()
    dm = pa.DINO_MEAN.to(DEVICE).view(1, 3, 1, 1).half()
    ds = pa.DINO_STD.to(DEVICE).view(1, 3, 1, 1).half()
    imgs_dino = ((batch_gpu * cs + cm) - dm) / ds
    feat = dino.get_intermediate_layers(imgs_dino.float())[0]   # (B, 1+N_dino, D_dino)
    dino_grid = crop // DINO_PATCH
    B = feat.shape[0]
    ex_feats = feat[:, 1:].reshape(B, dino_grid, dino_grid, -1).permute(0, 3, 1, 2).half()
    return ex_feats


@torch.no_grad()
def run_proxyclip(visual, s_lnd, text_feats, ex_feats, beta=1.2, gamma=3.0, token_size=(14, 14)):
    """Mirrors path_analysis.run_maskclip but with the real ProxyCLIP last-block
    reconstruction (DINO proxy attention) instead of MaskCLIP's identity attention.
    Output tokens are on ex_feats' (DINO) grid, NOT the CLIP patch grid."""
    last_blk = visual.transformer.resblocks[-1]
    x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s_lnd), clip_type='ProxyCLIP',
                            ex_feats=ex_feats, beta=beta, gamma=gamma, token_size=token_size)
    x = x.permute(1, 0, 2)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()
    return F.normalize(x, dim=-1) @ text_feats.T


def setup_proxyclip(model_key, dataset_key, n_images):
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']
    clip_grid = crop // patch

    # masks at DINO's own grid (crop // 8), NOT crop // patch -- ProxyCLIP's output
    # tokens live on ex_feats' spatial grid, see custom_attn's V-resample step.
    imgs, masks = load_seg_data(dataset_key, n_images, crop, DINO_PATCH)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)

    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'   # only affects capture-time last-block call below (unused);
                                       # the real last-block reconstruction always goes through
                                       # run_proxyclip's explicit clip_type='ProxyCLIP' call.

    tf_all = encode_classes(model, tokenizer, classes)
    if dcfg['has_background']:
        tf_align = tf_all[1:]
        align_offset = 1
    else:
        tf_align = tf_all
        align_offset = 0

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)

    print(f'  [proxyclip setup] loading DINO (dino_vitb8) ...')
    dino = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8', verbose=False)
    dino.eval().to(DEVICE)

    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    all_ex_feats = []
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())
        all_ex_feats.append(_dino_ex_feats(dino, batch, crop).float().cpu())
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
    ex_feats_all = torch.cat(all_ex_feats, dim=0).to(DEVICE).half()   # (N, C, dino_grid, dino_grid)
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    del dino
    torch.cuda.empty_cache()

    def evaluate_discrete(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_all = run_proxyclip(visual, full, tf_all, ex_feats_all, token_size=(clip_grid, clip_grid))
        logits_align = run_proxyclip(visual, full, tf_align, ex_feats_all, token_size=(clip_grid, clip_grid))
        v_miou = mean_iou(logits_all, masks, n_classes, dcfg['ignore_index'])
        if dcfg['has_background']:
            import numpy as np
            align_masks = [np.where(m == 0, dcfg['ignore_index'], m - align_offset) for m in masks]
        else:
            align_masks = masks
        c, t = pixel_acc(logits_align, align_masks, dcfg['ignore_index'])
        v_align = c / t if t > 0 else 0.0
        return v_miou, v_align

    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    return path_keys, gpu_paths, base_sum, evaluate_discrete
