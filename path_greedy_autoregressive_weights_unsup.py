#!/usr/bin/env python3
"""
path_greedy_autoregressive_weights_unsup.py

Unsupervised-locality variant of path_greedy_autoregressive_weights.py.

Standard "locality" (v[0] in the supervised search) is real per-pixel
foreground mIoU against ImageNet-S ground-truth segmentation masks. This
script replaces that with a fully label-free surrogate:

  1. Build a FIXED pseudo ground-truth affinity per image: reconstruct the
     vision embedding using ONLY Layer_3_attn + Layer_4_attn (weight=1 each,
     every other path OFF), run it through the standard MaskCLIP last-block
     + ln_post + proj pipeline, L2-normalize -> per-patch embeddings e_ref.
     A_pseudo = e_ref @ e_ref.T  (patch x patch cosine similarity, per image).
     This never depends on the weight vector being searched.

  2. For a candidate weight vector w (over ALL paths), reconstruct the FULL
     weighted embedding the same way -> e_w -> A_w = e_w @ e_w.T.

  3. unsup_locality(w) = -mean((A_w - A_pseudo)^2)  (off-diagonal only).
     Higher (closer to 0) = the weighted model's own patch-clustering
     structure agrees more with the Layer_3/4-attention pseudo-affinity.
     No ground-truth masks are used anywhere in this score.

Real (supervised) alignment is still computed and logged for reference
(interpretation only) but the search itself uses align_weight=0 by default
-- i.e. weights are chosen PURELY to maximize unsup_locality, exactly
mirroring the user's ask ("locality 지표를 unsupervised 형태로 사용해서 이걸
기반으로 weight를 찾는다"), without conflating it with the (still
supervised, GT-mask-dependent) alignment metric.

Same round+position annealed cyclic coordinate ascent as
path_greedy_autoregressive_weights.py -- see that file's docstring/comments
for the annealing mechanics.

Usage:
  python path_greedy_autoregressive_weights_unsup.py --model vitb16 \
      --dataset-size 300 --n-images 150 --n-rounds 10 \
      --anneal "0.2:0.7,0.8:0.4,1.0:0.0" --pseudo-paths Layer_3_attn,Layer_4_attn
"""
import os, sys, json, argparse
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import numpy as np
import path_analysis as pa
from path_greedy_autoregressive_weights import anneal_candidates, CANDIDATES

MODELS = pa.MODELS
DEVICE = pa.DEVICE


def svd_debias(feats, s=3):
    """feats: (N_patch, N_img, D) tensor (path-storage convention, i.e. LND
    minus the CLS row). Per image, project out the top-s RIGHT singular
    vector directions of that image's own (N_patch, D) feature matrix --
    the hypothesis being that these dominant directions mostly encode a
    shared positional/structural subspace (same absolute patch grid, same
    position embedding, every image) rather than semantic content, and
    therefore pollute a cosine-similarity-based pseudo-affinity target.
      F = U Sigma V^T ;  B = V[:, :s] (top-s right singular vectors)
      F_tilde = F (I - B B^T) = F - F B B^T   (orthogonal-complement projection)
    Returns a tensor of the same shape, same device/dtype as the input.
    """
    N_patch, N_img, D = feats.shape
    feats_np = feats.detach().float().cpu().permute(1, 0, 2).numpy()  # (N_img, N_patch, D)
    out = np.empty_like(feats_np)
    for i in range(N_img):
        f = feats_np[i]                       # (N_patch, D)
        _, _, Vt = np.linalg.svd(f, full_matrices=False)
        B = Vt[:s].T                           # (D, s)
        P = np.eye(D, dtype=f.dtype) - B @ B.T  # (D, D)
        out[i] = f @ P
    out_t = torch.from_numpy(out).permute(1, 0, 2).to(device=feats.device, dtype=feats.dtype)
    return out_t


@torch.no_grad()
def embed_maskclip(visual, s_lnd):
    """Same as path_analysis.run_maskclip up to (and including) the final
    L2-normalize, but WITHOUT the text-prototype dot product -- returns the
    per-patch image embeddings themselves.
    s_lnd: (L, B, D_int) LND, includes the leading CLS row (zeros).
    Returns: (B, N_patch, D_emb) L2-normalized.
    """
    last_blk = visual.transformer.resblocks[-1]
    x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s_lnd), clip_type='MaskCLIP')
    # custom_attn(clip_type='MaskCLIP') already drops the CLS token internally
    # (q_p = q[:, 1:, :] etc, matching run_maskclip's output convention) -- no
    # extra CLS row survives in x here.
    x = x.permute(1, 0, 2)          # (B, N_patch, D_int)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()     # (B, N_patch, D_emb)
    return F.normalize(x, dim=-1)


@torch.no_grad()
def embed_cls_maskclip(visual, cls_lnd):
    """CLS-position analogue of embed_maskclip. The MaskCLIP trick is
    'each token attends only to itself' (identity attention); for a SINGLE
    token that self-attention softmax is trivially 1.0, so the attention
    output collapses to out_proj(v) of that token's own value -- no
    softmax/bmm needed. cls_lnd: (1, B, D_int) LND, the CLS position's
    reconstructed residual value only (no patches). Returns (B, D_emb)
    L2-normalized CLS embeddings.
    """
    last_blk = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    x = last_blk.ln_1(cls_lnd)
    _, _, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
    attn_out = attn_layer.out_proj(v)      # (1, B, D_int)
    x = attn_out.permute(1, 0, 2)          # (B, 1, D_int)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()            # (B, 1, D_emb)
    return F.normalize(x.squeeze(1), dim=-1)


def js_divergence(p, q, eps=1e-8):
    """Jensen-Shannon divergence between two (..., n_classes) probability
    distributions, last dim normalized (sums to 1). Symmetric, bounded in
    [0, ln 2]. Returns per-row divergence, same leading shape as p/q minus
    the class dim."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=-1)
    kl_qm = (q * (q / m).log()).sum(dim=-1)
    return 0.5 * kl_pm + 0.5 * kl_qm


def kl_divergence(p, q, eps=1e-8):
    """KL(p || q), per-row, last dim normalized probability distributions."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (p / q).log()).sum(dim=-1)


def tv_distance(p, q):
    """Total variation distance: 0.5 * L1(p, q). No log term (unlike KL/JS)
    so no blow-up as probabilities approach 0 -- just linear in the raw
    probability-mass difference. Bounded in [0, 1]."""
    return 0.5 * (p - q).abs().sum(dim=-1)


def hellinger_distance(p, q, eps=1e-8):
    """Hellinger distance: (1/sqrt(2)) * L2(sqrt(p), sqrt(q)). Also no log
    term -- uses a sqrt compression instead, which is gentler than KL/JS's
    log on near-zero probabilities. Bounded in [0, 1]."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (0.5 * ((p.sqrt() - q.sqrt()) ** 2).sum(dim=-1)).sqrt()


def setup_unsup_imagenet_s(model_key, n_images, dataset_size, pseudo_paths, svd_debias_s=0,
                            alignment_mode='real', cls_align_metric='js', cls_logit_scale=None,
                            margin_k=5, entropy_temp=15.0):
    import open_clip

    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    wnids, classes_withbg = pa.build_classes(root, include_background=True)
    classes_nobg = classes_withbg[1:]
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)
    print(f'  Loaded {N} images')

    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    @torch.no_grad()
    def encode_classes(classes):
        feats = []
        for cls in classes:
            toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
            f = model.encode_text(toks).float()
            feats.append(F.normalize(f.mean(0), dim=-1))
        return torch.stack(feats).to(DEVICE)

    tf_nobg = encode_classes(classes_nobg)  # only used for the REFERENCE (supervised) alignment logging

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)

    print('  Capturing vision paths ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    all_cls_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, pa.BATCH):
        b1 = min(b0 + pa.BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())
            all_cls_paths[k].append(paths[k][0:1, :, :].float().cpu())
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}  # (N_patch, N, D_int)
    gpu_cls_paths = {k: torch.cat(all_cls_paths[k], dim=1).to(DEVICE) for k in path_keys}  # (1, N, D_int)
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    # --- GT-based FG/BG semantic separability: for each image, mean-pool the
    # (weighted) patch embeddings separately over GT-foreground and GT-background
    # patches (masks_locality, always-with-background variant), dot each pooled
    # embedding with the SAME class text prototypes, and score = how DISSIMILAR
    # the two resulting per-class logit profiles are. Uses real GT masks (not
    # self-referential) but is a genuinely different signal from real_alignment's
    # per-patch pixel accuracy -- it asks "does this path let FG and BG read as
    # different things to the text classifier" rather than "is each patch's
    # argmax correct."
    fg_mask_t = bg_mask_t = valid_img = valid_img_fg = None
    if alignment_mode in ('fgbg_sep', 'fg_cls_consistency'):
        n_fg_classes = len(wnids)
        fg_mask_t = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
        bg_mask_t = torch.zeros(N, N_patch, dtype=torch.bool, device=DEVICE)
        for i in range(N):
            ml = masks_locality[i].ravel()
            fg_mask_t[i] = torch.from_numpy((ml >= 1) & (ml <= n_fg_classes)).to(DEVICE)
            bg_mask_t[i] = torch.from_numpy(ml == 0).to(DEVICE)
        valid_img = (fg_mask_t.sum(dim=1) > 0) & (bg_mask_t.sum(dim=1) > 0)
        valid_img_fg = fg_mask_t.sum(dim=1) > 0
        print(f'  {alignment_mode}: {valid_img.sum().item()}/{N} images have both FG and BG patches, '
              f'{valid_img_fg.sum().item()}/{N} have FG patches')

    def to_full(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        return torch.cat([cls_row, s], dim=0)

    # --- fixed pseudo ground-truth affinity from pseudo_paths only ---
    print(f'  Building pseudo-GT affinity from paths: {pseudo_paths}'
          + (f'  (SVD-debiased, top-{svd_debias_s} removed)' if svd_debias_s > 0 else ''))
    pseudo_sum = sum(gpu_paths[k] for k in pseudo_paths)
    if svd_debias_s > 0:
        pseudo_sum = svd_debias(pseudo_sum, s=svd_debias_s)
    e_ref = embed_maskclip(visual, to_full(pseudo_sum))          # (N, N_patch, D_emb)
    A_pseudo = torch.bmm(e_ref, e_ref.transpose(1, 2))            # (N, N_patch, N_patch)
    eye_mask = ~torch.eye(N_patch, dtype=torch.bool, device=DEVICE).unsqueeze(0)  # off-diagonal

    base_sum = sum(gpu_paths[k].float() for k in path_keys)

    # --- CLS-token self-referential "unsupervised alignment": baseline (all
    # paths=1) CLS zero-shot logit against the class prototypes IS the pseudo
    # target -- no GT label needed, alignment(w) = how closely the candidate
    # weight vector's OWN CLS-based zero-shot logit DISTRIBUTION reproduces
    # that baseline distribution (softmax over classes, at the model's own
    # learned logit_scale, matching the standard CLIP zero-shot convention).
    cls_baseline_probs = None
    logit_scale = None
    if alignment_mode == 'unsup_cls':
        logit_scale = cls_logit_scale if cls_logit_scale is not None else model.logit_scale.exp().item()
        cls_base_sum = sum(gpu_cls_paths[k].float() for k in path_keys)  # (1, N, D_int)
        e_cls_baseline = embed_cls_maskclip(visual, cls_base_sum.half())
        cls_baseline_logits = e_cls_baseline @ tf_nobg.T  # (N, n_classes_nobg), cosine sim
        cls_baseline_probs = F.softmax(cls_baseline_logits * logit_scale, dim=-1)
        print(f'  CLS-based unsupervised alignment: baseline (all-ones) CLS zero-shot '
              f'distribution (logit_scale={logit_scale:.1f}) computed as the self-referential '
              f'pseudo target (no GT labels used); score metric={cls_align_metric}')

    def evaluate(cumsum_fp32, w=None):
        e_w = embed_maskclip(visual, to_full(cumsum_fp32))
        A_w = torch.bmm(e_w, e_w.transpose(1, 2))
        diff2 = (A_w - A_pseudo) ** 2
        unsup_locality = -diff2[eye_mask.expand_as(diff2)].mean().item()
        # reference-only (also computed in unsup_cls mode, cheap): real supervised alignment
        logits_nobg = F.normalize(e_w, dim=-1) @ tf_nobg.T
        c, t = pa.pixel_acc(logits_nobg, masks_clip)
        real_alignment = c / t if t > 0 else 0.0

        if alignment_mode == 'unsup_cls':
            cls_cumsum = sum(w[k] * gpu_cls_paths[k].float() for k in path_keys)
            e_cls = embed_cls_maskclip(visual, cls_cumsum.half())
            logits_cls = e_cls @ tf_nobg.T
            probs_cls = F.softmax(logits_cls * logit_scale, dim=-1)
            if cls_align_metric == 'cosine':
                unsup_cls_alignment = F.cosine_similarity(logits_cls, cls_baseline_logits, dim=-1).mean().item()
            elif cls_align_metric == 'kl':
                unsup_cls_alignment = -kl_divergence(cls_baseline_probs, probs_cls).mean().item()
            elif cls_align_metric == 'tv':
                unsup_cls_alignment = -tv_distance(cls_baseline_probs, probs_cls).mean().item()
            elif cls_align_metric == 'hellinger':
                unsup_cls_alignment = -hellinger_distance(cls_baseline_probs, probs_cls).mean().item()
            else:  # 'js' (default): symmetric, bounded [0, ln2] -- negated so higher=better, 0=perfect match
                unsup_cls_alignment = -js_divergence(cls_baseline_probs, probs_cls).mean().item()
            return unsup_locality, unsup_cls_alignment, real_alignment

        if alignment_mode == 'fgbg_sep':
            fg_sum = (e_w * fg_mask_t.unsqueeze(-1)).sum(dim=1)
            fg_cnt = fg_mask_t.sum(dim=1, keepdim=True).clamp_min(1)
            fg_emb = F.normalize(fg_sum / fg_cnt, dim=-1)
            bg_sum = (e_w * bg_mask_t.unsqueeze(-1)).sum(dim=1)
            bg_cnt = bg_mask_t.sum(dim=1, keepdim=True).clamp_min(1)
            bg_emb = F.normalize(bg_sum / bg_cnt, dim=-1)
            logit_fg = fg_emb @ tf_nobg.T
            logit_bg = bg_emb @ tf_nobg.T
            # -cosine_similarity: identical FG/BG logit profiles (cos=1, NOT
            # separated) -> score=-1 (worst); opposite profiles (cos=-1,
            # well separated) -> score=+1 (best). Only images with both FG
            # and BG patches present contribute.
            dissim = -F.cosine_similarity(logit_fg, logit_bg, dim=-1)
            fgbg_score = dissim[valid_img].mean().item() if valid_img.any() else 0.0
            return unsup_locality, fgbg_score, real_alignment

        if alignment_mode == 'fg_cls_consistency':
            # GT-foreground patch-pooled logit vs the (path-decomposed) CLS
            # token's own logit, for the SAME weight w -- a self-consistency
            # check: does the model's global CLS summary agree with what the
            # actual foreground content says? Unlike fgbg_sep (wants FG/BG
            # DISSIMILAR), here we want FG and CLS SIMILAR (CLS is supposed
            # to represent the foreground/main-subject), so score = +cosine
            # similarity directly (higher = more consistent = better).
            fg_sum = (e_w * fg_mask_t.unsqueeze(-1)).sum(dim=1)
            fg_cnt = fg_mask_t.sum(dim=1, keepdim=True).clamp_min(1)
            fg_emb = F.normalize(fg_sum / fg_cnt, dim=-1)
            logit_fg = fg_emb @ tf_nobg.T
            cls_cumsum = sum(w[k] * gpu_cls_paths[k].float() for k in path_keys)
            e_cls = embed_cls_maskclip(visual, cls_cumsum.half())
            logit_cls = e_cls @ tf_nobg.T
            sim = F.cosine_similarity(logit_fg, logit_cls, dim=-1)
            fg_cls_score = sim[valid_img_fg].mean().item() if valid_img_fg.any() else 0.0
            return unsup_locality, fg_cls_score, real_alignment

        if alignment_mode == 'unsup_margin':
            # Fully label-free semantic sharpness: for each patch embedding, compute
            # cosine similarity to all class text prototypes and measure the gap
            # between top-1 and the mean of top-2..top-(K+1).
            # High margin = the patch confidently belongs to one class vs others
            #             = better text-alignment quality (no GT masks needed).
            # Caveat: margin alone can be gamed by feature collapse (all patches
            # look identical, all predict same class with high confidence). Always
            # combine with locality (align_weight < 1.0) to guard against this.
            logits_margin = e_w @ tf_nobg.T               # (B, N_patch, n_classes)
            sorted_logits = logits_margin.sort(dim=-1, descending=True).values
            top1     = sorted_logits[..., 0]               # (B, N_patch)
            topK_rest = sorted_logits[..., 1:margin_k + 1].mean(dim=-1)  # (B, N_patch)
            margin_score = (top1 - topK_rest).mean().item()
            return unsup_locality, margin_score, real_alignment

        if alignment_mode == 'text_entropy_im':
            # Information Maximization (IM) on patch-text cosine similarity distribution.
            # Applies temperature-scaled softmax to per-patch class logits, then computes:
            #   score = H(avg_probs_across_patches) - avg(H(per_patch_probs))
            #         = I(patch_identity ; class_prediction)  [mutual information form]
            # High score = per-patch predictions are confident (low avg H) AND diverse
            # across patches (high global H). Avoids pure-entropy-min's collapse into
            # a single class. Fully label-free: only class text embeddings needed.
            eps = 1e-8
            logits_im = e_w @ tf_nobg.T                           # (B, N_patch, n_classes)
            probs_im = F.softmax(logits_im * entropy_temp, dim=-1)  # temperature-scaled

            patch_H = -(probs_im * (probs_im + eps).log()).sum(dim=-1)   # (B, N_patch)
            avg_patch_H = patch_H.mean()                                  # scalar

            mean_probs = probs_im.mean(dim=1)                             # (B, n_classes)
            global_H = -(mean_probs * (mean_probs + eps).log()).sum(dim=-1)  # (B,)
            avg_global_H = global_H.mean()                                # scalar

            im_score = (avg_global_H - avg_patch_H).item()
            return unsup_locality, im_score, real_alignment

        return unsup_locality, real_alignment, real_alignment

    return path_keys, gpu_paths, base_sum, evaluate


def run_greedy_unsup(model_key, dataset_size, n_images, out_dir, candidates=CANDIDATES, n_rounds=10,
                      order_mode='gain_desc', seed=0, out_suffix='', anneal_stages=None,
                      pseudo_paths=('Layer_3_attn', 'Layer_4_attn'), align_weight=0.0, svd_debias_s=0,
                      alignment_mode='real', cls_align_metric='js', cls_logit_scale=None,
                      margin_k=5, entropy_temp=15.0):
    miou_weight = 1.0 - align_weight
    def score(v):
        return miou_weight * v[0] + align_weight * v[1]

    print(f'\n{"="*65}\n  {model_key} | imagenet_s{dataset_size} | UNSUPERVISED-locality greedy '
          f'autoregressive (pseudo_paths={pseudo_paths}, svd_debias_s={svd_debias_s}, '
          f'alignment_mode={alignment_mode}, cls_align_metric={cls_align_metric}, '
          f'cls_logit_scale={cls_logit_scale}, grid={len(candidates)}, order={order_mode}, '
          f'anneal={anneal_stages}, score=unsup_loc*{miou_weight:.2f}+align*{align_weight:.2f})\n{"="*65}')

    path_keys, gpu_paths, base_sum, evaluate = setup_unsup_imagenet_s(
        model_key, n_images, dataset_size, list(pseudo_paths), svd_debias_s=svd_debias_s,
        alignment_mode=alignment_mode, cls_align_metric=cls_align_metric, cls_logit_scale=cls_logit_scale,
        margin_k=margin_k, entropy_temp=entropy_temp)

    deltas = {k: gpu_paths[k].float() for k in path_keys}
    P = len(path_keys)

    def eval_w(w):
        cumsum = base_sum.clone()
        for k in path_keys:
            wk = w[k]
            if wk != 1.0:
                cumsum = cumsum - (1.0 - wk) * deltas[k]
        return evaluate(cumsum, w)

    w1 = {k: 1.0 for k in path_keys}
    baseline_v = eval_w(w1)
    print(f'  baseline (all=1): unsup_locality={baseline_v[0]:.6f} align[{alignment_mode}]={baseline_v[1]:.6f} '
          f'real_alignment(ref)={baseline_v[2]:.4f}')

    baseline_score = score(baseline_v)
    single_drop_gain = {}
    single_drop_best = {}
    for k in path_keys:
        best_val, best_score = 1.0, baseline_score
        for c in candidates:
            w = dict(w1); w[k] = c
            v = eval_w(w)
            if score(v) > best_score:
                best_score, best_val = score(v), c
        single_drop_gain[k] = best_score - baseline_score
        single_drop_best[k] = best_val

    order = sorted(path_keys, key=lambda k: -abs(single_drop_gain[k])) if order_mode == 'gain_desc' \
        else list(path_keys)
    print(f'  path order (mode={order_mode}), first 8: {order[:8]}')

    naive_w = {k: single_drop_best[k] for k in path_keys}
    naive_v = eval_w(naive_w)
    print(f'  naive independent combo: unsup_locality={naive_v[0]:.6f} '
          f'(baseline {baseline_v[0]:.6f}, delta={naive_v[0]-baseline_v[0]:+.6f})')

    n_points = len(candidates)

    def path_candidates(round_idx, pos_idx):
        if not anneal_stages:
            return candidates
        combined_fraction = (round_idx + (pos_idx + 1) / len(order)) / n_rounds
        return anneal_candidates(combined_fraction, anneal_stages, n_points)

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
        print(f'  round {rnd+1}: unsup_locality={final_v[0]:.6f} align[{alignment_mode}]={final_v[1]:.6f} '
              f'real_alignment(ref)={final_v[2]:.4f} changed={changed}')
        history.append({'round': rnd + 1, 'weights': dict(w), 'unsup_locality': final_v[0],
                         'search_align_metric': final_v[1], 'real_alignment': final_v[2]})
        if not changed and not anneal_stages:
            break

    final_v = eval_w(w)
    print(f'  FINAL: unsup_locality={final_v[0]:.6f} align[{alignment_mode}]={final_v[1]:.6f} '
          f'real_alignment(ref)={final_v[2]:.4f} '
          f'score={score(final_v):.6f} (baseline score={baseline_score:.6f}, '
          f'delta={score(final_v)-baseline_score:+.6f})  vs naive delta={score(naive_v)-baseline_score:+.6f}')
    suppressed = {k: v for k, v in w.items() if v < 0.9}
    print(f'  paths suppressed (w<0.9) in final combo: {len(suppressed)} / {P}')
    for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
        print(f'    {k:16s} w={v:.2f}')

    result = {
        '_model': model_key, '_dataset': f'imagenet_s{dataset_size}', '_n_images': n_images,
        '_path_keys': path_keys, '_candidates': candidates, '_n_rounds_budget': n_rounds,
        '_order_mode': order_mode, '_seed': seed, '_anneal_stages': anneal_stages,
        '_align_weight': align_weight, '_pseudo_paths': list(pseudo_paths), '_svd_debias_s': svd_debias_s,
        '_alignment_mode': alignment_mode, '_cls_align_metric': cls_align_metric if alignment_mode == 'unsup_cls' else None,
        # 'real_alignment' is ALWAYS the true GT-mask pixel-accuracy metric (reference only,
        # never used by the search when alignment_mode='unsup_cls'). 'search_align_metric' is
        # whatever alignment_mode actually optimized (== real_alignment when mode='real').
        'baseline': {'unsup_locality': baseline_v[0], 'search_align_metric': baseline_v[1], 'real_alignment': baseline_v[2]},
        'order': order,
        'single_drop_gain': single_drop_gain,
        'single_drop_best': single_drop_best,
        'naive_combo': {'weights': naive_w, 'unsup_locality': naive_v[0], 'search_align_metric': naive_v[1], 'real_alignment': naive_v[2]},
        'autoregressive_history': history,
        'autoregressive_final': {'weights': w, 'unsup_locality': final_v[0], 'search_align_metric': final_v[1], 'real_alignment': final_v[2]},
    }
    suffix = out_suffix if out_suffix else '_unsup'
    out_path = os.path.join(out_dir, f'path_greedy_autoregressive{suffix}_imagenet_s{dataset_size}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f)
    print(f'  Saved -> {out_path}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=300, choices=list(pa.IMAGENET_S_ROOTS.keys()))
    parser.add_argument('--n-images', type=int, default=150)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--n-rounds', type=int, default=10)
    parser.add_argument('--grid-step', type=float, default=0.25)
    parser.add_argument('--min-weight', type=float, default=0.0)
    parser.add_argument('--order', default='gain_desc', choices=['gain_desc', 'natural'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-suffix', default='')
    parser.add_argument('--anneal', default='0.2:0.7,0.8:0.4,1.0:0.0')
    parser.add_argument('--align-weight', type=float, default=0.0,
                         help='0..1: mix in REAL (supervised) alignment with the search score. '
                              'Default 0 = pure unsupervised-locality search.')
    parser.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn',
                         help='comma-separated path keys whose weight=1-combination (all others=0) '
                              'defines the fixed pseudo-GT patch-affinity target.')
    parser.add_argument('--svd-debias-s', type=int, default=0,
                         help='if >0: before building the pseudo-GT affinity, project each image\'s '
                              'own (N_patch, D) pseudo-path feature matrix onto the orthogonal '
                              'complement of its top-s right singular vectors (removes the dominant '
                              '-- hypothesized positional/structural -- subspace). 0 = disabled.')
    parser.add_argument('--alignment-mode', default='real',
                         choices=['real', 'unsup_cls', 'fgbg_sep', 'fg_cls_consistency',
                                  'unsup_margin', 'text_entropy_im'],
                         help='"real" (default): GT-mask pixel-accuracy alignment (supervised). '
                              '"unsup_cls": fully label-free -- CLS token is path-decomposed too; '
                              'the baseline (all-ones) CLS zero-shot logit against class prototypes '
                              'is the self-referential pseudo target, scored via --cls-align-metric. '
                              '"fgbg_sep": GT-mask-based (supervised) but not accuracy-based -- mean-pool '
                              'patch embeddings separately over GT-foreground and GT-background patches, '
                              'dot each with the class text prototypes, score = how DISSIMILAR (negative '
                              'cosine similarity) the two resulting per-class logit profiles are. '
                              '"fg_cls_consistency": GT-foreground patch-pooled logit vs the path-decomposed '
                              'CLS token\'s own logit (same weight w) -- score = +cosine similarity '
                              '(higher = CLS agrees more with what the actual foreground content says).')
    parser.add_argument('--cls-align-metric', default='js', choices=['js', 'kl', 'cosine', 'tv', 'hellinger'],
                         help='Only used when --alignment-mode unsup_cls. "js" (default): negative '
                              'Jensen-Shannon divergence between the softmax(logit*logit_scale) '
                              'distributions. "kl": negative KL(baseline || candidate). "cosine": '
                              'cosine similarity of the raw (pre-softmax) logit vectors. "tv": negative '
                              'total-variation distance (no log term, bounded [0,1]). "hellinger": '
                              'negative Hellinger distance (sqrt-compressed, bounded [0,1]).')
    parser.add_argument('--cls-logit-scale', type=float, default=None,
                         help='Only used when --cls-align-metric is js/kl. Temperature for the '
                              'softmax(logit*scale) used to build both distributions. Default: use '
                              'the model\'s own learned logit_scale (~100, CLIP\'s standard zero-shot '
                              'temperature) -- but that makes the distribution near one-hot, so even '
                              'tiny path-weight changes cause large JS/KL swings and the search can '
                              'freeze at baseline. Pass a smaller value (e.g. 5-10) to soften it.')
    parser.add_argument('--margin-k', type=int, default=5,
                         help='Only used when --alignment-mode unsup_margin. '
                              'margin = top1_cosim - mean(top2..top-(K+1) cosim) per patch. '
                              'K=1 is top1-top2 (most discriminative but noisier); '
                              'K=5 (default) averages out noise from similar class names. '
                              'Higher=better margin score => better text-discriminability. '
                              'Combine with --align-weight < 1.0 to avoid feature collapse.')
    parser.add_argument('--entropy-temp', type=float, default=15.0,
                         help='Only used when --alignment-mode text_entropy_im. '
                              'Temperature for softmax(logit * temp) before computing '
                              'per-patch entropy and global (mean-distribution) entropy. '
                              'IM score = H(avg_probs_over_patches) - avg(H(per_patch_probs)). '
                              'Higher temperature → sharper distributions → larger IM range. '
                              'Default 15 matches the other-server configuration.')
    args = parser.parse_args()
    n_steps = int(round(1.0 / args.grid_step))
    candidates = [round(args.min_weight + i * (1.0 - args.min_weight) / n_steps, 4) for i in range(n_steps + 1)]
    anneal_stages = None
    if args.anneal:
        anneal_stages = sorted(((float(a), float(b)) for a, b in
                                 (pair.split(':') for pair in args.anneal.split(','))), key=lambda x: x[0])
        if args.min_weight > 0:
            # clamp every stage's floor to --min-weight, otherwise a late/wide anneal
            # stage (e.g. the default schedule's final floor=0.0) silently overrides
            # --min-weight and lets weights drop below the requested floor anyway.
            anneal_stages = [(thr, max(floor, args.min_weight)) for thr, floor in anneal_stages]
    pseudo_paths = args.pseudo_paths.split(',')
    run_greedy_unsup(args.model, args.dataset_size, args.n_images, args.out_dir, candidates, args.n_rounds,
                      args.order, args.seed, args.out_suffix, anneal_stages, pseudo_paths, args.align_weight,
                      args.svd_debias_s, args.alignment_mode, args.cls_align_metric, args.cls_logit_scale,
                      args.margin_k, args.entropy_temp)
