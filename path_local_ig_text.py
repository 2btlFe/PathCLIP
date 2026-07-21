#!/usr/bin/env python3
"""
path_local_ig_text.py

Local Integrated Gradients over TEXT-encoder path weights, mirroring
path_local_ig.py's methodology exactly but on the other half of CLIP: here
VISION path weights are held fixed at their baseline (uniform 1.0, standard
MaskCLIP-style dense reconstruction), and the class-prompt TEXT encoder's
own per-layer attn/ffn contributions (plus the initial token+positional
"embed" path) are the ones being attenuated (1.0 -> target_value) and
integrated via the trapezoidal rule.

The text transformer's residual stream is additively decomposable exactly
like the vision side (`x = x + attn_path + ffn_path` at every layer, see
open_clip/transformer.py Transformer.forward's existing but non-capturing
"path decomposition mode" for text_path_weights -- this script reimplements
that same loop by hand so it can not only reweight but also CAPTURE the
per-layer path tensors once for cheap reuse across every IG integration
step, matching the vision-side VisCapture-then-reweight pattern).

Score functions (same differentiable surrogates as path_local_ig.py):
  diff_alignment : mean cosine similarity between each foreground-GT patch's
                   FIXED image embedding and its GT class's (path-weighted,
                   differentiable) text embedding.
  diff_locality  : soft IoU between the per-patch softmax probability
                   (temperature = logit_scale) of each image's single
                   relevant foreground class's (differentiable) text
                   embedding, and the binary foreground mask.

Usage:
  python path_local_ig_text.py --model vitb16 --dataset-size 300 --n-images 24 \
      --target-value 0.5 --n-steps 50
"""
import os, sys, json, argparse
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from open_clip.transformer import text_global_pool
from imagenet_s_utils import build_classes

MODELS    = pa.MODELS
TEMPLATES = pa.TEMPLATES
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE
LOGIT_SCALE = 40.0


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

    return {
        'attribution': attribution.detach().cpu(),
        'reference_score': ref_score,
        'target_score': tgt_score,
        'score_difference': score_diff,
        'completeness_error': completeness_error,
    }


@torch.no_grad()
def capture_text_paths(model, tokenizer, classes_withbg):
    """
    Tokenize every (class, template) prompt for the WITH-background class
    list, run the manual per-layer text decomposition once, and return:
      paths   : {key -> (L_seq, n_classes*n_templates, D) fp32 LND}
      toks    : (n_classes*n_templates, L_seq) int token ids (needed for
                argmax EOT pooling)
      n_classes, n_templates
    """
    transformer = model.transformer
    cast_dtype = transformer.get_cast_dtype()

    all_toks = []
    for cls in classes_withbg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES])  # (n_templates, L_seq)
        all_toks.append(toks)
    toks = torch.cat(all_toks, dim=0).to(DEVICE)  # (n_classes*n_templates, L_seq)

    x = model.token_embedding(toks).to(cast_dtype)
    x = x + model.positional_embedding.to(cast_dtype)
    x = x.permute(1, 0, 2)  # LND
    attn_mask = model.attn_mask

    paths = {'embed': x.float()}
    for idx, r in enumerate(transformer.resblocks):
        x_norm = r.ln_1(x)
        attn_path = r.ls_1(r.attention(q_x=x_norm, attn_mask=attn_mask))
        ffn_path = r.ls_2(r.mlp(r.ln_2(x + attn_path)))
        paths[f'Layer_{idx}_attn'] = attn_path.float()
        paths[f'Layer_{idx}_ffn'] = ffn_path.float()
        x = x + attn_path + ffn_path

    return paths, toks, len(classes_withbg), len(TEMPLATES)


def build_text_score_fns(model, paths, toks, n_classes_withbg, n_templates,
                          fixed_img_emb_withbg, fixed_img_emb_nobg,
                          masks_locality, masks_clip, path_keys):
    model.ln_final.float()
    if isinstance(model.text_projection, torch.nn.Linear):
        model.text_projection.float()
        proj_fn = lambda t: model.text_projection(t)
    else:
        proj_f32 = model.text_projection.float()
        proj_fn = lambda t: t @ proj_f32

    stacked = torch.stack([paths[k] for k in path_keys], dim=0)  # (P, L_seq, n_cls*n_tmpl, D) fp32
    N_img, N_patch, D_emb = fixed_img_emb_withbg.shape

    def reconstruct_text(weights):
        s = torch.einsum('p, p l n d -> l n d', weights, stacked)  # (L_seq, n_cls*n_tmpl, D)
        s = s.permute(1, 0, 2)  # NLD
        s = model.ln_final(s)
        pooled, _ = text_global_pool(s, toks, model.text_pool_type)
        pooled = proj_fn(pooled)
        emb = F.normalize(pooled, dim=-1)  # (n_cls*n_tmpl, D_emb)
        emb = emb.view(n_classes_withbg, n_templates, -1).mean(dim=1)
        return F.normalize(emb, dim=-1)  # (n_classes_withbg, D_emb), averaged over templates

    # precompute per-image locality/alignment targets (same convention as vision script)
    fg_class = torch.zeros(N_img, dtype=torch.long, device=DEVICE)
    fg_mask = torch.zeros(N_img, N_patch, device=DEVICE)
    for b in range(N_img):
        gt = masks_locality[b].ravel()
        valid = gt != 255
        fg_vals = [v for v in set(gt[valid].tolist()) if v != 0]
        c = int(fg_vals[0]) if fg_vals else 0
        fg_class[b] = c
        fg_mask[b] = torch.from_numpy((gt == c).astype('float32')).to(DEVICE)

    align_valid = torch.zeros(N_img, N_patch, dtype=torch.bool, device=DEVICE)
    align_cls = torch.zeros(N_img, N_patch, dtype=torch.long, device=DEVICE)
    for b in range(N_img):
        gt = masks_clip[b].ravel()
        valid = gt != 255
        align_valid[b] = torch.from_numpy(valid).to(DEVICE)
        gt_safe = gt.copy()
        gt_safe[~valid] = 0
        align_cls[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)

    def diff_locality(weights):
        tf_withbg = reconstruct_text(weights)  # (n_cls_withbg, D_emb), differentiable
        logits = fixed_img_emb_withbg @ tf_withbg.T  # (N_img, N_patch, n_cls_withbg)
        probs = F.softmax(logits * LOGIT_SCALE, dim=-1)
        p_fg = probs.gather(2, fg_class.view(N_img, 1, 1).expand(N_img, N_patch, 1)).squeeze(-1)
        inter = (p_fg * fg_mask).sum(dim=1)
        union = p_fg.sum(dim=1) + fg_mask.sum(dim=1) - inter
        soft_iou = inter / (union + 1e-6)
        return soft_iou.mean()

    def diff_alignment(weights):
        tf_withbg = reconstruct_text(weights)
        tf_nobg = tf_withbg[1:]  # background is class 0, matches classes_withbg[1:] convention
        logits = fixed_img_emb_nobg @ tf_nobg.T
        cos = logits.gather(2, align_cls.unsqueeze(-1)).squeeze(-1)
        cos = cos[align_valid]
        return cos.mean()

    return diff_locality, diff_alignment


def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            target_value=0.5, n_steps=50):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  TEXT Local IG  |  target={target_value}  n_steps={n_steps}  n_images={n_images}')
    print(f'{"="*65}')

    print('[1/5] Loading data ...')
    wnids, classes_withbg = build_classes(root, include_background=True)
    n_classes_withbg = len(classes_withbg)
    imgs, masks_clip, masks_dino, masks_locality = pa.load_data(
        root, wnids, n_images, crop, patch, include_background=False)
    N = len(imgs)

    print('[2/5] Loading CLIP ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    print('[3/5] Fixed vision embeddings (all vision paths at baseline=1.0) ...')
    capture = pa.VisCapture()
    visual.weight_policy = capture
    n_vis_all = len(visual.transformer.resblocks)
    v_path_keys = pa.vis_keys(n_vis_all)

    @torch.no_grad()
    def vision_embed(batch_half):
        model.encode_image(batch_half, external_feats=None, beta=1.2, gamma=3.0)
        vpaths = capture.paths
        s = sum(vpaths[k] for k in v_path_keys)
        last_blk = visual.transformer.resblocks[-1]
        x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s), clip_type='MaskCLIP')
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x.float())
        x = x @ visual.proj.float()
        return F.normalize(x, dim=-1)  # (B, N_patch, D_emb)

    emb_chunks = []
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        emb_chunks.append(vision_embed(batch))
    fixed_img_emb_withbg = torch.cat(emb_chunks, dim=0)  # (N, N_patch, D_emb) fp32, same for with/nobg class sets
    fixed_img_emb_nobg = fixed_img_emb_withbg

    print('[4/5] Capturing text paths (fp32) ...')
    paths, toks, n_cls_wb, n_tmpl = capture_text_paths(model, tokenizer, classes_withbg)
    n_text_layers = len(model.transformer.resblocks)
    path_keys = ['embed'] + [f'Layer_{i}_{t}' for i in range(n_text_layers) for t in ('attn', 'ffn')]
    P = len(path_keys)
    print(f'  n_text_layers={n_text_layers}  n_paths={P}  n_classes_withbg={n_cls_wb}  n_templates={n_tmpl}')

    diff_locality, diff_alignment = build_text_score_fns(
        model, paths, toks, n_cls_wb, n_tmpl, fixed_img_emb_withbg, fixed_img_emb_nobg,
        masks_locality, masks_clip, path_keys)

    reference = torch.ones(P, device=DEVICE)

    print(f'[5/5] Individual Local IG (each TEXT path: 1.0 -> {target_value}), n_steps={n_steps} ...')
    individual = {}
    for idx, k in enumerate(path_keys):
        target = reference.clone()
        target[idx] = target_value
        r_loc = local_integrated_gradients(diff_locality, reference, target, n_steps)
        r_align = local_integrated_gradients(diff_alignment, reference, target, n_steps)
        individual[k] = {
            'locality': {'lig': r_loc['attribution'][idx].item(), 'score_diff': r_loc['score_difference'],
                         'completeness_error': r_loc['completeness_error']},
            'alignment': {'lig': r_align['attribution'][idx].item(), 'score_diff': r_align['score_difference'],
                          'completeness_error': r_align['completeness_error']},
        }
        print(f'  {k:16s} loc_LIG={r_loc["attribution"][idx].item():+.5f} (Δv={r_loc["score_difference"]:+.5f}, '
              f'err={r_loc["completeness_error"]:+.2e})   '
              f'align_LIG={r_align["attribution"][idx].item():+.5f} (Δv={r_align["score_difference"]:+.5f}, '
              f'err={r_align["completeness_error"]:+.2e})')

    result = {'_target_value': target_value, '_n_steps': n_steps, '_n_images': N,
              'path_keys': path_keys, 'individual': individual}
    out_path = os.path.join(out_dir, f'path_local_ig_text_{model_key}_s{dataset_size}_t{str(target_value).replace(".","")}.json')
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
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            target_value=args.target_value, n_steps=args.n_steps)
