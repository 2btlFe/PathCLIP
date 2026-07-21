#!/usr/bin/env python3
"""
path_text_shapley_ig.py

TEXT-path Shapley value (K=100 Monte Carlo permutation) AND Local
Integrated Gradients (weight 1.0 -> 0.5, trapezoidal rule), computed with
TWO value functions instead of the vision-side locality/alignment pair:

  visual_alignment   : mean cosine similarity between each foreground-GT
                       patch's FIXED image embedding (vision paths held at
                       baseline=1.0, standard MaskCLIP reconstruction) and
                       its GT class's TEXT embedding (the one built from the
                       text-path coalition/weights being evaluated). Same
                       metric as path_local_ig_text.py's diff_alignment.
  neg_interclass_sim : NEGATIVE mean pairwise cosine similarity among all
                       (no-background) class text embeddings built from the
                       same coalition/weights -- i.e. how well-SEPARATED the
                       classes are. Negated so that, consistent with every
                       other value function in this analysis suite, HIGHER
                       = BETTER (more separated classes = higher value).
                       Raw (non-negated) inter-class cosine similarity is
                       what path_analysis_eva.py's inter_class_sim computes;
                       this is just -1 times that.

Both value functions only need the differentiable/no-grad TEXT
reconstruction (embed + Layer_i_attn + Layer_i_ffn -> ln_final -> EOT pool
-> text_projection), captured ONCE (like path_local_ig_text.py), then
cheaply recombined per Shapley coalition / IG integration step -- vision is
never re-run.

Usage:
  python path_text_shapley_ig.py --model vitb16 --dataset-size 300 --n-images 24 \
      --n-perms 100 --target-value 0.5 --n-steps 50
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from imagenet_s_utils import build_classes
from path_local_ig_text import capture_text_paths  # reuse capture exactly as-is

MODELS    = pa.MODELS
TEMPLATES = pa.TEMPLATES
BATCH     = pa.BATCH
DEVICE    = pa.DEVICE


@torch.no_grad()
def get_fixed_vision_embeddings(model, visual, imgs, N):
    capture = pa.VisCapture()
    visual.weight_policy = capture
    n_vis_all = len(visual.transformer.resblocks)
    v_path_keys = pa.vis_keys(n_vis_all)

    def vision_embed(batch_half):
        model.encode_image(batch_half, external_feats=None, beta=1.2, gamma=3.0)
        vpaths = capture.paths
        s = sum(vpaths[k] for k in v_path_keys)
        last_blk = visual.transformer.resblocks[-1]
        x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s), clip_type='MaskCLIP')
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x.float())
        x = x @ visual.proj.float()
        return F.normalize(x, dim=-1)

    emb_chunks = []
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        emb_chunks.append(vision_embed(batch))
    return torch.cat(emb_chunks, dim=0)  # (N, N_patch, D_emb) fp32


def build_reconstruct_fn(model, paths, toks, n_classes_withbg, n_templates, path_keys):
    model.ln_final.float()
    if isinstance(model.text_projection, torch.nn.Linear):
        model.text_projection.float()
        proj_fn = lambda t: model.text_projection(t)
    else:
        proj_f32 = model.text_projection.float()
        proj_fn = lambda t: t @ proj_f32
    stacked = torch.stack([paths[k] for k in path_keys], dim=0)  # (P, L_seq, n_cls*n_tmpl, D) fp32

    from open_clip.transformer import text_global_pool

    def reconstruct_text(weights):
        s = torch.einsum('p, p l n d -> l n d', weights, stacked)
        s = s.permute(1, 0, 2)
        s = model.ln_final(s)
        pooled, _ = text_global_pool(s, toks, model.text_pool_type)
        pooled = proj_fn(pooled)
        emb = F.normalize(pooled, dim=-1)
        emb = emb.view(n_classes_withbg, n_templates, -1).mean(dim=1)
        return F.normalize(emb, dim=-1)  # (n_classes_withbg, D_emb)

    return reconstruct_text


def build_value_fns(reconstruct_text, fixed_img_emb_nobg, masks_clip):
    N_img, N_patch, D_emb = fixed_img_emb_nobg.shape
    align_valid = torch.zeros(N_img, N_patch, dtype=torch.bool, device=DEVICE)
    align_cls = torch.zeros(N_img, N_patch, dtype=torch.long, device=DEVICE)
    for b in range(N_img):
        gt = masks_clip[b].ravel()
        valid = gt != 255
        align_valid[b] = torch.from_numpy(valid).to(DEVICE)
        gt_safe = gt.copy()
        gt_safe[~valid] = 0
        align_cls[b] = torch.from_numpy(gt_safe.astype('int64')).to(DEVICE)

    def visual_alignment(weights):
        tf_withbg = reconstruct_text(weights)
        tf_nobg = tf_withbg[1:]
        logits = fixed_img_emb_nobg @ tf_nobg.T
        cos = logits.gather(2, align_cls.unsqueeze(-1)).squeeze(-1)
        cos = cos[align_valid]
        return cos.mean()

    def neg_interclass_sim(weights):
        tf_withbg = reconstruct_text(weights)
        tf_nobg = tf_withbg[1:]  # exclude background from "class" comparison
        n = tf_nobg.shape[0]
        sim = tf_nobg @ tf_nobg.T
        mean_offdiag = (sim.sum() - sim.diagonal().sum()) / (n * (n - 1))
        return -mean_offdiag

    return visual_alignment, neg_interclass_sim


# ── Shapley (no-grad, binary coalition weights) ──────────────────────────────
@torch.no_grad()
def run_shapley(visual_align_fn, interclass_fn, path_keys, n_perms=100, seed=0):
    rng = np.random.RandomState(seed)
    P = len(path_keys)

    zero_w = torch.zeros(P, device=DEVICE)
    one_w = torch.ones(P, device=DEVICE)
    v0_align, v0_ic = visual_align_fn(zero_w).item(), interclass_fn(zero_w).item()
    v1_align, v1_ic = visual_align_fn(one_w).item(), interclass_fn(one_w).item()
    print(f'  v(empty): align={v0_align:.5f}  interclass={v0_ic:.5f}')
    print(f'  v(full):  align={v1_align:.5f}  interclass={v1_ic:.5f}')

    shap_align = {k: 0.0 for k in path_keys}
    shap_ic = {k: 0.0 for k in path_keys}

    for p in range(n_perms):
        perm = path_keys.copy()
        rng.shuffle(perm)
        w = torch.zeros(P, device=DEVICE)
        idx_of = {k: i for i, k in enumerate(path_keys)}
        prev_align, prev_ic = v0_align, v0_ic
        for key in perm:
            w[idx_of[key]] = 1.0
            cur_align = visual_align_fn(w).item()
            cur_ic = interclass_fn(w).item()
            shap_align[key] += (cur_align - prev_align)
            shap_ic[key] += (cur_ic - prev_ic)
            prev_align, prev_ic = cur_align, cur_ic
        if (p + 1) % 20 == 0 or p == n_perms - 1:
            print(f'  PERM {p+1}/{n_perms}  (full: align={prev_align:.5f} ic={prev_ic:.5f})')

    for k in path_keys:
        shap_align[k] /= n_perms
        shap_ic[k] /= n_perms

    return {
        'v_empty_align': v0_align, 'v_full_align': v1_align,
        'v_empty_interclass': v0_ic, 'v_full_interclass': v1_ic,
        'shapley_align': shap_align, 'shapley_interclass': shap_ic,
    }


# ── Local IG ──────────────────────────────────────────────────────────────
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


def run_local_ig(visual_align_fn, interclass_fn, path_keys, target_value=0.5, n_steps=50):
    P = len(path_keys)
    reference = torch.ones(P, device=DEVICE)
    individual = {}
    for idx, k in enumerate(path_keys):
        target = reference.clone()
        target[idx] = target_value
        r_align = local_integrated_gradients(visual_align_fn, reference, target, n_steps)
        r_ic = local_integrated_gradients(interclass_fn, reference, target, n_steps)
        individual[k] = {
            'visual_alignment': {'lig': r_align['attribution'][idx].item(), 'score_diff': r_align['score_difference'],
                                  'completeness_error': r_align['completeness_error']},
            'interclass': {'lig': r_ic['attribution'][idx].item(), 'score_diff': r_ic['score_difference'],
                            'completeness_error': r_ic['completeness_error']},
        }
        print(f'  {k:16s} align_LIG={r_align["attribution"][idx].item():+.5f} '
              f'(err={r_align["completeness_error"]:+.1e})   '
              f'ic_LIG={r_ic["attribution"][idx].item():+.5f} (err={r_ic["completeness_error"]:+.1e})')
    return individual


def analyze(model_key, out_dir='path_analysis_results', dataset_size=300, n_images=24,
            n_perms=100, target_value=0.5, n_steps=50, seed=0):
    cfg = MODELS[model_key]
    root = pa.IMAGENET_S_ROOTS[dataset_size]
    crop, patch = cfg['crop'], cfg['patch']
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*65}')
    print(f'  {model_key}  |  TEXT Shapley+LIG (visual_alignment / interclass_sim)')
    print(f'  n_images={n_images}  n_perms={n_perms}  target={target_value}  n_steps={n_steps}')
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

    print('[3/5] Fixed vision embeddings (vision paths at baseline=1.0) ...')
    fixed_img_emb_nobg = get_fixed_vision_embeddings(model, visual, imgs, N)

    print('[4/5] Capturing text paths (fp32) ...')
    paths, toks, n_cls_wb, n_tmpl = capture_text_paths(model, tokenizer, classes_withbg)
    n_text_layers = len(model.transformer.resblocks)
    path_keys = ['embed'] + [f'Layer_{i}_{t}' for i in range(n_text_layers) for t in ('attn', 'ffn')]
    P = len(path_keys)
    print(f'  n_text_layers={n_text_layers}  n_paths={P}  n_classes_withbg={n_cls_wb}')

    reconstruct_text = build_reconstruct_fn(model, paths, toks, n_cls_wb, n_tmpl, path_keys)
    visual_align_fn, interclass_fn = build_value_fns(reconstruct_text, fixed_img_emb_nobg, masks_clip)

    print(f'[5a/5] Shapley ({n_perms} permutations) ...')
    shap = run_shapley(visual_align_fn, interclass_fn, path_keys, n_perms=n_perms, seed=seed)
    eff_align = sum(shap['shapley_align'].values())
    eff_ic = sum(shap['shapley_interclass'].values())
    print(f'  efficiency check: sum(shapley_align)={eff_align:.5f} vs v_full-v_empty='
          f'{shap["v_full_align"]-shap["v_empty_align"]:.5f}')
    print(f'  efficiency check: sum(shapley_interclass)={eff_ic:.5f} vs v_full-v_empty='
          f'{shap["v_full_interclass"]-shap["v_empty_interclass"]:.5f}')

    print(f'[5b/5] Local IG (target={target_value}, n_steps={n_steps}) ...')
    lig = run_local_ig(visual_align_fn, interclass_fn, path_keys, target_value=target_value, n_steps=n_steps)

    result = {
        '_n_images': N, '_n_perms': n_perms, '_target_value': target_value, '_n_steps': n_steps,
        'path_keys': path_keys,
        'shapley': shap, 'local_ig': lig,
    }
    out_path = os.path.join(out_dir, f'path_text_shapley_ig_{model_key}_s{dataset_size}.json')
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
    parser.add_argument('--n-perms', type=int, default=100)
    parser.add_argument('--target-value', type=float, default=0.5)
    parser.add_argument('--n-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    analyze(args.model, out_dir=args.out_dir, dataset_size=args.dataset_size, n_images=args.n_images,
            n_perms=args.n_perms, target_value=args.target_value, n_steps=args.n_steps, seed=args.seed)
