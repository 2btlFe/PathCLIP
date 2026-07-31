#!/usr/bin/env python3
"""
path_weight_search_unsup.py

Ground-truth-free (unsupervised) greedy search for the per-path visual
ensemble weights consumed by `eval.py --weight-policy custom
--visual-custom-weights '[...]'`.

Objective ("clust+loc")
-----------------------
No labels are used anywhere in this script. Two signals are combined:

  1. Cluster-level mutual information (cluster_IM): a pseudo feature
     `pseudo_feat = e[Layer_3_attn] + e[Layer_4_attn]` is K-means clustered
     per image (K clusters over the patch grid). Each patch's class
     probability distribution (softmax over CLIP text prototypes) is
     averaged within each cluster, giving K "cluster prototypes":
         div_H  = H(mean_c cluster_prototype_c)      -- inter-cluster diversity
                  (do different regions of the image point to different classes?)
         conf_H = mean_c H(cluster_prototype_c)       -- intra-cluster confidence
                  (is each region internally confident?)
         cluster_IM = div_H - conf_H
     This is maximised: regions should disagree with each other (diversity)
     while each region individually stays confident.

  2. Locality regularization (capped): re-weighting paths changes the
     patch-affinity structure `A_w = e_w @ e_w^T`; `A_pseudo` (built once,
     from the same pseudo_feat) is treated as the reference structure.
     `loc = -mean((A_w - A_pseudo)^2)` (off-diagonal only), and only
     DEGRADATION relative to the baseline is penalised (improvement is not
     rewarded), so the search cannot exploit locality alone -- it is purely
     a guardrail against drifting too far from the original patch structure.

Both terms are normalised to 0 at the baseline (all weights = 1.0), so the
final score is `clust_rel + loc_rel`, both in comparable relative units.

Search
------
Greedy cyclic coordinate ascent over 12 units (conv + 11 (attn, ffn) layer
pairs). Each unit's (attn, ffn) pair is searched jointly on an 11x11 grid
in [0,1]; pairs with |c_attn - c_ffn| > --pair-delta are skipped (a layer's
attn/ffn weights are kept close together). Units are visited in order of
|single-unit gain| (largest first). Round-based annealing narrows the
candidate grid in early rounds (--anneal-floors, one floor per round) and
widens it in later rounds, so the search commits conservatively at first
and only takes bigger steps once the overall vector has stabilised a bit.

This intentionally runs on ImageNet-S (a large, diverse, readily-available
image pool) rather than the paper's actual eval datasets -- nothing about
the objective needs ImageNet-S's labels, it is only used as a source of
images. The resulting weights are meant to be evaluated afterwards on the
real benchmarks via `eval.py --weight-policy custom`; see
`run_weight_search_unsup.sh` for the full two-stage pipeline.

Usage:
  python path_weight_search_unsup.py --model vitb16 --n-images 150
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.cluster import KMeans
from timm.data import ImageNetInfo

import open_clip
from path_weight_search import MODELS, TEMPLATES, BATCH, DEVICE, CLIP_MEAN, CLIP_STD, vis_keys, VisCapture

IMAGENET_S_ROOTS = {
    50: '/workspace/hdd0/byeongcheol/ImageNetS50',
    300: '/workspace/hdd0/byeongcheol/ImageNetS300',
    919: '/workspace/hdd0/byeongcheol/ImageNetS919',
}


def build_classes(root):
    """wnids (sorted synsets under <root>/validation) + CLIP prompt names
    (['background', name_0, name_1, ...]) derived from WordNet lemmas."""
    val_dir = os.path.join(root, 'validation')
    wnids = sorted(os.listdir(val_dir))
    info = ImageNetInfo('imagenet-1k')
    names = []
    for w in wnids:
        try:
            names.append(info.label_name_to_description(w).split(',')[0].strip())
        except KeyError:
            names.append(w)
    return wnids, ['background'] + names


def load_data(root, wnids, n, crop, patch):
    """Loads `n` images (round-robin across classes so a truncated n still
    covers every class) with no-background segmentation masks resized to
    the patch grid. Masks aren't used by the search objective itself (it's
    label-free) -- only the images are."""
    grid = crop // patch
    n_fg = len(wnids)
    val_dir = os.path.join(root, 'validation')

    per_class = {w: sorted(os.listdir(os.path.join(val_dir, w))) for w in wnids}
    order, i = [], 0
    while any(i < len(fs) for fs in per_class.values()):
        for w in wnids:
            if i < len(per_class[w]):
                order.append((w, per_class[w][i]))
        i += 1
    if n and n > 0:
        order = order[:n]

    img_tfm = transforms.Compose([
        transforms.Resize((crop, crop)),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])

    imgs = []
    for w, fname in order:
        ip = os.path.join(val_dir, w, fname)
        if os.path.exists(ip):
            imgs.append(img_tfm(Image.open(ip).convert('RGB')))
    print(f'  Loaded {len(imgs)} images  grid={grid}x{grid}  n_fg_classes={n_fg}')
    return imgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='vitb16',
                    choices=['vitb16', 'vitb16_metaclip'])
    p.add_argument('--dataset-size', type=int, default=300, choices=[50, 300, 919],
                    help='ImageNet-S split (image pool only, not used as ground truth).')
    p.add_argument('--n-images', type=int, default=150)
    p.add_argument('--n-clusters', type=int, default=5)
    p.add_argument('--attn-layers', default='3,4')
    p.add_argument('--pseudo-paths', default='Layer_3_attn,Layer_4_attn')
    p.add_argument('--entropy-temp', type=float, default=15.0)
    p.add_argument('--n-rounds', type=int, default=5)
    p.add_argument('--anneal-floors', default='0.5,0.3,0.0,0.0,0.0',
                    help='Floor of the candidate grid per round (comma-separated, '
                         'length = n-rounds). Round 1 uses [floor..1.0], later rounds '
                         'open up to [0.0..1.0].')
    p.add_argument('--pair-delta', type=float, default=0.2,
                    help='Joint-filter margin: (attn, ffn) candidates for a layer with '
                         '|c_attn - c_ffn| > pair-delta are skipped.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out-dir', default='path_analysis_results')
    args = p.parse_args()

    CANDIDATES = [round(i * 0.1, 1) for i in range(11)]  # 0.0, 0.1, ..., 1.0
    n_rounds = args.n_rounds
    anneal_floors = ([float(x) for x in args.anneal_floors.split(',')] + [0.0] * n_rounds)[:n_rounds]

    def candidates_for_round(rnd):
        floor = anneal_floors[rnd]
        return [c for c in CANDIDATES if c >= floor]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    pseudo_keys = args.pseudo_paths.split(',')
    att_layers = [int(x) for x in args.attn_layers.split(',')]
    temp = args.entropy_temp
    n_layers = 11  # visual blocks 0..10 (block 11 is reconstructed via MaskCLIP, never weighted)

    print(f'=== path_weight_search_unsup  {args.model} ===')
    print(f'  candidates: {CANDIDATES}')
    print(f'  K={args.n_clusters} clusters, pseudo-GT from CLS-attn L{att_layers}')

    # ── model & data ──────────────────────────────────────────────────────────
    cfg = MODELS[args.model]
    root = IMAGENET_S_ROOTS[args.dataset_size]
    crop, patch = cfg['crop'], cfg['patch']

    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    model.requires_grad_(False)
    visual = model.visual
    visual.attn_type = 'maskedclip'
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])

    wnids, classes_withbg = build_classes(root)
    classes_nobg = classes_withbg[1:]
    imgs = load_data(root, wnids, args.n_images, crop, patch)
    N = len(imgs)
    grid = crop // patch
    N_patch = grid * grid
    n_cls = len(classes_nobg)
    print(f'  {N} images, grid {grid}x{grid}, {n_cls} classes')

    print('  Building text prototypes...')
    with torch.no_grad():
        feats = []
        for cls in classes_nobg:
            toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
            feats.append(F.normalize(model.encode_text(toks).float().mean(0), dim=-1))
    tf_nobg = torch.stack(feats).to(DEVICE)

    # ── CLS -> patch attention hook (used only to pick which K-means cluster is foreground) ──
    cls_attn_store = {li: [] for li in att_layers}

    def make_cls_hook(li):
        def hook(module, inp, output):
            x = inp[0].detach().float()
            L, B, D = x.shape
            nh = module.num_heads
            hd = D // nh
            q, k, _ = F.linear(x, module.in_proj_weight.float(),
                                module.in_proj_bias.float()).chunk(3, dim=-1)
            q = q.contiguous().view(L, B * nh, hd).transpose(0, 1)
            k = k.contiguous().view(L, B * nh, hd).transpose(0, 1)
            attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) * (hd ** -0.5), dim=-1)
            cls_attn_store[li].append(attn.view(B, nh, L, L).mean(1)[:, 0, 1:].cpu())
        return hook

    handles = [visual.transformer.resblocks[li].attn.register_forward_hook(make_cls_hook(li))
               for li in att_layers]

    # ── capture every visual path ONCE ───────────────────────────────────────
    print('  Capturing vision paths...')
    path_keys = vis_keys(len(visual.transformer.resblocks))
    vis_cap = VisCapture()
    visual.weight_policy = vis_cap
    all_patch = {k: [] for k in path_keys}

    with torch.no_grad():
        for b0 in range(0, N, BATCH):
            b1 = min(b0 + BATCH, N)
            bch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
            model.encode_image(bch, external_feats=None, beta=1.2, gamma=3.0)
            for k in path_keys:
                all_patch[k].append(vis_cap.paths[k][1:].float().cpu())
    for h in handles:
        h.remove()

    gpu_paths = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in path_keys}
    _, _, d_int = gpu_paths[path_keys[0]].shape
    base_sum = sum(gpu_paths[k].float() for k in path_keys)

    cls_attn_map = np.stack(
        [torch.cat(cls_attn_store[li], dim=0).numpy() for li in att_layers], axis=0
    ).mean(0)  # (N, N_patch)

    # ── cheap re-embedding: re-run only the last block's attention + projection ──
    last_blk = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    num_heads = attn_layer.num_heads
    mask_eye = torch.full((N_patch, N_patch), float('-inf'), device=DEVICE, dtype=torch.float16)
    mask_eye.fill_diagonal_(0.0)
    aw_const = F.softmax(mask_eye, dim=-1)

    @torch.no_grad()
    def embed_from_cumsum(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_z = torch.zeros((1, N, d_int), dtype=s.dtype, device=DEVICE)
        s_lnd = torch.cat([cls_z, s], dim=0)
        x = last_blk.ln_1(s_lnd)
        _, B, D = x.shape
        hd = D // num_heads
        _, _, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
        v = v.contiguous().view(-1, B * num_heads, hd).transpose(0, 1)
        v_p = v[:, 1:, :]
        aw = aw_const.unsqueeze(0).expand(B * num_heads, -1, -1)
        out = torch.bmm(aw.float(), v_p.float())
        out = out.half().transpose(0, 1).contiguous().view(-1, B, D)
        out = attn_layer.out_proj(out).permute(1, 0, 2)
        out = visual.ln_post(out.float()) @ visual.proj.float()
        return F.normalize(out, dim=-1)  # (N, N_patch, D_emb)

    # ── pseudo-GT: foreground mask (K-means + CLS-attn overlap) + affinity ───
    print('  Computing pseudo-GT (K-means clusters + locality affinity)...')
    with torch.no_grad():
        pseudo_feat = embed_from_cumsum(sum(gpu_paths[k] for k in pseudo_keys)).cpu().float().numpy()

    cluster_labels = []
    for i in range(N):
        km = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
        cluster_labels.append(km.fit_predict(pseudo_feat[i]))
    cluster_torch = [torch.from_numpy(l).to(DEVICE) for l in cluster_labels]

    with torch.no_grad():
        e_ref = embed_from_cumsum(sum(gpu_paths[k] for k in pseudo_keys))
        a_pseudo = torch.bmm(e_ref, e_ref.transpose(1, 2))
        eye_mask = (~torch.eye(N_patch, dtype=torch.bool, device=DEVICE)
                    .unsqueeze(0).expand(N, -1, -1))

    eps = 1e-8

    @torch.no_grad()
    def evaluate(cumsum_fp32):
        e_w = embed_from_cumsum(cumsum_fp32)

        a_w = torch.bmm(e_w, e_w.transpose(1, 2))
        locality = -((a_w - a_pseudo) ** 2)[eye_mask].mean().item()

        clust_scores = []
        for i in range(N):
            logits_all = e_w[i] @ tf_nobg.T * temp
            probs_all = F.softmax(logits_all, dim=-1)

            cl = cluster_torch[i]
            cluster_means = []
            for c in range(args.n_clusters):
                mask_c = (cl == c)
                if mask_c.any():
                    cluster_means.append(probs_all[mask_c].mean(0))
            if cluster_means:
                cm = torch.stack(cluster_means)                        # (k, n_cls)
                marg = cm.mean(0)                                      # (n_cls,)
                div_h = -(marg * (marg + eps).log()).sum().item()      # inter-cluster diversity
                conf_h = -(cm * (cm + eps).log()).sum(1).mean().item() # intra-cluster confidence
                clust_scores.append(div_h - conf_h)

        return {'loc': locality, 'clust': float(np.mean(clust_scores)) if clust_scores else 0.}

    print('\n  Computing baseline...')
    t0 = time.time()
    v_base = evaluate(base_sum)
    t_eval = time.time() - t0
    b_loc, b_clust = v_base['loc'], v_base['clust']
    print(f'  baseline: loc={b_loc:.5f}  clust={b_clust:.5f}')
    n_cand_total = sum(len(candidates_for_round(r)) for r in range(n_rounds))
    print(f'  time/eval={t_eval:.3f}s  est={(n_cand_total * len(path_keys) * 4) * t_eval / 60:.1f}min')
    print(f'  anneal floors: {anneal_floors}  '
          f'-> candidate-set sizes: {[len(candidates_for_round(r)) for r in range(n_rounds)]}')

    def build_cumsum(w_dict):
        cs = base_sum.clone()
        for k in path_keys:
            if abs(w_dict[k] - 1.0) > 1e-9:
                cs -= (1.0 - w_dict[k]) * gpu_paths[k].float()
        return cs

    def rel_scores(v):
        """0 at baseline, positive = better. loc_rel only ever penalises (capped at 0)."""
        clust_rel = (v['clust'] - b_clust) / abs(b_clust)
        loc_rel = min(0.0, (v['loc'] - b_loc) / abs(b_loc))
        return clust_rel, loc_rel

    def score_fn(v):
        clust_rel, loc_rel = rel_scores(v)
        return clust_rel + loc_rel

    # ── single-unit ordering (|gain| on the clust+loc objective) ─────────────
    print('\n  Computing path ordering...')
    w_uni = {k: 1.0 for k in path_keys}
    s_base_ref = score_fn(v_base)
    single_gain = {}
    for k in path_keys:
        best = s_base_ref
        for c in CANDIDATES:
            if abs(c - 1.0) < 1e-9:
                continue
            w_t = dict(w_uni)
            w_t[k] = c
            s = score_fn(evaluate(build_cumsum(w_t)))
            if s > best:
                best = s
        single_gain[k] = best - s_base_ref

    layer_units = ['conv'] + [f'Layer_{i}' for i in range(n_layers)]
    layer_gain = {}
    for unit in layer_units:
        if unit == 'conv':
            layer_gain[unit] = abs(single_gain.get('conv', 0.))
        else:
            layer_gain[unit] = max(abs(single_gain.get(f'{unit}_attn', 0.)),
                                    abs(single_gain.get(f'{unit}_ffn', 0.)))
    order = sorted(layer_units, key=lambda u: -layer_gain[u])
    print(f'  top-5 layers: {order[:5]}')

    # ── greedy joint (attn, ffn) coordinate ascent, per layer, with joint-filter ──
    w = {k: 1.0 for k in path_keys}
    t_start = time.time()
    for rnd in range(n_rounds):
        rnd_cands = candidates_for_round(rnd)
        changed = False
        for unit in order:
            if unit == 'conv':
                eval_cands = sorted(set(rnd_cands + [w[unit]]))
                best_val, best_s = w[unit], -1e9
                for c in eval_cands:
                    w[unit] = c
                    s = score_fn(evaluate(build_cumsum(w)))
                    if s > best_s:
                        best_s, best_val = s, c
                if abs(best_val - w[unit]) > 1e-9:
                    changed = True
                w[unit] = best_val
            else:
                k_a, k_f = f'{unit}_attn', f'{unit}_ffn'
                eval_cands = sorted(set(rnd_cands + [w[k_a], w[k_f]]))
                best_a, best_f, best_s = w[k_a], w[k_f], -1e9
                for c_a in eval_cands:
                    for c_f in eval_cands:
                        if abs(c_a - c_f) > args.pair_delta:
                            continue
                        w[k_a], w[k_f] = c_a, c_f
                        s = score_fn(evaluate(build_cumsum(w)))
                        if s > best_s:
                            best_s, best_a, best_f = s, c_a, c_f
                if abs(best_a - w[k_a]) > 1e-9 or abs(best_f - w[k_f]) > 1e-9:
                    changed = True
                w[k_a], w[k_f] = best_a, best_f

        v = evaluate(build_cumsum(w))
        clust_r, loc_r = rel_scores(v)
        print(f'  R{rnd+1}(floor={anneal_floors[rnd]},n={len(rnd_cands)}): '
              f'score={score_fn(v):+.4f}  clust_rel={clust_r:+.3f}  loc_rel={loc_r:+.3f}  '
              f'({time.time()-t_start:.0f}s) converged={not changed}')
        if not changed and rnd >= 2:
            break

    v_final = evaluate(build_cumsum(w))
    clust_r, loc_r = rel_scores(v_final)
    print(f'\n  FINAL: score={score_fn(v_final):+.4f}  clust_rel={clust_r:+.3f}  loc_rel={loc_r:+.3f}')
    suppressed = {k: v for k, v in w.items() if v < 0.9}
    print(f'  paths suppressed (w<0.9): {len(suppressed)} / {len(path_keys)}')
    for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
        print(f'    {k:16s} w={v:.2f}')

    anneal_str = 'anneal' + '-'.join(str(int(f * 10)) for f in anneal_floors)
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(
        args.out_dir,
        f'path_weight_search_unsup_{args.model}_k{args.n_clusters}'
        f'_L{"".join(args.attn_layers.split(","))}_r{n_rounds}_{anneal_str}_n{N}.json')
    with open(out_json, 'w') as f:
        json.dump({
            'model': args.model, 'n_images': N, 'n_rounds': n_rounds,
            'n_clusters': args.n_clusters, 'attn_layers': att_layers, 'pair_delta': args.pair_delta,
            'baseline': v_base, 'path_keys': path_keys, 'order': order,
            'final': v_final, 'weights': {k: round(float(v), 1) for k, v in w.items()},
        }, f, indent=2)
    print(f'\nSaved -> {out_json}')


if __name__ == '__main__':
    main()
