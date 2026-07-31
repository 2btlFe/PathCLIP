#!/usr/bin/env python3
"""
path_weight_search_unsup_text.py

Ground-truth-free (unsupervised) greedy search for the per-path TEXT
ensemble weights consumed by `eval.py --text-custom-weights '{...}'`.

Vision side is completely fixed: a MaskCLIP-style patch embedding is
computed ONCE before the search (from the baseline, uniform-weight visual
encoder) and never recomputed -- it is the anchor every text candidate is
scored against. For --score-mode cluster_mi, K-means is run directly on
that same fixed anchor (all patches, no foreground masking) to get K
clusters per image, reused for every candidate.

Text side uses capture-once-recombine: a single forward pass captures every
text path's raw (unscaled) delta ('embed' + 12 layers x {attn, ffn}); every
candidate weight vector after that is just a weighted sum of those already-
computed deltas + one ln_final + one projection -- no repeated attention/mlp
forward passes.

--score-mode:
  cluster_mi (default): cluster-level IM, div_H(cluster marginals) -
    mean_c[H(cluster_c)] -- same objective as path_weight_search_unsup.py's
    cluster_IM, no locality term (--min-weight bounds how far a weight can
    drop instead of a locality penalty).
  patch_mi: image-level IM over ALL patches, no clustering --
    H(mean patch distribution) - mean_patch[H(patch distribution)].

Search: greedy cyclic coordinate ascent over 13 units ('embed' + 12 (attn,
ffn) layer pairs of the text transformer). Each layer's (attn, ffn) pair is
searched jointly over the FULL 2D candidate grid in [min_weight, 1.0] (no
coupling constraint by default; --joint-filter-delta can restrict it).
Units are visited in order of |single-unit gain| (largest first). The
candidate grid is fixed at [min_weight, 1.0] for every round (no annealing).

Usage:
  python path_weight_search_unsup_text.py --model vitb16 --n-images 150 --min-weight 0.5
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

import open_clip
from open_clip.transformer import text_global_pool
from path_weight_search import MODELS, TEMPLATES, BATCH, DEVICE, vis_keys, VisCapture
from path_weight_search_unsup import IMAGENET_S_ROOTS, build_classes, load_data


def text_keys(n_text_layers):
    return ['embed'] + [f'Layer_{i}_{t}' for i in range(n_text_layers) for t in ('attn', 'ffn')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='vitb16',
                    choices=['vitb16', 'vitb16_metaclip'])
    p.add_argument('--anchor', default='maskclip', choices=['maskclip'],
                    help='Vision anchor type. Only maskclip is implemented.')
    p.add_argument('--dataset-size', type=int, default=300, choices=[50, 300, 919])
    p.add_argument('--n-images', type=int, default=150)
    p.add_argument('--n-clusters', type=int, default=5,
                    help='K-means is run directly on the fixed vision anchor (all patches, no '
                         'foreground masking) -- K clusters per image, reused for every candidate.')
    p.add_argument('--temp', '--entropy-temp', dest='entropy_temp', type=float, default=15.0)
    p.add_argument('--n-rounds', type=int, default=5)
    p.add_argument('--min-weight', type=float, default=0.5,
                    help='Floor of the candidate grid. Ignored if --candidates is given.')
    p.add_argument('--grid-step', type=float, default=0.1)
    p.add_argument('--candidates', default=None,
                    help='Explicit comma-separated candidate list, e.g. "0.5,0.6,0.7,0.8,0.9,1.0". '
                         'Overrides --min-weight/--grid-step.')
    p.add_argument('--anneal-floors', default=None,
                    help='Comma-separated per-round floor (length = n-rounds), e.g. "0.7,0.5,0.0,0.0,0.0". '
                         'Round r only uses candidates >= floor[r] (intersected with --candidates/--min-weight, '
                         'so a floor below that has no further effect). Default: no annealing, every round '
                         'uses the full candidate set.')
    p.add_argument('--joint-filter-delta', type=float, default=None,
                    help='If set, (attn, ffn) candidates for a layer with |c_attn - c_ffn| > delta '
                         'are skipped. Default None: always evaluate the full 2D grid.')
    p.add_argument('--score-mode', default='cluster_mi', choices=['patch_mi', 'cluster_mi'],
                    help='cluster_mi: cluster-level IM (K-means clusters as units, div_H - conf_H). '
                         'patch_mi: patch-level IM over ALL patches, no clustering (div_H - mean patch H).')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out-dir', default='path_analysis_results')
    args = p.parse_args()

    if args.candidates:
        candidates = [float(x) for x in args.candidates.split(',')]
    else:
        n_steps = int(round((1.0 - args.min_weight) / args.grid_step))
        candidates = [round(args.min_weight + i * (1.0 - args.min_weight) / n_steps, 4) for i in range(n_steps + 1)]

    if args.anneal_floors:
        anneal_floors = ([float(x) for x in args.anneal_floors.split(',')] + [0.0] * args.n_rounds)[:args.n_rounds]
    else:
        anneal_floors = [min(candidates)] * args.n_rounds

    def candidates_for_round(rnd):
        floor = anneal_floors[rnd]
        return [c for c in candidates if c >= floor]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    temp = args.entropy_temp

    print(f'=== path_weight_search_unsup_text  {args.model} ===')
    print(f'  candidates: {candidates}')
    print(f'  anneal floors: {anneal_floors} -> per-round sizes: '
          f'{[len(candidates_for_round(r)) for r in range(args.n_rounds)]}')
    print(f'  K={args.n_clusters} clusters on the vision anchor (all patches)')
    print(f'  objective: {args.score_mode}  (joint_filter_delta={args.joint_filter_delta})')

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
    n_text_layers = len(model.transformer.resblocks)
    text_path_keys = text_keys(n_text_layers)
    print(f'  text transformer: {n_text_layers} layers -> {len(text_path_keys)} path units'
          f' (embed + {n_text_layers} attn/ffn pairs)')

    wnids, classes_withbg = build_classes(root)
    classes_nobg = classes_withbg[1:]
    imgs = load_data(root, wnids, args.n_images, crop, patch)
    N = len(imgs)
    grid = crop // patch
    N_patch = grid * grid
    n_cls = len(classes_nobg)
    print(f'  {N} images, grid {grid}x{grid}, {n_cls} classes')

    # ── capture baseline (uniform) visual paths ONCE -- the visual side never changes here ──
    print('  Capturing baseline visual paths...')
    vis_path_keys = vis_keys(len(visual.transformer.resblocks))
    vis_cap = VisCapture()
    visual.weight_policy = vis_cap
    all_patch = {k: [] for k in vis_path_keys}
    with torch.no_grad():
        for b0 in range(0, N, BATCH):
            b1 = min(b0 + BATCH, N)
            bch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
            model.encode_image(bch, external_feats=None, beta=1.2, gamma=3.0)
            for k in vis_path_keys:
                all_patch[k].append(vis_cap.paths[k][1:].float().cpu())

    gpu_paths = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in vis_path_keys}
    _, _, d_int = gpu_paths[vis_path_keys[0]].shape
    base_sum = sum(gpu_paths[k].float() for k in vis_path_keys)

    # ── cheap re-embedding: last block's attention + projection (visual side, fixed) ──
    last_blk = visual.transformer.resblocks[-1]
    attn_layer = last_blk.attn
    num_heads = attn_layer.num_heads
    mask_eye = torch.full((N_patch, N_patch), float('-inf'), device=DEVICE, dtype=torch.float16)
    mask_eye.fill_diagonal_(0.0)
    aw_const = F.softmax(mask_eye, dim=-1)

    @torch.no_grad()
    def visual_embed(cumsum_fp32):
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

    print('  Computing baseline visual embedding (the anchor) + K-means clusters on it...')
    with torch.no_grad():
        e_base = visual_embed(base_sum)                                   # fixed for the whole search
        anchor_np = e_base.cpu().float().numpy()

    cluster_labels = []
    for i in range(N):
        km = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
        cluster_labels.append(km.fit_predict(anchor_np[i]))
    cluster_torch = [torch.from_numpy(l).to(DEVICE) for l in cluster_labels]

    # ── capture-once-recombine text paths ─────────────────────────────────────
    # Token ids don't depend on the weights, so tokenize once, run ONE forward
    # to capture every path's raw (unscaled) delta, and reuse those deltas for
    # every candidate afterwards -- a candidate is then just a weighted sum +
    # one ln_final + one projection, no attention/mlp recomputation at all.
    eps = 1e-8
    n_tmpl = len(TEMPLATES)
    _all_toks = torch.cat([tokenizer(t.format(cls)) for cls in classes_nobg for t in TEMPLATES]).to(DEVICE)

    @torch.no_grad()
    def capture_text_paths(toks):
        transformer = model.transformer
        cast_dtype = transformer.get_cast_dtype()
        x = model.token_embedding(toks).to(cast_dtype)
        x = x + model.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # LND
        attn_mask = model.attn_mask
        paths = {'embed': x.clone()}
        for idx, r in enumerate(transformer.resblocks):
            x_norm = r.ln_1(x)
            attn_path = r.ls_1(r.attention(q_x=x_norm, attn_mask=attn_mask))
            ffn_path = r.ls_2(r.mlp(r.ln_2(x + attn_path)))
            paths[f'Layer_{idx}_attn'] = attn_path
            paths[f'Layer_{idx}_ffn'] = ffn_path
            x = x + attn_path + ffn_path
        return paths

    print('  Capturing baseline text paths (one forward, all classes)...')
    text_paths = capture_text_paths(_all_toks)

    @torch.no_grad()
    def recombine_text(w_text):
        result = None
        for k, v in text_paths.items():
            wk = w_text.get(k, 1.0) if w_text is not None else 1.0
            contrib = v * wk if wk != 1.0 else v
            result = contrib if result is None else result + contrib
        x = result.permute(1, 0, 2)  # NLD
        x = model.ln_final(x)
        pooled, _ = text_global_pool(x, _all_toks, model.text_pool_type)
        if model.text_projection is not None:
            if isinstance(model.text_projection, torch.nn.Linear):
                pooled = model.text_projection(pooled)
            else:
                pooled = pooled @ model.text_projection
        f = pooled.float().view(n_cls, n_tmpl, -1).mean(1)  # (n_cls, D)
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def evaluate(w_text):
        tf_nobg = recombine_text(w_text)
        if args.score_mode == 'cluster_mi':
            clust_scores = []
            for i in range(N):
                logits_all = e_base[i] @ tf_nobg.T * temp
                probs_all = F.softmax(logits_all, dim=-1)
                cl = cluster_torch[i]
                cluster_means = []
                for c in range(args.n_clusters):
                    mask_c = (cl == c)
                    if mask_c.any():
                        cluster_means.append(probs_all[mask_c].mean(0))
                if cluster_means:
                    cm = torch.stack(cluster_means)
                    marg = cm.mean(0)
                    div_h = -(marg * (marg + eps).log()).sum().item()
                    conf_h = -(cm * (cm + eps).log()).sum(1).mean().item()
                    clust_scores.append(div_h - conf_h)
            return float(np.mean(clust_scores)) if clust_scores else 0.
        else:  # patch_mi: image-level IM over ALL patches, no clustering
            mi_scores = []
            for i in range(N):
                logits_all = e_base[i] @ tf_nobg.T * temp
                probs_all = F.softmax(logits_all, dim=-1)
                mean_p = probs_all.mean(0)
                div_h = -(mean_p * (mean_p + eps).log()).sum().item()
                cond_h = -(probs_all * (probs_all + eps).log()).sum(1).mean().item()
                mi_scores.append(div_h - cond_h)
            return float(np.mean(mi_scores)) if mi_scores else 0.

    print('\n  Computing baseline (text weights = uniform)...')
    t0 = time.time()
    b_clust = evaluate(None)
    t_eval = time.time() - t0
    print(f'  baseline: clust={b_clust:.5f}')
    n_cand = len(candidates)
    print(f'  time/eval={t_eval:.3f}s  est={(n_cand * len(text_path_keys) * args.n_rounds) * t_eval / 60:.1f}min')

    def score(clust):
        return (clust - b_clust) / abs(b_clust)

    # ── single-unit ordering ─────────────────────────────────────────────────
    print('\n  Computing text-path ordering...')
    w_uni = {k: 1.0 for k in text_path_keys}
    s_base = 0.0
    single_gain = {}
    for k in text_path_keys:
        best = s_base
        for c in candidates:
            if abs(c - 1.0) < 1e-9:
                continue
            w_t = dict(w_uni)
            w_t[k] = c
            s = score(evaluate(w_t))
            if s > best:
                best = s
        single_gain[k] = best - s_base

    n_layers = n_text_layers
    layer_units = ['embed'] + [f'Layer_{i}' for i in range(n_layers)]
    layer_gain = {}
    for unit in layer_units:
        if unit == 'embed':
            layer_gain[unit] = abs(single_gain.get('embed', 0.))
        else:
            layer_gain[unit] = max(abs(single_gain.get(f'{unit}_attn', 0.)),
                                    abs(single_gain.get(f'{unit}_ffn', 0.)))
    order = sorted(layer_units, key=lambda u: -layer_gain[u])
    print(f'  top-5 text units: {order[:5]}')

    # ── greedy joint (attn, ffn) coordinate ascent per text layer ────────────
    w = {k: 1.0 for k in text_path_keys}
    t_start = time.time()
    for rnd in range(args.n_rounds):
        rnd_cands = candidates_for_round(rnd)
        changed = False
        for unit in order:
            if unit == 'embed':
                eval_cands = sorted(set(rnd_cands + [w[unit]]))
                best_val, best_s = w[unit], -1e9
                for c in eval_cands:
                    w[unit] = c
                    s = score(evaluate(w))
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
                        if args.joint_filter_delta is not None and abs(c_a - c_f) > args.joint_filter_delta:
                            continue
                        w[k_a], w[k_f] = c_a, c_f
                        s = score(evaluate(w))
                        if s > best_s:
                            best_s, best_a, best_f = s, c_a, c_f
                if abs(best_a - w[k_a]) > 1e-9 or abs(best_f - w[k_f]) > 1e-9:
                    changed = True
                w[k_a], w[k_f] = best_a, best_f

        v = evaluate(w)
        s = score(v)
        print(f'  R{rnd+1}(floor={anneal_floors[rnd]},n={len(rnd_cands)}): score={s:+.4f}  clust={v:.5f}  '
              f'({time.time()-t_start:.0f}s) converged={not changed}')
        if not changed and rnd >= 2 and rnd_cands == candidates_for_round(args.n_rounds - 1):
            break

    v_final = evaluate(w)
    print(f'\n  FINAL: score={score(v_final):+.4f}  clust={v_final:.5f}  (baseline {b_clust:.5f})')
    suppressed = {k: v for k, v in w.items() if v < 0.9}
    print(f'  paths suppressed (w<0.9): {len(suppressed)} / {len(text_path_keys)}')
    for k, v in sorted(suppressed.items(), key=lambda x: x[1]):
        print(f'    {k:16s} w={v:.2f}')

    anneal_str = 'anneal' + '-'.join(str(int(f * 10)) for f in anneal_floors)
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(
        args.out_dir,
        f'path_weight_search_unsup_text_{args.model}_k{args.n_clusters}'
        f'_r{args.n_rounds}_{anneal_str}_n{N}.json')
    with open(out_json, 'w') as f:
        json.dump({
            'model': args.model, 'n_images': N, 'n_rounds': args.n_rounds,
            'n_clusters': args.n_clusters, 'score_mode': args.score_mode,
            'candidates': candidates, 'anneal_floors': anneal_floors,
            'joint_filter_delta': args.joint_filter_delta, 'seed': args.seed,
            'baseline_clust': b_clust, 'text_path_keys': text_path_keys, 'order': order,
            'final_clust': v_final, 'weights': {k: round(float(v), 2) for k, v in w.items()},
        }, f, indent=2)
    print(f'\nSaved -> {out_json}')


if __name__ == '__main__':
    main()
