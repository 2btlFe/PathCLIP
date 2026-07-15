#!/usr/bin/env python3
"""
text_superclass_analysis.py

Hypothesis: Text FFN paths push class embeddings toward abstract super-class
representations (e.g., bus/car → vehicle), reducing inter-class discriminability.

Classes and super-classes come from ImageNet-S (S50 / S300 / S919): the class
list is derived from the `validation/` directory listing (see
imagenet_s_utils.build_classes), and super-classes are a WordNet-hypernym-
derived coarse grouping (imagenet_s_utils.build_superclasses) standing in for
VOC's hand-curated vehicle/animal/indoor/person hierarchy.

For each text path condition (single, drop, full), we measure:
  1. super_align     – cosine sim between class emb and its super-class emb
  2. intra_super_sim – mean cosine sim between classes sharing the same super-class
  3. inter_super_sim – mean cosine sim between classes from different super-classes
  4. hier_ratio      – intra_super_sim / inter_super_sim  (>1 = hierarchical clustering)
  5. inter_cls_sim   – mean pairwise cosine sim (all classes, already in path_analysis)

If hypothesis holds:
  - FFN single paths → higher super_align & hier_ratio than attn single paths
  - Drop-FFN → lower super_align / hier_ratio than baseline (flatter class space)
  - Drop-attn → similar or unchanged super_align

Usage:
  python text_superclass_analysis.py --model vith14 --dataset-size 50
  python text_superclass_analysis.py --model vitb16 vitl14 vith14
"""

import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import open_clip
from imagenet_s_utils import IMAGENET_S_ROOTS, build_classes, build_superclasses

# ── Model configs ──────────────────────────────────────────────────────────────
MODELS = {
    'vitb16':          dict(model_type='ViT-B-16',          pretrained='openai',            crop=224),
    'vitb16_openclip': dict(model_type='ViT-B-16',          pretrained='laion2b_s34b_b88k', crop=224),
    'vitb16_metaclip': dict(model_type='ViT-B-16-quickgelu',pretrained='metaclip_fullcc',   crop=224),
    'vitl14':          dict(model_type='ViT-L-14',          pretrained='openai',            crop=336),
    'vith14':          dict(model_type='ViT-H-14',          pretrained='laion2b_s32b_b79k', crop=336),
}

DEVICE = 'cuda'
TEMPLATES = ['a photo of a {}.', 'a {}.']


# ── Text encoding helpers ──────────────────────────────────────────────────────
def txt_keys(n_blocks):
    return ['embed'] + [f'Layer_{i}_{t}' for i in range(n_blocks) for t in ('attn', 'ffn')]


@torch.no_grad()
def encode_text_capture(model, tokenizer, classes):
    """Manual forward; returns (feats, paths_dict, eot_idx)."""
    n_cls       = len(classes)
    transformer = model.transformer
    cast_dtype  = transformer.get_cast_dtype()

    toks_list = [tokenizer(TEMPLATES[0].format(cls))[0] for cls in classes]
    tokens    = torch.stack(toks_list).to(DEVICE)
    eot_idx   = tokens.argmax(dim=-1).cpu()

    x = model.token_embedding(tokens).to(cast_dtype)
    x = x + model.positional_embedding.to(cast_dtype)
    x = x.permute(1, 0, 2)                              # NLD → LND

    attn_mask  = model.attn_mask
    paths_dict = {'embed': x.permute(1, 0, 2).detach().cpu()}

    for idx, r in enumerate(transformer.resblocks):
        x_norm    = r.ln_1(x)
        attn_path = r.ls_1(r.attention(q_x=x_norm, attn_mask=attn_mask))
        ffn_path  = r.ls_2(r.mlp(r.ln_2(x + attn_path)))
        paths_dict[f'Layer_{idx}_attn'] = attn_path.permute(1, 0, 2).detach().cpu()
        paths_dict[f'Layer_{idx}_ffn']  = ffn_path.permute(1, 0, 2).detach().cpu()
        x = x + attn_path + ffn_path

    x = x.permute(1, 0, 2)
    x = model.ln_final(x)
    x_pool = x[torch.arange(n_cls), eot_idx.to(DEVICE)]
    if model.text_projection is not None:
        x_pool = x_pool @ model.text_projection
    feats = F.normalize(x_pool.float(), dim=-1).cpu()
    return feats, paths_dict, eot_idx


@torch.no_grad()
def encode_text_ablated(model, tokenizer, weights_dict, classes):
    """Encode all classes with given text_path_weights."""
    model.transformer.text_path_weights = weights_dict
    feats = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    model.transformer.text_path_weights = None
    return torch.stack(feats)  # (N_cls, D) on GPU


@torch.no_grad()
def encode_superclasses(model, tokenizer, super_names):
    """Encode super-class names with full model."""
    feats = []
    for sc in super_names:
        toks = torch.cat([tokenizer(t.format(sc)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    return torch.stack(feats)  # (N_super, D) on GPU


# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(class_feats, super_feats, sc_idx, n_cls):
    """
    class_feats : (N_cls, D) unit-norm on any device
    super_feats : (N_super, D) unit-norm on same device
    sc_idx      : list[int], len N_cls — super-class index per class
    Returns dict of scalar metrics.
    """
    cf = class_feats.cpu().float()
    sf = super_feats.cpu().float()

    # 1. super_align: mean cosine sim between each class and its super-class
    super_align = float(sum(
        (cf[i] @ sf[sc_idx[i]]).item() for i in range(n_cls)
    ) / n_cls)

    # 2. intra_super_sim: mean cosine sim within same super-class (excl. self)
    sim = cf @ cf.T  # (N_cls,N_cls)
    intra_pairs = [(i, j) for i in range(n_cls) for j in range(i+1, n_cls)
                   if sc_idx[i] == sc_idx[j]]
    inter_pairs = [(i, j) for i in range(n_cls) for j in range(i+1, n_cls)
                   if sc_idx[i] != sc_idx[j]]

    intra_sim = float(sum(sim[i,j].item() for i,j in intra_pairs) / len(intra_pairs)) if intra_pairs else 0.0
    inter_sim = float(sum(sim[i,j].item() for i,j in inter_pairs) / len(inter_pairs)) if inter_pairs else 0.0
    hier_ratio = intra_sim / inter_sim if inter_sim > 0 else 0.0

    # 3. overall inter-class cosine sim (mean off-diagonal)
    inter_cls_sim = float((sim.sum() - sim.trace()) / (n_cls * (n_cls - 1)))

    return dict(
        super_align=super_align,
        intra_super_sim=intra_sim,
        inter_super_sim=inter_sim,
        hier_ratio=hier_ratio,
        inter_cls_sim=inter_cls_sim,
    )


# ── Main analysis ──────────────────────────────────────────────────────────────
def analyze(model_key, out_dir='path_analysis_results', dataset_size=50):
    cfg  = MODELS[model_key]
    root = IMAGENET_S_ROOTS[dataset_size]
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  {cfg["pretrained"]}  |  ImageNet-S{dataset_size}')
    print(f'{"="*65}')

    wnids, classes       = build_classes(root)
    sc_labels, super_names = build_superclasses(wnids)
    sc_idx = [super_names.index(sc_labels[i]) for i in range(len(classes))]
    n_cls  = len(classes)
    print(f'  n_classes={n_cls}  n_superclasses={len(super_names)}  ({", ".join(super_names)})')

    print('[1/4] Loading CLIP ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    n_txt = len(model.transformer.resblocks)
    t_keys = txt_keys(n_txt)
    print(f'  n_txt_blocks={n_txt}  txt_paths={len(t_keys)}')

    print('[2/4] Encoding super-class embeddings (full model) ...')
    super_feats_full = encode_superclasses(model, tokenizer, super_names).to(DEVICE)

    print('[3/4] Capturing text path deltas ...')
    full_feats, paths_dict, eot_idx = encode_text_capture(model, tokenizer, classes)

    print('[4/4] Computing metrics per path ...')
    results = {}

    # ── Baseline (full model) ──────────────────────────────────────────────────
    full_feats_gpu = full_feats.to(DEVICE)
    results['_baseline'] = compute_metrics(full_feats_gpu, super_feats_full, sc_idx, n_cls)

    # ── Accumulated: FFN-only vs Attn-only ────────────────────────────────────
    # Sum all FFN paths (+ embed), apply ln_final + proj manually
    # We ablate via weights_dict on the full model
    w_ffn_only  = {k: (0.0 if k.endswith('_attn') else 1.0) for k in t_keys}
    w_attn_only = {k: (0.0 if k.endswith('_ffn')  else 1.0) for k in t_keys}

    for label, w in [('accum_ffn_only', w_ffn_only), ('accum_attn_only', w_attn_only)]:
        tf = encode_text_ablated(model, tokenizer, w, classes)
        # super-class under same ablation
        model.transformer.text_path_weights = w
        sf = encode_superclasses(model, tokenizer, super_names).to(DEVICE)
        model.transformer.text_path_weights = None
        results[label] = compute_metrics(tf, sf, sc_idx, n_cls)

    # ── Per path: single & drop ────────────────────────────────────────────────
    for ti, tk in enumerate(t_keys):
        w_single = {k: 0.0 for k in t_keys}; w_single[tk] = 1.0
        w_drop   = {k: 1.0 for k in t_keys}; w_drop[tk]   = 0.0

        for mode, w in [('single', w_single), ('drop', w_drop)]:
            tf = encode_text_ablated(model, tokenizer, w, classes)
            model.transformer.text_path_weights = w
            sf = encode_superclasses(model, tokenizer, super_names).to(DEVICE)
            model.transformer.text_path_weights = None
            key = f'{tk}_{mode}'
            results[key] = compute_metrics(tf, sf, sc_idx, n_cls)

        if (ti + 1) % 5 == 0 or ti + 1 == len(t_keys):
            print(f'  {ti+1}/{len(t_keys)}  ({tk})')

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'superclass_analysis_{model_key}_s{dataset_size}.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  Saved → {out_path}')

    report(results, model_key, t_keys, n_txt)
    return results


def report(results, model_key, t_keys, n_txt):
    base = results['_baseline']
    W = 90
    print(f'\n{"="*W}')
    print(f'  SUPER-CLASS ANALYSIS  |  {model_key}')
    print(f'  Baseline: super_align={base["super_align"]:.4f}  hier_ratio={base["hier_ratio"]:.4f}'
          f'  intra={base["intra_super_sim"]:.4f}  inter={base["inter_super_sim"]:.4f}'
          f'  ICS={base["inter_cls_sim"]:.4f}')
    print(f'{"="*W}')
    print(f'  accum_ffn_only : super_align={results["accum_ffn_only"]["super_align"]:.4f}'
          f'  hier_ratio={results["accum_ffn_only"]["hier_ratio"]:.4f}'
          f'  ICS={results["accum_ffn_only"]["inter_cls_sim"]:.4f}')
    print(f'  accum_attn_only: super_align={results["accum_attn_only"]["super_align"]:.4f}'
          f'  hier_ratio={results["accum_attn_only"]["hier_ratio"]:.4f}'
          f'  ICS={results["accum_attn_only"]["inter_cls_sim"]:.4f}')
    print(f'{"─"*W}')
    print(f'  {"Key":28s}  {"super_align":>11s}  {"hier_ratio":>10s}  {"intra":>7s}  {"inter":>7s}  {"ICS":>7s}')
    print(f'{"─"*W}')

    def row(k, suffix):
        r = results.get(f'{k}_{suffix}')
        if not r: return
        print(f'  {k+"_"+suffix:28s}  {r["super_align"]:11.4f}  {r["hier_ratio"]:10.4f}'
              f'  {r["intra_super_sim"]:7.4f}  {r["inter_super_sim"]:7.4f}  {r["inter_cls_sim"]:7.4f}')

    for k in t_keys:
        row(k, 'single')
        if k.endswith('_ffn'):
            row(k, 'drop')
            print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', nargs='+', default=['vith14'], choices=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=50,
                        choices=list(IMAGENET_S_ROOTS.keys()),
                        help='ImageNet-S variant: 50 / 300 / 919.')
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()

    for m in args.model:
        analyze(m, args.out_dir, args.dataset_size)
