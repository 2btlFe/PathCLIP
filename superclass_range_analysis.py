#!/usr/bin/env python3
"""
Compute accumulated super-class metrics for early / mid / late layer ranges.
For each model, split n_blocks into thirds and run:
  - FFN_early, FFN_mid, FFN_late  (embed + that range of FFN, attn=0)
  - Attn_early, Attn_mid, Attn_late (embed + that range of Attn, ffn=0)
Compare against baseline and full accum_FFN / accum_Attn.

Classes and super-classes come from ImageNet-S (S50 / S300 / S919) — see
imagenet_s_utils.py for the class-list / WordNet-superclass derivation shared
with path_analysis.py and text_superclass_analysis.py.
"""

import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import open_clip
from imagenet_s_utils import IMAGENET_S_ROOTS, build_classes, build_superclasses

MODELS = {
    'vitb16':          dict(model_type='ViT-B-16',          pretrained='openai',            crop=224),
    'vitb16_openclip': dict(model_type='ViT-B-16',          pretrained='laion2b_s34b_b88k', crop=224),
    'vitb16_metaclip': dict(model_type='ViT-B-16-quickgelu',pretrained='metaclip_fullcc',   crop=224),
    'vitl14':          dict(model_type='ViT-L-14',          pretrained='openai',            crop=336),
    'vith14':          dict(model_type='ViT-H-14',          pretrained='laion2b_s32b_b79k', crop=336),
}

DEVICE = 'cuda'
TEMPLATES = ['a photo of a {}.', 'a {}.']


def txt_keys(n_blocks):
    return ['embed'] + [f'Layer_{i}_{t}' for i in range(n_blocks) for t in ('attn','ffn')]


@torch.no_grad()
def encode_text_ablated(model, tokenizer, weights_dict, classes):
    model.transformer.text_path_weights = weights_dict
    feats = []
    for cls in classes:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    model.transformer.text_path_weights = None
    return torch.stack(feats)


@torch.no_grad()
def encode_superclasses_ablated(model, tokenizer, weights_dict, super_names):
    model.transformer.text_path_weights = weights_dict
    feats = []
    for sc in super_names:
        toks = torch.cat([tokenizer(t.format(sc)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        feats.append(F.normalize(f.mean(0), dim=-1))
    model.transformer.text_path_weights = None
    return torch.stack(feats)


def compute_metrics(class_feats, super_feats, sc_idx, n_cls):
    cf = class_feats.cpu().float()
    sf = super_feats.cpu().float()

    super_align = float(sum((cf[i] @ sf[sc_idx[i]]).item() for i in range(n_cls)) / n_cls)
    sim = cf @ cf.T
    intra_pairs = [(i,j) for i in range(n_cls) for j in range(i+1,n_cls) if sc_idx[i]==sc_idx[j]]
    inter_pairs = [(i,j) for i in range(n_cls) for j in range(i+1,n_cls) if sc_idx[i]!=sc_idx[j]]
    intra_sim = float(sum(sim[i,j].item() for i,j in intra_pairs) / len(intra_pairs)) if intra_pairs else 0.0
    inter_sim = float(sum(sim[i,j].item() for i,j in inter_pairs) / len(inter_pairs)) if inter_pairs else 0.0
    hier_ratio = intra_sim / inter_sim if inter_sim > 0 else 0.0
    ics = float((sim.sum() - sim.trace()) / (n_cls*(n_cls-1)))
    return dict(super_align=super_align, intra_super_sim=intra_sim,
                inter_super_sim=inter_sim, hier_ratio=hier_ratio, inter_cls_sim=ics)


def analyze_ranges(model_key, out_dir='path_analysis_results', dataset_size=50):
    cfg  = MODELS[model_key]
    root = IMAGENET_S_ROOTS[dataset_size]
    print(f'\n{"="*60}  {model_key}  |  ImageNet-S{dataset_size}')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])

    wnids, classes         = build_classes(root)
    sc_labels, super_names = build_superclasses(wnids)
    sc_idx = [super_names.index(sc_labels[i]) for i in range(len(classes))]
    n_cls  = len(classes)
    print(f'  n_classes={n_cls}  n_superclasses={len(super_names)}  ({", ".join(super_names)})')

    n = len(model.transformer.resblocks)
    t_keys = txt_keys(n)

    # Split into thirds
    e_end = n // 3          # early: [0, e_end)
    m_end = 2 * n // 3     # mid:   [e_end, m_end)
                             # late:  [m_end, n)
    ranges = {
        'early': range(0, e_end),
        'mid':   range(e_end, m_end),
        'late':  range(m_end, n),
    }
    print(f'  n_blocks={n}  early=0-{e_end-1}  mid={e_end}-{m_end-1}  late={m_end}-{n-1}')

    results = {}

    # Baseline (no ablation = all weights default 1)
    tf = encode_text_ablated(model, tokenizer, {}, classes)
    sf = encode_superclasses_ablated(model, tokenizer, {}, super_names)
    results['baseline'] = compute_metrics(tf, sf, sc_idx, n_cls)

    # Full accumulated FFN / Attn
    w_ffn  = {k: (0.0 if k.endswith('_attn') else 1.0) for k in t_keys}
    w_attn = {k: (0.0 if k.endswith('_ffn')  else 1.0) for k in t_keys}
    for label, w in [('full_FFN', w_ffn), ('full_Attn', w_attn)]:
        tf = encode_text_ablated(model, tokenizer, w, classes)
        sf = encode_superclasses_ablated(model, tokenizer, w, super_names)
        results[label] = compute_metrics(tf, sf, sc_idx, n_cls)

    # Range-specific accumulated FFN / Attn
    for rname, rng in ranges.items():
        # FFN for this range only (embed on, target range FFN on, everything else off)
        w = {k: 0.0 for k in t_keys}
        w['embed'] = 1.0
        for i in rng:
            w[f'Layer_{i}_ffn'] = 1.0
        tf = encode_text_ablated(model, tokenizer, w, classes)
        sf = encode_superclasses_ablated(model, tokenizer, w, super_names)
        results[f'FFN_{rname}'] = compute_metrics(tf, sf, sc_idx, n_cls)
        print(f'  FFN_{rname} done')

        # Attn for this range only
        w = {k: 0.0 for k in t_keys}
        w['embed'] = 1.0
        for i in rng:
            w[f'Layer_{i}_attn'] = 1.0
        tf = encode_text_ablated(model, tokenizer, w, classes)
        sf = encode_superclasses_ablated(model, tokenizer, w, super_names)
        results[f'Attn_{rname}'] = compute_metrics(tf, sf, sc_idx, n_cls)
        print(f'  Attn_{rname} done')

    out_path = f'{out_dir}/superclass_rangeanalysis_{model_key}_s{dataset_size}.json'
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'  → saved {out_path}')
    return results, n, e_end, m_end


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', nargs='+', default=list(MODELS.keys()))
    parser.add_argument('--dataset-size', type=int, default=50,
                        choices=list(IMAGENET_S_ROOTS.keys()),
                        help='ImageNet-S variant: 50 / 300 / 919.')
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()
    for m in args.model:
        analyze_ranges(m, args.out_dir, args.dataset_size)
