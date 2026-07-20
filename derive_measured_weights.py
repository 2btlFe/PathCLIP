#!/usr/bin/env python3
"""
derive_measured_weights.py

Builds a per-path visual weight array directly from measured statistics
(drop-path Locality AP delta, drop-path Text-Align delta, L1 norm) instead of
a hand-tuned formula/sweep. Works for any backbone with path_analysis_*.json
and path_interactions_*.json already computed (all 7 backbones qualify,
including ViT-L/H and EVA-CLIP-L where a full slope/window sweep would be
too expensive to hand-tune).

Formula, per path k:
  drop_loc[k]  = baseline_locality_ap   - locality_ap when path k is removed
  drop_txt[k]  = text_align_drop_delta[k]  (already baseline - drop, from path_analysis.py)
  z_loc, z_txt = z-scored drop_loc / drop_txt across all paths of this model
  combined[k]  = ALPHA * z_loc[k] + (1 - ALPHA) * z_txt[k]
  importance_w[k] = softmax(combined / TEMP) * n_paths      (mean 1, no path ever hits 0)
  norm_factor[k]  = (median(l1_norm) / l1_norm[k]) ** BETA  (down-weight naturally
                                                              large-norm paths, up-weight
                                                              naturally small-norm ones)
  weight[k] = importance_w[k] * norm_factor[k]

Usage:
  python derive_measured_weights.py --model vitb16_metaclip
  python derive_measured_weights.py --model eva_b
"""
import os
import json
import argparse
import numpy as np

RESDIR = 'path_analysis_results'


def zscore(x):
    x = np.array(x, dtype=float)
    std = x.std()
    return (x - x.mean()) / std if std > 1e-12 else np.zeros_like(x)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def derive(model_key, alpha=0.5, temp=2.0, beta=0.5, size=300):
    inter = json.load(open(os.path.join(RESDIR, f'path_interactions_{model_key}_s{size}_nobg.json')))
    single = json.load(open(os.path.join(RESDIR, f'path_analysis_{model_key}_s{size}_nobg.json')))['visual']

    path_keys = inter['path_keys']
    base_loc = inter['_baseline_locality_ap']
    drop_loc_map = inter['drop_path_locality']

    drop_loc = [base_loc - drop_loc_map[k] for k in path_keys]
    drop_txt = [single[k]['text_align_drop_delta'] for k in path_keys]
    l1_norm = [single[k]['l1_norm'] for k in path_keys]

    z_loc = zscore(drop_loc)
    z_txt = zscore(drop_txt)
    combined = alpha * z_loc + (1 - alpha) * z_txt

    importance_w = softmax(combined / temp) * len(path_keys)

    median_norm = np.median(l1_norm)
    norm_factor = np.array([(median_norm / n) ** beta if n > 1e-9 else 1.0 for n in l1_norm])

    weight = importance_w * norm_factor

    return path_keys, weight, {
        'drop_loc': drop_loc, 'drop_txt': drop_txt, 'l1_norm': l1_norm,
        'importance_w': importance_w.tolist(), 'norm_factor': norm_factor.tolist(),
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--alpha', type=float, default=0.5, help='weight on locality vs text-align importance (0=text-align only, 1=locality only)')
    p.add_argument('--temp', type=float, default=2.0, help='softmax temperature; higher = flatter/safer, lower = more aggressive')
    p.add_argument('--beta', type=float, default=0.5, help='norm-correction strength; 0=off, 1=full inverse-proportional')
    p.add_argument('--dataset-size', type=int, default=300)
    args = p.parse_args()

    path_keys, weight, debug = derive(args.model, args.alpha, args.temp, args.beta, args.dataset_size)

    print(f'{"path":16s} {"drop_loc":>10s} {"drop_txt":>10s} {"l1_norm":>10s} {"imp_w":>8s} {"norm_f":>8s} {"FINAL":>8s}')
    for i, k in enumerate(path_keys):
        print(f'{k:16s} {debug["drop_loc"][i]:>+10.4f} {debug["drop_txt"][i]:>+10.4f} '
              f'{debug["l1_norm"][i]:>10.4f} {debug["importance_w"][i]:>8.3f} {debug["norm_factor"][i]:>8.3f} {weight[i]:>8.3f}')

    print()
    print(f'weight range: min={weight.min():.4f}  max={weight.max():.4f}  mean={weight.mean():.4f}')
    print()
    print('--visual-custom-weights value:')
    print(json.dumps([round(w, 4) for w in weight.tolist()]))
