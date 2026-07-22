#!/usr/bin/env python3
"""
path_consensus_phase4_voc21only.py

Phase 4, VOC21-only / 3-backbone variant: with only 3 contexts total
(vitb16, vitb16_openclip, vitb16_metaclip x voc21 -- no cityscapes, no EVA,
per the user's request), there's no room for a "6 vs 2" recursive cluster
split like the original Phase 4. Instead this tests the 2-vs-1 split
motivated by the real-ProxyCLIP validation earlier in the conversation
(OpenCLIP consistently responded differently from OpenAI/MetaCLIP):

  cluster A = {vitb16, vitb16_metaclip}   (2 contexts -> need both to agree)
  cluster B = {vitb16_openclip}           (1 context -> its own residual IS
                                            the "cluster vector", trivially)

Operates on the Phase 3 VOC21-only residuals (path_residual_ar_voc21only_3clip_voc21_*.json)
already computed -- pure re-aggregation, no new GPU evaluation.

Usage:
  python path_consensus_phase4_voc21only.py
"""
import json
import os

import numpy as np

DATASET = 'voc21'
RESIDUAL_SUFFIX = '_voc21only_3clip'
CLUSTER_A = ['vitb16', 'vitb16_metaclip']
CLUSTER_B = ['vitb16_openclip']


def load_residuals(out_dir, models):
    data = {}
    for m in models:
        fn = os.path.join(out_dir, f'path_residual_ar{RESIDUAL_SUFFIX}_{DATASET}_{m}.json')
        with open(fn) as f:
            d = json.load(f)
        data[m] = d['final_weights']
    return data


def phase4(out_dir='path_analysis_results',
           phase1_path='path_analysis_results/path_consensus_phase1_voc21only_3clip.json'):
    with open(phase1_path) as f:
        phase1 = json.load(f)
    contested_paths = phase1['contested']
    print(f'Phase 1 (voc21-only, 3clip) CONTESTED paths carried into Phase 4 ({len(contested_paths)}): {contested_paths}\n')

    data = load_residuals(out_dir, CLUSTER_A + CLUSTER_B)

    # --- cluster A: vitb16 + vitb16_metaclip, need BOTH to agree ---
    print(f'=== cluster A: {CLUSTER_A} ===')
    print(f'{"path":16s} {"vitb16":>8s} {"metaclip":>10s}   mean   std   tag')
    a_suppress, a_keep, a_contested = [], [], []
    a_rows = {}
    for k in contested_paths:
        vals = [data[m][k] for m in CLUSTER_A]
        mean, std = float(np.mean(vals)), float(np.std(vals))
        tag = 'SUPPRESS' if all(v <= 0.7 for v in vals) else ('KEEP' if all(v >= 1.0 for v in vals) else 'CONTESTED')
        a_rows[k] = {'values': vals, 'mean': mean, 'std': std, 'tag': tag}
        if tag == 'SUPPRESS':
            a_suppress.append(k)
        elif tag == 'KEEP':
            a_keep.append(k)
        else:
            a_contested.append(k)
        print(f'{k:16s} {vals[0]:8.2f} {vals[1]:10.2f} {mean:6.2f} {std:6.2f}  {tag}')
    print(f'  resolved: SUPPRESS={a_suppress}  KEEP={a_keep}')
    print(f'  still contested ({len(a_contested)}): {a_contested}\n')

    # --- cluster B: openclip alone, its own residual is the "cluster vector" ---
    print(f'=== cluster B: {CLUSTER_B} (single context, own residual used as-is) ===')
    b_vec = {k: data['vitb16_openclip'][k] for k in contested_paths}
    for k in contested_paths:
        print(f'{k:16s} {b_vec[k]:8.2f}')
    print()

    cluster_a_shared = {k: round(a_rows[k]['mean'], 2) for k in a_suppress + a_keep}
    cluster_b_shared = {k: round(v, 2) for k, v in b_vec.items()}
    print(f'cluster A ({"+".join(CLUSTER_A)}) shared sub-vector ({len(cluster_a_shared)} paths): {cluster_a_shared}')
    print(f'cluster B ({CLUSTER_B[0]}) shared sub-vector ({len(cluster_b_shared)} paths): {cluster_b_shared}')

    result = {
        '_contested_paths_from_phase1': contested_paths,
        '_cluster_a_models': CLUSTER_A, '_cluster_b_models': CLUSTER_B,
        'cluster_a_rows': a_rows, 'cluster_a_suppress': a_suppress, 'cluster_a_keep': a_keep,
        'cluster_a_contested': a_contested,
        'cluster_b_own_residual': b_vec,
        'cluster_shared_vectors': {'cluster_a': cluster_a_shared, 'cluster_b': cluster_b_shared},
    }
    out_path = os.path.join(out_dir, 'path_consensus_phase4_voc21only.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved -> {out_path}')
    return result


if __name__ == '__main__':
    phase4()
