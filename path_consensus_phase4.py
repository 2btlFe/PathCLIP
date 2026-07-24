#!/usr/bin/env python3
"""
path_consensus_phase4.py

Phase 4 of the consensus-gated hierarchical AR method: recursive clustering.
Phase 1 found only 7/23 paths with cross-(backbone,dataset) consensus over
ALL 4 backbones at once (openai/openclip/metaclip/eva_b) x 2 datasets. The
other 16 (CONTESTED) paths got a per-context residual in Phase 3.

Here we check whether those 16 residuals cluster into groups of backbones
that broadly agree with EACH OTHER even though they didn't agree with the
full set of 4 -- e.g. the standard learned-attention CLIP variants (openai/
openclip/metaclip) vs the architecturally different EVA02 (rotary attn,
SwiGLU FFN). For each candidate clustering of the 8 (backbone,dataset)
contexts, we:
  1. Re-run the Phase-1-style consensus vote (SUPPRESS/KEEP/CONTESTED)
     restricted to each cluster's own contexts and the 16 previously-
     contested paths only.
  2. Count how many of the 16 gain consensus WITHIN the cluster that didn't
     have it globally -- this is the direct evidence for whether recursing
     helps.
  3. If it helps, emit a per-cluster shared sub-vector (mean of the
     consensus values within that cluster) to layer on top of the existing
     global shared core (Phase 2) for members of that cluster specifically.
Everything here operates on the maskedclip-mode Phase 3 numbers already
computed (all 4 backbones, all 8 contexts) -- no new GPU evaluation needed,
this is pure re-aggregation of existing results.

Usage:
  python path_consensus_phase4.py
"""
import argparse
import json
import os

import numpy as np

DATASETS = ['voc21', 'cityscapes']

# Candidate clustering to test: EVA vs the three standard-attention CLIP variants.
CLUSTERS = {
    'standard_clip': ['vitb16', 'vitb16_openclip', 'vitb16_metaclip'],
    'eva': ['eva_b'],
}


def load_residual_weights(out_dir, suffix=''):
    data = {}
    for cluster_models in CLUSTERS.values():
        for m in cluster_models:
            for ds in DATASETS:
                fn = os.path.join(out_dir, f'path_residual_ar{suffix}_{ds}_{m}.json')
                with open(fn) as f:
                    d = json.load(f)
                data[(m, ds)] = d['final_weights']
    return data


def vote_consensus(contexts, data, paths, suppress_thresh=0.7, keep_thresh=1.0, vote_frac=0.75):
    n_ctx = len(contexts)
    vote_needed = int(np.ceil(vote_frac * n_ctx))
    rows = {}
    for k in paths:
        vals = [data[c][k] for c in contexts]
        mean, std = float(np.mean(vals)), float(np.std(vals))
        votes = ['S' if v <= suppress_thresh else ('K' if v >= keep_thresh else '?') for v in vals]
        n_s, n_k = votes.count('S'), votes.count('K')
        if n_s >= vote_needed:
            tag = 'SUPPRESS'
        elif n_k >= vote_needed:
            tag = 'KEEP'
        else:
            tag = 'CONTESTED'
        rows[k] = {'values': vals, 'mean': mean, 'std': std, 'tag': tag}
    return rows


def phase4(out_dir='path_analysis_results', phase1_path='path_analysis_results/path_consensus_phase1.json'):
    with open(phase1_path) as f:
        phase1 = json.load(f)
    contested_paths = phase1['contested']
    print(f'Phase 1 CONTESTED paths carried into Phase 4 ({len(contested_paths)}): {contested_paths}\n')

    data = load_residual_weights(out_dir)

    cluster_results = {}
    for cname, models in CLUSTERS.items():
        contexts = [(m, ds) for m in models for ds in DATASETS]
        # vote_frac lowered for the 2-context EVA cluster (need both to agree, not 75% of 2=1.5->2 anyway)
        rows = vote_consensus(contexts, data, contested_paths, vote_frac=0.75 if len(contexts) >= 4 else 1.0)
        suppress = [k for k, r in rows.items() if r['tag'] == 'SUPPRESS']
        keep = [k for k, r in rows.items() if r['tag'] == 'KEEP']
        contested_still = [k for k, r in rows.items() if r['tag'] == 'CONTESTED']
        cluster_results[cname] = {'contexts': [f'{m}/{ds}' for m, ds in contexts],
                                   'rows': rows, 'suppress': suppress, 'keep': keep,
                                   'contested': contested_still}
        print(f'=== cluster: {cname}  (contexts: {[f"{m}/{ds}" for m,ds in contexts]}) ===')
        print(f'{"path":16s}', *[f'{m[:4]}/{ds[:3]:>3s}' for m, ds in contexts], '   mean   std   tag')
        for k in contested_paths:
            r = rows[k]
            print(f'{k:16s}', *[f'{v:8.2f}' for v in r["values"]], f'{r["mean"]:6.2f} {r["std"]:6.2f}  {r["tag"]}')
        print(f'  newly resolved in this cluster: SUPPRESS={suppress}  KEEP={keep}')
        print(f'  still contested within cluster ({len(contested_still)}): {contested_still}\n')

    # cluster-level shared sub-vector: mean of consensus values within each cluster
    cluster_shared = {}
    for cname, res in cluster_results.items():
        vec = {}
        for k in res['suppress'] + res['keep']:
            vec[k] = round(float(res['rows'][k]['mean']), 2)
        cluster_shared[cname] = vec
        print(f'cluster {cname} shared sub-vector ({len(vec)} paths): {vec}')

    result = {
        '_contested_paths_from_phase1': contested_paths,
        '_clusters': CLUSTERS,
        'cluster_results': {c: {'contexts': r['contexts'],
                                 'rows': {k: v for k, v in r['rows'].items()},
                                 'suppress': r['suppress'], 'keep': r['keep'], 'contested': r['contested']}
                            for c, r in cluster_results.items()},
        'cluster_shared_vectors': cluster_shared,
    }
    out_path = os.path.join(out_dir, 'path_consensus_phase4.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved -> {out_path}')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default='path_analysis_results')
    p.add_argument('--phase1-path', default='path_analysis_results/path_consensus_phase1.json')
    args = p.parse_args()
    phase4(args.out_dir, args.phase1_path)
