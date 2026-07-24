#!/usr/bin/env python3
"""
path_shared_core_ar.py

Phase 2 of the consensus-gated hierarchical AR method: given the CONSENSUS
paths identified by path_consensus_phase1.py (paths where a strong majority
of (backbone, dataset) contexts already agree on suppress vs keep), run ONE
joint greedy coordinate-ascent search across ALL 8 contexts simultaneously to
find a single SHARED weight sub-vector for just those paths.

Unlike naive averaging of each backbone's own independently-chosen value
(shown in conversation to cost EVA ~1-3.6 mIoU on a single contested path),
this only ever optimizes paths the contexts already broadly agree on, using
a CROSS-CONTEXT NORMALIZED objective so backbones/datasets with different
baseline mIoU scales contribute fairly:

  objective(candidate_state) = mean_b [ (S_b(candidate_state) - S_b(baseline_b)) / S_b(baseline_b) ]

All non-consensus (CONTESTED) paths stay fixed at 1.0 throughout -- they are
Phase 3's job (per-backbone/per-cluster residual search on top of this
shared core, not implemented in this script).

This script is a lightweight ORCHESTRATOR (no torch import, no GPU) that
drives two persistent worker processes over a file-based protocol:
  - clip_worker_phase2.py  (sibling PathCLIP repo: vitb16 / openclip / metaclip)
  - eva_worker_phase2.py   (PathCLIP_EVA_CLIP repo: eva_b)
Both must already be running and have written their *_worker.ready sentinel
into --comm-dir before this script is started.

Usage:
  python path_shared_core_ar.py --comm-dir /path/to/comm --n-rounds 3
"""
import argparse
import json
import os
import time

CANDIDATES = [round(0.1 * i, 1) for i in range(11)]


def wait_ready(comm_dir, prefixes, timeout=120):
    for prefix in prefixes:
        p = os.path.join(comm_dir, f'{prefix}_worker.ready')
        t0 = time.time()
        while not os.path.exists(p):
            if time.time() - t0 > timeout:
                raise TimeoutError(f'{prefix}_worker.ready not found in {comm_dir} after {timeout}s')
            time.sleep(0.2)


class Contexts:
    """Drives the active worker(s) as a single logical evaluate(weights) -> {context: mIoU}."""
    def __init__(self, comm_dir, prefixes=('clip', 'eva')):
        self.comm_dir = comm_dir
        self.step = 0
        self.prefixes = prefixes

    def _write_atomic(self, path, obj):
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(obj, f)
        os.rename(tmp, path)

    def eval_all(self, weights):
        i = self.step
        self.step += 1
        for prefix in self.prefixes:
            self._write_atomic(os.path.join(self.comm_dir, f'{prefix}_query_{i}.json'),
                                {'cmd': 'eval', 'weights': weights})
        result = {}
        for prefix in self.prefixes:
            rpath = os.path.join(self.comm_dir, f'{prefix}_result_{i}.json')
            while not os.path.exists(rpath):
                time.sleep(0.02)
            with open(rpath) as f:
                result.update(json.load(f))
            os.remove(rpath)
        return result

    def stop(self):
        i = self.step
        for prefix in self.prefixes:
            self._write_atomic(os.path.join(self.comm_dir, f'{prefix}_query_{i}.json'), {'cmd': 'stop'})


def normalized_gain(result, baseline):
    return sum((result[k] - baseline[k]) / baseline[k] for k in baseline) / len(baseline)


def run(comm_dir, phase1_path, n_rounds=3, out_path='path_analysis_results/path_shared_core_phase2.json',
        prefixes=('clip', 'eva')):
    wait_ready(comm_dir, prefixes)
    ctx = Contexts(comm_dir, prefixes)

    with open(phase1_path) as f:
        phase1 = json.load(f)
    consensus_paths = phase1['consensus_suppress'] + phase1['consensus_keep']
    print(f'consensus paths ({len(consensus_paths)}): {consensus_paths}')

    baseline = ctx.eval_all({})
    print('baseline (all paths=1.0) per context:')
    for k, v in baseline.items():
        print(f'  {k:24s} mIoU={v:.3f}')

    # --- ordering: |best joint normalized gain achievable alone| ---
    single_gain = {}
    single_best = {}
    for p in consensus_paths:
        best_val, best_score = 1.0, 0.0
        for c in CANDIDATES:
            res = ctx.eval_all({p: c})
            g = normalized_gain(res, baseline)
            if abs(g) > abs(best_score):
                best_score, best_val = g, c
        single_gain[p] = best_score
        single_best[p] = best_val
        print(f'  scan {p:16s} best_alone={best_val:.2f}  norm_gain={best_score:+.4f}')

    order = sorted(consensus_paths, key=lambda k: -abs(single_gain[k]))
    print(f'order: {order}')

    # --- joint greedy coordinate ascent ---
    w = {p: 1.0 for p in consensus_paths}
    history = []
    for rnd in range(n_rounds):
        changed = False
        for p in order:
            best_val, best_score = w[p], None
            for c in CANDIDATES:
                trial = dict(w); trial[p] = c
                res = ctx.eval_all(trial)
                g = normalized_gain(res, baseline)
                if best_score is None or g > best_score:
                    best_score, best_val = g, c
            if abs(best_val - w[p]) > 1e-9:
                changed = True
            w[p] = best_val
        res = ctx.eval_all(w)
        g = normalized_gain(res, baseline)
        print(f'round {rnd+1}: shared_w={w}  norm_gain={g:+.4f}  changed={changed}')
        history.append({'round': rnd + 1, 'weights': dict(w), 'norm_gain': g, 'per_context': res})
        if not changed:
            break

    final_res = ctx.eval_all(w)
    print('\nFINAL shared core:')
    for p in consensus_paths:
        print(f'  {p:16s} w={w[p]:.2f}')
    print('\nper-context mIoU: shared-core-only vs full baseline vs that context\'s own full-23-path AR:')
    for k in baseline:
        print(f'  {k:24s} baseline={baseline[k]:.3f}  shared_core={final_res[k]:.3f}'
              f'  (delta {final_res[k]-baseline[k]:+.3f})')

    result = {
        '_consensus_paths': consensus_paths, '_n_rounds': n_rounds, '_candidates': CANDIDATES,
        'baseline': baseline, 'single_gain': single_gain, 'single_best': single_best, 'order': order,
        'history': history, 'final_weights': w, 'final_per_context': final_res,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved -> {out_path}')

    ctx.stop()
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--comm-dir', required=True)
    p.add_argument('--phase1-path', default='path_analysis_results/path_consensus_phase1.json')
    p.add_argument('--n-rounds', type=int, default=3)
    p.add_argument('--out-path', default='path_analysis_results/path_shared_core_phase2.json')
    p.add_argument('--prefixes', default='clip,eva', help='comma-separated worker prefixes to drive')
    args = p.parse_args()
    run(args.comm_dir, args.phase1_path, args.n_rounds, args.out_path, prefixes=tuple(args.prefixes.split(',')))
