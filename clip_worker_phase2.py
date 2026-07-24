#!/usr/bin/env python3
"""
clip_worker_phase2.py

Phase 2 worker for the 3 sibling-open_clip backbones (vitb16 / vitb16_openclip
/ vitb16_metaclip) x 2 datasets (voc21 / cityscapes) = 6 contexts. Loads each
backbone + captures path tensors ONCE, then serves repeated "evaluate this
full weight vector for every context" queries via a simple file-based
protocol (query_<id>.json -> result_<id>.json) so the orchestrator
(path_shared_core_ar.py, which itself imports no torch) can drive a live
joint coordinate-ascent loop without reloading models per step.

Query file:  {"cmd": "eval", "weights": {"<path_key>": <0..1>, ...}}
             (any path not listed defaults to 1.0)
             {"cmd": "stop"}
Result file: {"vitb16/voc21": miou, "vitb16/cityscapes": miou, ...}
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_interaction_surface_optimize import setup as setup_realdata

MODELS = ['vitb16', 'vitb16_openclip', 'vitb16_metaclip']
DATASETS = ['voc21', 'cityscapes']


def main(comm_dir, n_images=150, datasets=None):
    datasets = datasets or DATASETS
    os.makedirs(comm_dir, exist_ok=True)
    print(f'[clip_worker] loading {len(MODELS)}x{len(datasets)} contexts, n_images={n_images}, datasets={datasets} ...', flush=True)
    ctx = {}
    for m in MODELS:
        for ds in datasets:
            path_keys, gpu_paths, base_sum, evaluate = setup_realdata(m, ds, n_images)
            deltas = {k: gpu_paths[k].float() for k in path_keys}
            ctx[f'{m}/{ds}'] = (path_keys, deltas, base_sum, evaluate)
            print(f'  ready: {m}/{ds}', flush=True)

    def eval_w(key, weights):
        path_keys, deltas, base_sum, evaluate = ctx[key]
        cumsum = base_sum.clone()
        for k in path_keys:
            wk = weights.get(k, 1.0)
            if wk != 1.0:
                cumsum = cumsum - (1.0 - wk) * deltas[k]
        return evaluate(cumsum)[0]   # mIoU

    ready_path = os.path.join(comm_dir, 'clip_worker.ready')
    with open(ready_path, 'w') as f:
        f.write('ready')
    print('[clip_worker] READY, waiting for queries ...', flush=True)

    i = 0
    while True:
        qpath = os.path.join(comm_dir, f'clip_query_{i}.json')
        while not os.path.exists(qpath):
            time.sleep(0.03)
        with open(qpath) as f:
            q = json.load(f)
        if q.get('cmd') == 'stop':
            print('[clip_worker] STOP received', flush=True)
            break
        weights = q.get('weights', {})
        result = {key: eval_w(key, weights) for key in ctx}
        rpath = os.path.join(comm_dir, f'clip_result_{i}.json')
        tmp = rpath + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(result, f)
        os.rename(tmp, rpath)
        os.remove(qpath)
        i += 1


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--comm-dir', required=True)
    p.add_argument('--n-images', type=int, default=150)
    p.add_argument('--datasets', default=None, help='comma-separated, default voc21,cityscapes')
    args = p.parse_args()
    ds = args.datasets.split(',') if args.datasets else None
    main(args.comm_dir, args.n_images, datasets=ds)
