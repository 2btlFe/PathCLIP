#!/usr/bin/env python3
"""
path_interaction_surface_optimize.py

Three follow-ups to the Layer_10 attn/ffn coupling finding, all on real
segmentation datasets (VOC21/Cityscapes/ADE20K/Context59/Context60):

  --mode pairwise : Interaction score I(i,j) = v_full - v_drop_i - v_drop_j
                    + v_drop_both for every pair among a small path set
                    (default: conv, Layer_10_attn, Layer_10_ffn), i.e. the
                    discrete/exact analogue of the "Δ(i,j) - Δ(i) - Δ(j)"
                    interaction the user computed by hand from Local IG.
                    I(i,j) > 0 = synergy (dropping both together hurts/
                    helps LESS than the sum of the parts), < 0 =
                    interference (worse than the sum -- see this session's
                    earlier Continuous Path Interaction work for the same
                    formula on ImageNet-S).

  --mode surface  : Full 2D response surface S(w_i, w_j) over an 11x11 grid
                    (0.0..1.0 step 0.1) for a chosen pair (default:
                    Layer_10_attn x Layer_10_ffn), holding every other path
                    at baseline=1.0 -- the real-dataset analogue of
                    path_cpa_pair.py, giving the full contour instead of
                    just the 4 corners.

  --mode optimize : Gradient-free weight search (Bayesian Optimization via
                    the `bayes_opt` package) over an arbitrary set of path
                    weights (default: Layer_8_attn, Layer_9_attn,
                    Layer_10_attn, Layer_10_ffn) in [0,1]^d, maximizing
                    discrete mIoU directly (or alignment, via --objective).

All three reuse the same capture-once-recombine-many-times pattern as
every other script in this suite -- paths are captured ONCE per dataset,
then each grid point / optimizer query is a cheap weighted-recombination +
one last-block MaskCLIP forward (no re-running the encoder).

Usage:
  python path_interaction_surface_optimize.py --model vitb16 --dataset voc21 --mode pairwise
  python path_interaction_surface_optimize.py --model vitb16 --dataset voc21 --mode surface \
      --pair Layer_10_attn,Layer_10_ffn
  python path_interaction_surface_optimize.py --model vitb16 --dataset voc21 --mode optimize \
      --opt-paths Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_10_ffn --n-iter 60
"""
import os, sys, json, argparse, itertools
import numpy as np
import torch

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
import open_clip
from path_shapley_ig_realdata import DATASETS, _read_classes, load_seg_data, encode_classes, mean_iou, pixel_acc

MODELS = pa.MODELS
BATCH  = pa.BATCH
DEVICE = pa.DEVICE


def setup(model_key, dataset_key, n_images):
    cfg = MODELS[model_key]
    dcfg = DATASETS[dataset_key]
    crop, patch = cfg['crop'], cfg['patch']

    imgs, masks = load_seg_data(dataset_key, n_images, crop, patch)
    N = len(imgs)
    classes = _read_classes(dcfg['classes_file'])
    n_classes = len(classes)

    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual = model.visual
    visual.attn_type = 'maskedclip'

    tf_all = encode_classes(model, tokenizer, classes)
    if dcfg['has_background']:
        tf_align = tf_all[1:]
        align_offset = 1
    else:
        tf_align = tf_all
        align_offset = 0

    n_vis_all = len(visual.transformer.resblocks)
    path_keys = pa.vis_keys(n_vis_all)

    capture = pa.VisCapture()
    visual.weight_policy = capture
    all_paths = {k: [] for k in path_keys}
    for b0 in range(0, N, BATCH):
        b1 = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths = capture.paths
        for k in path_keys:
            all_paths[k].append(paths[k][1:, :, :].float().cpu())
    gpu_paths = {k: torch.cat(all_paths[k], dim=1).to(DEVICE) for k in path_keys}
    N_patch, _, D_internal = gpu_paths[path_keys[0]].shape

    def evaluate_discrete(cumsum_fp32):
        s = cumsum_fp32.half()
        cls_row = torch.zeros((1, N, D_internal), dtype=s.dtype, device=DEVICE)
        full = torch.cat([cls_row, s], dim=0)
        logits_all = pa.run_maskclip(visual, full, tf_all)
        logits_align = pa.run_maskclip(visual, full, tf_align)
        v_miou = mean_iou(logits_all, masks, n_classes, dcfg['ignore_index'])
        if dcfg['has_background']:
            align_masks = [np.where(m == 0, dcfg['ignore_index'], m - align_offset) for m in masks]
        else:
            align_masks = masks
        c, t = pixel_acc(logits_align, align_masks, dcfg['ignore_index'])
        v_align = c / t if t > 0 else 0.0
        return v_miou, v_align

    base_sum = sum(gpu_paths[k].float() for k in path_keys)
    return path_keys, gpu_paths, base_sum, evaluate_discrete


def run_pairwise(model_key, dataset_key, n_images, path_subset, out_dir):
    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | pairwise interaction: {path_subset}\n{"="*65}')
    path_keys, gpu_paths, base_sum, evaluate = setup(model_key, dataset_key, n_images)

    v_full = evaluate(base_sum)
    v_drop = {}
    for k in path_subset:
        v_drop[k] = evaluate(base_sum - gpu_paths[k].float())
    print(f'  v_full: mIoU={v_full[0]:.3f} align={v_full[1]:.4f}')
    for k in path_subset:
        print(f'  v_drop[{k}]: mIoU={v_drop[k][0]:.3f} align={v_drop[k][1]:.4f}')

    results = {}
    for i, j in itertools.combinations(path_subset, 2):
        v_both = evaluate(base_sum - gpu_paths[i].float() - gpu_paths[j].float())
        I_miou = v_full[0] - v_drop[i][0] - v_drop[j][0] + v_both[0]
        I_align = v_full[1] - v_drop[i][1] - v_drop[j][1] + v_both[1]
        results[f'{i}|{j}'] = {'miou': I_miou, 'alignment': I_align,
                                'v_both_miou': v_both[0], 'v_both_align': v_both[1]}
        print(f'  I({i}, {j}): mIoU={I_miou:+.4f}  align={I_align:+.5f}'
              f'  ({"synergy" if I_miou > 0 else "interference"})')

    out = {'_dataset': dataset_key, '_model': model_key, '_n_images': n_images,
           'v_full': {'miou': v_full[0], 'alignment': v_full[1]},
           'v_drop': {k: {'miou': v_drop[k][0], 'alignment': v_drop[k][1]} for k in path_subset},
           'interactions': results}
    out_path = os.path.join(out_dir, f'path_pairwise_interaction3_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(out, f)
    print(f'  Saved -> {out_path}')


def run_surface(model_key, dataset_key, n_images, pair, out_dir):
    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | 2D surface: {pair[0]} x {pair[1]}\n{"="*65}')
    path_keys, gpu_paths, base_sum, evaluate = setup(model_key, dataset_key, n_images)
    alphas = [round(0.1 * i, 1) for i in range(11)]
    delta_i = gpu_paths[pair[0]].float()
    delta_j = gpu_paths[pair[1]].float()

    grid_miou = np.zeros((11, 11))
    grid_align = np.zeros((11, 11))
    for ia, a in enumerate(alphas):
        for ja, b in enumerate(alphas):
            cumsum = base_sum - (1.0 - a) * delta_i - (1.0 - b) * delta_j
            v = evaluate(cumsum)
            grid_miou[ia, ja] = v[0]
            grid_align[ia, ja] = v[1]
        print(f'  row a={a:.1f} done: ' + ' '.join(f'{x:.1f}' for x in grid_miou[ia]))

    best_idx = np.unravel_index(np.argmax(grid_miou), grid_miou.shape)
    print(f'  best point: {pair[0]}={alphas[best_idx[0]]}, {pair[1]}={alphas[best_idx[1]]}, '
          f'mIoU={grid_miou[best_idx]:.3f} (baseline={grid_miou[10,10]:.3f})')
    diag = [grid_miou[k, k] for k in range(11)]
    print(f'  coupled diagonal (same weight both): {[round(x,2) for x in diag]}')

    out = {'_dataset': dataset_key, '_model': model_key, '_n_images': n_images, '_alphas': alphas,
           '_pair': pair, 'grid_miou': grid_miou.tolist(), 'grid_alignment': grid_align.tolist()}
    out_path = os.path.join(out_dir, f'path_surface_{pair[0]}_{pair[1]}_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(out, f)
    print(f'  Saved -> {out_path}')


def run_optimize(model_key, dataset_key, n_images, opt_paths, n_iter, objective, out_dir, init_points=10, seed=0):
    from bayes_opt import BayesianOptimization

    print(f'\n{"="*65}\n  {model_key} | {dataset_key} | BayesOpt over {opt_paths}  (objective={objective})\n{"="*65}')
    path_keys, gpu_paths, base_sum, evaluate = setup(model_key, dataset_key, n_images)
    deltas = {k: gpu_paths[k].float() for k in opt_paths}

    def score_fn(**kwargs):
        cumsum = base_sum.clone()
        for k in opt_paths:
            w = kwargs[k]
            cumsum = cumsum - (1.0 - w) * deltas[k]
        v = evaluate(cumsum)
        return v[0] if objective == 'miou' else v[1]

    pbounds = {k: (0.0, 1.0) for k in opt_paths}
    baseline_v = evaluate(base_sum)
    print(f'  baseline: mIoU={baseline_v[0]:.3f} align={baseline_v[1]:.4f}')

    optimizer = BayesianOptimization(f=score_fn, pbounds=pbounds, random_state=seed, verbose=0)
    optimizer.probe(params={k: 1.0 for k in opt_paths}, lazy=True)  # seed with the known baseline
    optimizer.maximize(init_points=init_points, n_iter=n_iter)

    best = optimizer.max
    print(f'  BEST: score={best["target"]:.3f}  params={ {k: round(v,3) for k,v in best["params"].items()} }')
    print(f'  (baseline was {baseline_v[0 if objective=="miou" else 1]:.3f})')

    history = [{'iter': i, 'target': r['target'], 'params': r['params']} for i, r in enumerate(optimizer.res)]
    out = {'_dataset': dataset_key, '_model': model_key, '_n_images': n_images, '_opt_paths': opt_paths,
           '_objective': objective, '_baseline_miou': baseline_v[0], '_baseline_align': baseline_v[1],
           'best': best, 'history': history}
    out_path = os.path.join(out_dir, f'path_bayesopt_{dataset_key}_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(out, f)
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()))
    parser.add_argument('--n-images', type=int, default=24)
    parser.add_argument('--out-dir', default='path_analysis_results')
    parser.add_argument('--mode', required=True, choices=['pairwise', 'surface', 'optimize'])
    parser.add_argument('--paths', default='conv,Layer_10_attn,Layer_10_ffn')
    parser.add_argument('--pair', default='Layer_10_attn,Layer_10_ffn')
    parser.add_argument('--opt-paths', default='Layer_8_attn,Layer_9_attn,Layer_10_attn,Layer_10_ffn')
    parser.add_argument('--n-iter', type=int, default=60)
    parser.add_argument('--init-points', type=int, default=10)
    parser.add_argument('--objective', default='miou', choices=['miou', 'alignment'])
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if args.mode == 'pairwise':
        run_pairwise(args.model, args.dataset, args.n_images, args.paths.split(','), args.out_dir)
    elif args.mode == 'surface':
        run_surface(args.model, args.dataset, args.n_images, args.pair.split(','), args.out_dir)
    elif args.mode == 'optimize':
        run_optimize(args.model, args.dataset, args.n_images, args.opt_paths.split(','),
                     args.n_iter, args.objective, args.out_dir, init_points=args.init_points, seed=args.seed)
