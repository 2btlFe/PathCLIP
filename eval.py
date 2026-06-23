import os
import argparse
import proxyclip_segmentor
import custom_datasets
from myutils import append_experiment_result
from open_clip.path_weight_policy import PathWeightPolicy

from mmengine.config import Config
from mmengine.runner import Runner

def parse_args():
    parser = argparse.ArgumentParser(
        description='SCLIP evaluation with MMSeg')
    parser.add_argument('--config', default='./configs/cfg_coco_stuff164k.py')
    parser.add_argument('--work-dir', default='./work_logs/')
    parser.add_argument(
        '--show', action='store_true', help='show prediction results')
    parser.add_argument(
        '--show_dir',
        default='./show_dir/',
        help='directory to save visualizaion images')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    parser.add_argument('--active-paths', type=str, default=None,
                        help='Comma-separated path keys to use (e.g. conv,Layer_0_attn). Default: all paths.')
    parser.add_argument('--attn-type', type=str, default=None, choices=['proxyclip', 'csa', 'plain'],
                        help='Attention type: proxyclip (VFM-guided), csa (Q·Qᵀ+K·Kᵀ), or plain (standard forward, spatial tokens).')
    parser.add_argument('--weight-policy', type=str, default=None,
                        choices=['uniform', 'bell', 'dual_bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive', 'spatial_variance', 'naive_layer_sum'],
                        help='Path weighting policy.')
    parser.add_argument('--ablation-dir', type=str, default=None,
                        help='Ablation results dir for --weight-policy ablation.')
    parser.add_argument('--bell-center', type=float, default=0.6,
                        help='Bell policy: Gaussian center (0–1 depth). Default 0.6.')
    parser.add_argument('--bell-sigma', type=float, default=0.3,
                        help='Bell policy: Gaussian sigma. Default 0.3.')
    # dual_bell args
    parser.add_argument('--attn-center', type=float, default=0.5,
                        help='DualBell: attn Gaussian center. Default 0.5.')
    parser.add_argument('--attn-sigma', type=float, default=0.3,
                        help='DualBell: attn Gaussian sigma. Default 0.3.')
    parser.add_argument('--ffn-center', type=float, default=0.6,
                        help='DualBell: ffn Gaussian center. Default 0.6.')
    parser.add_argument('--ffn-sigma', type=float, default=0.3,
                        help='DualBell: ffn Gaussian sigma. Default 0.3.')
    parser.add_argument('--conv-weight', type=float, default=1.0,
                        help='DualBell: scalar weight for conv path. Default 1.0.')
    # naive_layer_sum args
    parser.add_argument('--layer-sum-start', type=int, default=4,
                        help='NaiveLayerSum: first layer index added on top of the last feature. Default 4.')
    parser.add_argument('--layer-sum-end', type=int, default=10,
                        help='NaiveLayerSum: last layer index added on top of the last feature. Default 10.')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if 'visualization' in default_hooks:
        visualization_hook = default_hooks['visualization']
        # Turn on visualization
        visualization_hook['draw'] = True
        if args.show:
            visualization_hook['show'] = True
            visualization_hook['wait_time'] = args.wait_time
        if args.show_dir:
            visualizer = cfg.visualizer
            visualizer['save_dir'] = args.show_dir
    else:
        raise RuntimeError(
            'VisualizationHook must be included in default_hooks.'
            'refer to usage '
            '"visualization=dict(type=\'VisualizationHook\')"')

    return cfg

def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    cfg.work_dir = args.work_dir
    if args.active_paths is not None:
        cfg.model['active_paths'] = args.active_paths.split(',')
    if args.attn_type is not None:
        cfg.model['attn_type'] = args.attn_type

    # trigger_visualization_hook(cfg, args)
    runner = Runner.from_cfg(cfg)

    # Apply weight policy after model is built
    if args.weight_policy is not None and args.weight_policy != 'uniform':
        visual = runner.model.clip.visual
        # Detect number of blocks (TimmModel vs VisionTransformer)
        if hasattr(visual, 'trunk') and hasattr(visual.trunk, 'blocks'):
            n_layers = len(visual.trunk.blocks) - 1
        elif hasattr(visual, 'transformer') and hasattr(visual.transformer, 'resblocks'):
            n_layers = len(visual.transformer.resblocks) - 1
        else:
            n_layers = 11  # fallback
        policy = PathWeightPolicy(args.weight_policy, n_layers=n_layers,
                                  bell_center=args.bell_center, bell_sigma=args.bell_sigma,
                                  attn_center=args.attn_center, attn_sigma=args.attn_sigma,
                                  ffn_center=args.ffn_center,   ffn_sigma=args.ffn_sigma,
                                  conv_weight=args.conv_weight,
                                  layer_sum_start=args.layer_sum_start,
                                  layer_sum_end=args.layer_sum_end)
        if args.weight_policy == 'ablation':
            assert args.ablation_dir is not None, '--ablation-dir required for ablation policy'
            policy.load_ablation_weights(args.ablation_dir)
        # Projection function: maps internal-dim path deltas → embed-dim for text comparison
        if args.weight_policy in ('text_align', 'discriminability'):
            if hasattr(visual, 'proj') and visual.proj is not None:
                # VisionTransformer: proj is nn.Parameter (D_internal, D_embed)
                _proj = visual.proj.float().detach()
                policy.proj_fn = lambda x, p=_proj: x.float() @ p
            elif hasattr(visual, 'trunk') and hasattr(visual.trunk, 'head'):
                head = visual.trunk.head
                import torch.nn as _nn
                if isinstance(head, _nn.Linear):
                    # TimmModel (EVA02): trunk.head is Linear(D_internal, D_embed)
                    _w = head.weight.float().detach()
                    _b = head.bias.float().detach() if head.bias is not None else None
                    policy.proj_fn = lambda x, w=_w, b=_b: (x.float() @ w.t() + b) if b is not None else (x.float() @ w.t())
        visual.weight_policy = policy
    results = runner.test()

    results.update({'Model': cfg.model.model_type,
                    'CLIP': cfg.model.clip_type,
                    'VFM': cfg.model.vfm_model,
                    'Dataset': cfg.dataset_type})

    if runner.rank == 0:
        append_experiment_result('results.xlsx', [results])

    if runner.rank == 0:
        with open(os.path.join(cfg.work_dir, 'results.txt'), 'a') as f:
            f.write(os.path.basename(args.config).split('.')[0] + '\n')
            for k, v in results.items():
                f.write(k + ': ' + str(v) + '\n')

if __name__ == '__main__':
    main()