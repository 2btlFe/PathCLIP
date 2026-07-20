import os
import json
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
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    parser.add_argument('--attn-type', type=str, default=None,
                        choices=['proxyclip', 'csa', 'plain', 'clearclip', 'sclip', 'maskedclip'],
                        help='Attention type for the last ViT layer.')
    parser.add_argument('--weight-policy', type=str, default=None,
                        choices=['uniform', 'multi_layer_fusion', 'custom'],
                        help='Path weighting policy. Use "custom" with --visual-custom-weights for raw hand-picked weights.')
    parser.add_argument('--visual-custom-weights', type=str, default=None,
                        help="Requires --weight-policy custom. JSON list positionally matching "
                             "path order [conv, Layer_0_attn, Layer_0_ffn, Layer_1_attn, ...], "
                             "e.g. '[0.42,1.34,0.71,1.59,0.71,...]', or a JSON dict "
                             "{'conv':0.42,'Layer_0_attn':1.34,...} (missing keys default to 1.0).")
    parser.add_argument('--text-custom-weights', type=str, default=None,
                        help="JSON dict of raw text path weights, e.g. "
                             "'{\"Layer_0_ffn\":0.0,\"Layer_1_ffn\":0.0}' (missing keys default to 1.0). "
                             "Applied via set_text_custom_weights, independent of --visual-custom-weights.")
    # multi_layer_fusion args (matches SC-CLIP's multi_start_idx/multi_end_idx: start
    # inclusive, end EXCLUSIVE -- e.g. start=3, end=10 sums cumulative states x_3..x_9)
    parser.add_argument('--start-layer', type=int, default=3,
                        help='MultiLayerFusion: first layer index (inclusive) of the fusion window. Default 3.')
    parser.add_argument('--end-layer', type=int, default=10,
                        help='MultiLayerFusion: last layer index (EXCLUSIVE) of the fusion window. Default 10.')
    # text_ffn_region_suppress args
    parser.add_argument('--text-ffn-region-suppress', action='store_true',
                        help='Suppress text FFN in [text-ffn-region-start, text-ffn-region-end) by text-ffn-region-scale.')
    parser.add_argument('--text-ffn-region-start', type=int, default=0,
                        help='First layer (inclusive) for text FFN region suppress (default 0).')
    parser.add_argument('--text-ffn-region-end', type=int, default=6,
                        help='Last layer (exclusive) for text FFN region suppress (default 6).')
    parser.add_argument('--text-ffn-region-scale', type=float, default=0.5,
                        help='Multiplier for text FFN in suppressed region (default 0.5).')
    parser.add_argument('--text-attn-scale', type=float, default=1.0,
                        help='Uniform multiplier for all text attn paths (default 1.0).')
    parser.add_argument('--text-embed-scale', type=float, default=1.0,
                        help='Multiplier for text embed path (default 1.0).')
    parser.add_argument('--text-ffn-nondrop-scale', type=float, default=1.0,
                        help='Multiplier for text FFN layers outside the drop range (default 1.0).')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    cfg.work_dir = args.work_dir
    if args.attn_type is not None:
        cfg.model['attn_type'] = args.attn_type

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
        _custom_weights = None
        if args.visual_custom_weights is not None:
            assert args.weight_policy == 'custom', '--visual-custom-weights requires --weight-policy custom'
            _custom_weights = json.loads(args.visual_custom_weights)
        policy = PathWeightPolicy(args.weight_policy, n_layers=n_layers,
                                  weights=_custom_weights,
                                  start_layer=args.start_layer,
                                  end_layer=args.end_layer)
        visual.weight_policy = policy

    # Text path weighting: recompute query_features with the selected scheme
    if args.text_custom_weights is not None:
        runner.model.set_text_custom_weights(json.loads(args.text_custom_weights))
    elif args.text_ffn_region_suppress:
        runner.model.set_text_ffn_region_suppress(
            ffn_start=args.text_ffn_region_start,
            ffn_end=args.text_ffn_region_end,
            ffn_scale=args.text_ffn_region_scale,
            attn_scale=args.text_attn_scale,
            embed_scale=args.text_embed_scale,
            ffn_nondrop_scale=args.text_ffn_nondrop_scale,
        )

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
