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
    parser.add_argument('--attn-type', type=str, default=None,
                        choices=['proxyclip', 'csa', 'plain', 'clearclip', 'sclip', 'maskedclip'],
                        help='Attention type for the last ViT layer.')
    parser.add_argument('--weight-policy', type=str, default=None,
                        choices=['uniform', 'bell', 'dual_bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive', 'spatial_variance', 'attn_boost_ffn_cut', 'multi_layer_fusion', 'measured_boost', 'locality_semantic_gap', 'multi_layer_fusion_lsg', 'dual_stream', 'cls_attn_routing'],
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
                        help='DualBell / AttnBoostFfnCut: scalar weight for conv path. Default 1.0.')
    parser.add_argument('--dual-bell-additive', action='store_true',
                        help='DualBell: weight = 1.0 + boost * gaussian instead of weight = gaussian outright. Avoids ever zeroing a layer.')
    parser.add_argument('--dual-bell-attn-boost', type=float, default=1.0,
                        help='DualBell: peak additive boost magnitude for attn paths (additive mode only). Default 1.0.')
    parser.add_argument('--dual-bell-ffn-boost', type=float, default=1.0,
                        help='DualBell: peak additive boost magnitude for ffn paths (additive mode only). Default 1.0.')
    # attn_boost_ffn_cut args
    parser.add_argument('--attn-boost', type=float, default=1.4,
                        help='AttnBoostFfnCut: peak multiplier for early-mid attn paths. Default 1.4.')
    parser.add_argument('--attn-boost-start', type=float, default=0.0,
                        help='AttnBoostFfnCut: depth where attn boost starts ramping up from 1.0. Default 0.0.')
    parser.add_argument('--attn-boost-peak', type=float, default=0.3,
                        help='AttnBoostFfnCut: depth of peak attn boost. Default 0.3.')
    parser.add_argument('--attn-boost-end', type=float, default=0.65,
                        help='AttnBoostFfnCut: depth where attn boost decays back to 1.0. Default 0.65.')
    parser.add_argument('--ffn-cut', type=float, default=0.5,
                        help='AttnBoostFfnCut: multiplier for early ffn paths (depth 0). Default 0.5.')
    parser.add_argument('--ffn-cut-end', type=float, default=0.35,
                        help='AttnBoostFfnCut: depth where ffn weight recovers to 1.0. Default 0.35.')
    # multi_layer_fusion args (matches SC-CLIP's multi_start_idx/multi_end_idx: start
    # inclusive, end EXCLUSIVE -- e.g. start=3, end=10 sums cumulative states x_3..x_9)
    parser.add_argument('--start-layer', type=int, default=3,
                        help='MultiLayerFusion: first layer index (inclusive) of the fusion window. Default 3.')
    parser.add_argument('--end-layer', type=int, default=10,
                        help='MultiLayerFusion: last layer index (EXCLUSIVE) of the fusion window. Default 10.')
    parser.add_argument('--fusion-additive', action='store_true',
                        help='MultiLayerFusion: weight = 1.0 (uniform) + telescoped coefficient, instead of replacing weight outright. Avoids deleting layers outside the window.')
    parser.add_argument('--fusion-apply-to', type=str, default='both', choices=['both', 'attn', 'ffn', 'none'],
                        help='MultiLayerFusion: which path type gets the telescoped window boost. Default both.')
    parser.add_argument('--attn-start-layer', type=int, default=None,
                        help='MultiLayerFusion: override --start-layer for attn paths only. Default: same as --start-layer.')
    parser.add_argument('--attn-end-layer', type=int, default=None,
                        help='MultiLayerFusion: override --end-layer for attn paths only. Default: same as --end-layer.')
    parser.add_argument('--ffn-start-layer', type=int, default=None,
                        help='MultiLayerFusion: override --start-layer for ffn paths only. Default: same as --start-layer.')
    parser.add_argument('--ffn-end-layer', type=int, default=None,
                        help='MultiLayerFusion: override --end-layer for ffn paths only. Default: same as --end-layer.')
    parser.add_argument('--attn-scale', type=float, default=1.0,
                        help='MultiLayerFusion: global multiplier on every attn weight. Default 1.0.')
    parser.add_argument('--attn-early-boost', type=float, default=1.0,
                        help='MultiLayerFusion: multiplier on attn at depth 0, ramping to 1.0 by --attn-early-boost-end. Default 1.0 (no boost).')
    parser.add_argument('--attn-early-boost-end', type=float, default=0.35,
                        help='MultiLayerFusion: depth where the attn-early-boost ramp recovers to 1.0. Default 0.35.')
    parser.add_argument('--ffn-scale', type=float, default=1.0,
                        help='MultiLayerFusion: global multiplier on every ffn weight. Default 1.0.')
    parser.add_argument('--ffn-early-cut', type=float, default=1.0,
                        help='MultiLayerFusion: multiplier on ffn at depth 0, ramping to 1.0 by --ffn-early-cut-end. Default 1.0 (no cut).')
    parser.add_argument('--ffn-early-cut-end', type=float, default=0.35,
                        help='MultiLayerFusion: depth where the ffn-early-cut ramp recovers to 1.0. Default 0.35.')
    parser.add_argument('--attn-region', type=str, default=None, choices=['early', 'mid', 'late', 'midlate', 'verylate', 'verylate3'],
                        help='MultiLayerFusion: depth band (n_layers split into thirds) where --attn-region-scale is applied to attn paths only.')
    parser.add_argument('--attn-region-scale', type=float, default=1.0,
                        help='MultiLayerFusion: multiplier applied to attn paths within --attn-region. Default 1.0.')
    parser.add_argument('--ffn-region', type=str, default=None, choices=['early', 'mid', 'late', 'midlate', 'verylate', 'verylate3'],
                        help='MultiLayerFusion: depth band where --ffn-region-scale is applied to ffn paths only.')
    parser.add_argument('--ffn-region-scale', type=float, default=1.0,
                        help='MultiLayerFusion: multiplier applied to ffn paths within --ffn-region. Default 1.0.')
    parser.add_argument('--global-scale', type=float, default=1.0,
                        help='MultiLayerFusion: final multiplier applied to every weight. Default 1.0.')
    # dual_stream args
    parser.add_argument('--ds-conv-weight', type=float, default=None,
                        help='DualStream: conv path weight. Default = 1 + ffn_end - ffn_start (matches FFN window height).')
    parser.add_argument('--attn-tail-start', type=int, default=None,
                        help='DualStream: layer from which attn tail suppression begins (j >= tail_start). Default=n_layers (no suppress).')
    parser.add_argument('--attn-tail-scale', type=float, default=1.0,
                        help='DualStream: multiplier for attn at j >= attn-tail-start. Default 1.0.')
    parser.add_argument('--attn-head-end', type=int, default=None,
                        help='DualStream: layers j < attn-head-end get multiplied by attn-head-scale. Default=0 (no suppress).')
    parser.add_argument('--attn-head-scale', type=float, default=1.0,
                        help='DualStream: multiplier for attn at j < attn-head-end. Default 1.0.')
    parser.add_argument('--ffn-tail-start', type=int, default=None,
                        help='DualStream: layer from which ffn tail suppression begins (j >= tail_start). Default=n_layers (no suppress).')
    parser.add_argument('--ffn-tail-scale', type=float, default=1.0,
                        help='DualStream: multiplier for ffn at j >= ffn-tail-start. Default 1.0.')
    parser.add_argument('--ffn-head-end', type=int, default=None,
                        help='DualStream: layers j < ffn-head-end get multiplied by ffn-head-scale. Default=0 (no suppress).')
    parser.add_argument('--ffn-head-scale', type=float, default=1.0,
                        help='DualStream: multiplier for ffn at j < ffn-head-end. Default 1.0.')
    parser.add_argument('--attn-last-scale', type=float, default=1.0,
                        help='DualStream: extra multiplier applied only to the very last attn layer (j=n-1), stacks on tail_scale. Default 1.0.')
    parser.add_argument('--attn-ramp-start', type=int, default=None,
                        help='DualStream: if set, replaces window+tail with a linear ramp. j<ramp_start → attn_plateau_weight; j in [ramp_start,n-1] → linearly attn_ramp_hi to attn_ramp_lo.')
    parser.add_argument('--attn-plateau-weight', type=float, default=6.0,
                        help='DualStream ramp mode: flat weight for j < attn_ramp_start. Default 6.0.')
    parser.add_argument('--attn-ramp-hi', type=float, default=4.8,
                        help='DualStream ramp mode: attn weight at j=attn_ramp_start. Default 4.8.')
    parser.add_argument('--attn-ramp-lo', type=float, default=0.3,
                        help='DualStream ramp mode: attn weight at j=n_layers-1. Default 0.3.')
    parser.add_argument('--ffn-last-scale', type=float, default=1.0,
                        help='DualStream: extra multiplier applied only to the very last ffn layer (j=n-1). Default 1.0.')
    # text_align / discriminability / spatial_variance additive-safety args
    parser.add_argument('--text-align-additive', action='store_true',
                        help='TextAlign: weight = 1.0 + boost * sim instead of weight = sim outright. Avoids ever zeroing a path.')
    parser.add_argument('--text-align-boost', type=float, default=1.0,
                        help='TextAlign: peak additive boost magnitude (additive mode only). Default 1.0.')
    parser.add_argument('--discriminability-additive', action='store_true',
                        help='Discriminability: weight = 1.0 + boost * gap instead of weight = gap outright. Avoids ever zeroing a patch.')
    parser.add_argument('--discriminability-boost', type=float, default=1.0,
                        help='Discriminability: peak additive boost magnitude (additive mode only). Default 1.0.')
    parser.add_argument('--spatial-variance-additive', action='store_true',
                        help='SpatialVariance: weight = 1.0 + boost * max(stack-1,0) instead of weight = stack outright. Avoids suppressing below-average paths.')
    parser.add_argument('--spatial-variance-boost', type=float, default=1.0,
                        help='SpatialVariance: peak additive boost magnitude (additive mode only). Default 1.0.')
    # locality_semantic_gap args
    parser.add_argument('--lsg-kappa-attn', type=float, default=1.0,
                        help='LocalitySemanticGap: peak per-patch boost magnitude for attn paths. Default 1.0.')
    parser.add_argument('--lsg-kappa-ffn', type=float, default=1.0,
                        help='LocalitySemanticGap: peak per-patch boost magnitude for ffn paths. Default 1.0.')
    # dual_stream args
    parser.add_argument('--ds-attn-start', type=int, default=6,
                        help='DualStream: attn window start layer (default 6).')
    parser.add_argument('--ds-attn-end', type=int, default=11,
                        help='DualStream: attn window end layer (default 11).')
    parser.add_argument('--ds-ffn-start', type=int, default=6,
                        help='DualStream: ffn window start layer (default 6).')
    parser.add_argument('--ds-ffn-end', type=int, default=11,
                        help='DualStream: ffn window end layer (default 11).')
    parser.add_argument('--ds-attn-tail', type=int, default=2,
                        help='DualStream: last N attn layers to suppress below baseline (default 2).')
    parser.add_argument('--ds-attn-tail-scale', type=float, default=0.15,
                        help='DualStream: suppression multiplier for attn tail layers (default 0.15).')
    parser.add_argument('--ds-attn-mid-scale', type=float, default=1.0,
                        help='DualStream: scale for mid→late attn layers (layers mid_start..n-tail-1). default 1.0=off.')
    parser.add_argument('--ds-attn-mid-start', type=int, default=None,
                        help='DualStream: first layer index for mid-scale region (default: int(n_layers/3)).')
    # measured_boost args
    # cls_attn_routing args
    parser.add_argument('--car-attn-layer', type=int, default=6,
                        help='ClsAttnRouting: layer index to extract CLS attention from (default 6).')
    parser.add_argument('--car-late-start', type=int, default=8,
                        help='ClsAttnRouting: first attn layer to apply per-patch routing (default 8).')
    parser.add_argument('--car-alpha', type=float, default=0.3,
                        help='ClsAttnRouting: suppression factor for pure-object patches (default 0.3). Background patches get weight=base, object patches get weight=base*alpha.')
    parser.add_argument('--car-wl-start', type=int, default=6,
                        help='ClsAttnRouting: window_late start for base weights (default 6).')
    parser.add_argument('--car-wl-end', type=int, default=11,
                        help='ClsAttnRouting: window_late end for base weights (default 11).')
    parser.add_argument('--car-target', type=str, default='attn', choices=['attn', 'ffn', 'both'],
                        help='ClsAttnRouting: which path type to apply per-patch scaling to. attn=suppress late attn for objects, ffn=suppress late FFN for objects (default attn).')
    parser.add_argument('--car-oracle', action='store_true',
                        help='ClsAttnRouting: use GT seg mask as oracle object/background signal instead of CLS attention. Forces car_normalize=binary.')
    parser.add_argument('--text-active-paths', type=str, default=None,
                        help='Text path ablation: comma-separated path keys to include, e.g. "embed,Layer_0_attn,Layer_0_ffn". None = all paths (default).')
    parser.add_argument('--text-ffn-decay', action='store_true',
                        help='Exp E: gradually reduce late FFN weights in text encoder.')
    parser.add_argument('--text-ffn-decay-start', type=int, default=8,
                        help='Layer index where text FFN decay begins (default 8).')
    parser.add_argument('--text-ffn-decay-min', type=float, default=0.2,
                        help='Minimum FFN weight at the last layer (default 0.2).')
    parser.add_argument('--text-late-emphasis', action='store_true',
                        help='Suppress early text layers uniformly; layers >= text-late-start stay at 1.0.')
    parser.add_argument('--text-late-start', type=int, default=8,
                        help='First layer index for late emphasis (default 8).')
    parser.add_argument('--text-early-scale', type=float, default=0.5,
                        help='Weight multiplier for text layers < text-late-start (default 0.5).')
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
    parser.add_argument('--text-late-attn-decay', action='store_true',
                        help='Linearly reduce late attn weights in text encoder; FFN unchanged.')
    parser.add_argument('--text-late-attn-decay-start', type=int, default=8,
                        help='Layer index where text attn decay begins (default 8).')
    parser.add_argument('--text-late-attn-decay-min', type=float, default=0.2,
                        help='Minimum attn weight at the last layer (default 0.2).')
    parser.add_argument('--text-early-attn-suppress', action='store_true',
                        help='Suppress early attn layers (j < text-early-attn-end) in text encoder; FFN unchanged.')
    parser.add_argument('--text-early-attn-end', type=int, default=6,
                        help='First layer NOT suppressed for early attn suppress (default 6).')
    parser.add_argument('--text-early-attn-scale', type=float, default=0.5,
                        help='Multiplier for early text attn layers (default 0.5).')
    # Direct visual path ensemble (GLA-CLIP style, bypasses weight_policy)
    parser.add_argument('--vis-start-layer', type=int, default=None,
                        help='Visual path ensemble plateau start ms (e.g. 6).')
    parser.add_argument('--vis-end-layer', type=int, default=None,
                        help='Visual path ensemble ramp-down end me (e.g. 12).')
    parser.add_argument('--vis-attn-start-layer', type=int, default=None,
                        help='Split-window: rectangular window start for attn paths (inclusive).')
    parser.add_argument('--vis-attn-end-layer', type=int, default=None,
                        help='Split-window: rectangular window end for attn paths (exclusive).')
    parser.add_argument('--vis-ffn-start-layer', type=int, default=None,
                        help='Split-window: rectangular window start for ffn paths (inclusive).')
    parser.add_argument('--vis-ffn-end-layer', type=int, default=None,
                        help='Split-window: rectangular window end for ffn paths (exclusive).')
    parser.add_argument('--vis-attn-probes', type=str, default=None,
                        help='Per-layer attn scale overrides: "j:scale,j:scale" e.g. "9:0.2,10:0.225".')
    parser.add_argument('--vis-ffn-probes', type=str, default=None,
                        help='Per-layer ffn scale overrides: "j:scale,j:scale".')
    parser.add_argument('--measured-k-attn', type=float, default=1.0,
                        help='MeasuredBoost: max additive boost for attn paths (scaled by normalized locality_ap). Default 1.0.')
    parser.add_argument('--measured-k-ffn', type=float, default=1.0,
                        help='MeasuredBoost: max additive boost for ffn paths (scaled by normalized text_align). Default 1.0.')
    parser.add_argument('--metrics-path', type=str, default=None,
                        help='MeasuredBoost: path to fourier_path_analysis.py path_metrics.json. Default: outputs/fourier_path_analysis/path_metrics.json.')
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
                                  dual_bell_additive=args.dual_bell_additive,
                                  dual_bell_attn_boost=args.dual_bell_attn_boost,
                                  dual_bell_ffn_boost=args.dual_bell_ffn_boost,
                                  attn_boost=args.attn_boost,
                                  attn_boost_start=args.attn_boost_start,
                                  attn_boost_peak=args.attn_boost_peak,
                                  attn_boost_end=args.attn_boost_end,
                                  ffn_cut=args.ffn_cut,
                                  ffn_cut_end=args.ffn_cut_end,
                                  start_layer=args.start_layer,
                                  end_layer=args.end_layer,
                                  attn_start_layer=args.attn_start_layer,
                                  attn_end_layer=args.attn_end_layer,
                                  ffn_start_layer=args.ffn_start_layer,
                                  ffn_end_layer=args.ffn_end_layer,
                                  fusion_additive=args.fusion_additive,
                                  fusion_apply_to=args.fusion_apply_to,
                                  attn_scale=args.attn_scale,
                                  attn_early_boost=args.attn_early_boost,
                                  attn_early_boost_end=args.attn_early_boost_end,
                                  ffn_scale=args.ffn_scale,
                                  ffn_early_cut=args.ffn_early_cut,
                                  ffn_early_cut_end=args.ffn_early_cut_end,
                                  attn_region=args.attn_region,
                                  attn_region_scale=args.attn_region_scale,
                                  ffn_region=args.ffn_region,
                                  ffn_region_scale=args.ffn_region_scale,
                                  global_scale=args.global_scale,
                                  ds_conv_weight=args.ds_conv_weight,
                                  attn_tail_start=args.attn_tail_start,
                                  attn_tail_scale=args.attn_tail_scale,
                                  attn_head_end=args.attn_head_end,
                                  attn_head_scale=args.attn_head_scale,
                                  ffn_tail_start=args.ffn_tail_start,
                                  ffn_tail_scale=args.ffn_tail_scale,
                                  ffn_head_end=args.ffn_head_end,
                                  ffn_head_scale=args.ffn_head_scale,
                                  attn_last_scale=args.attn_last_scale,
                                  attn_ramp_start=args.attn_ramp_start,
                                  attn_plateau_weight=args.attn_plateau_weight,
                                  attn_ramp_hi=args.attn_ramp_hi,
                                  attn_ramp_lo=args.attn_ramp_lo,
                                  ffn_last_scale=args.ffn_last_scale,
                                  text_align_additive=args.text_align_additive,
                                  text_align_boost=args.text_align_boost,
                                  discriminability_additive=args.discriminability_additive,
                                  discriminability_boost=args.discriminability_boost,
                                  spatial_variance_additive=args.spatial_variance_additive,
                                  spatial_variance_boost=args.spatial_variance_boost,
                                  lsg_kappa_attn=args.lsg_kappa_attn,
                                  lsg_kappa_ffn=args.lsg_kappa_ffn,
                                  ds_attn_start=args.ds_attn_start,
                                  ds_attn_end=args.ds_attn_end,
                                  ds_ffn_start=args.ds_ffn_start,
                                  ds_ffn_end=args.ds_ffn_end,
                                  ds_attn_tail=args.ds_attn_tail,
                                  ds_attn_tail_scale=args.ds_attn_tail_scale,
                                  ds_attn_mid_scale=args.ds_attn_mid_scale,
                                  **({'ds_attn_mid_start': args.ds_attn_mid_start} if args.ds_attn_mid_start is not None else {}),
                                  car_attn_layer=args.car_attn_layer,
                                  car_late_start=args.car_late_start,
                                  car_alpha=args.car_alpha,
                                  car_wl_start=args.car_wl_start,
                                  car_wl_end=args.car_wl_end,
                                  car_target=args.car_target,
                                  car_normalize='binary' if args.car_oracle else 'rank',
                                  measured_k_attn=args.measured_k_attn,
                                  measured_k_ffn=args.measured_k_ffn,
                                  metrics_path=args.metrics_path)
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
        # Oracle mode: flag the segmentor to inject GT masks during predict()
        if args.car_oracle:
            runner.model.oracle_routing = True

    # Direct visual path ensemble (bypasses weight_policy)
    if args.vis_start_layer is not None:
        runner.model.clip.visual.vis_start_layer = args.vis_start_layer
        runner.model.clip.visual.vis_end_layer   = args.vis_end_layer
    if args.vis_attn_start_layer is not None:
        runner.model.clip.visual.vis_attn_start_layer = args.vis_attn_start_layer
        runner.model.clip.visual.vis_attn_end_layer   = args.vis_attn_end_layer
    if args.vis_ffn_start_layer is not None:
        runner.model.clip.visual.vis_ffn_start_layer = args.vis_ffn_start_layer
        runner.model.clip.visual.vis_ffn_end_layer   = args.vis_ffn_end_layer
    if args.vis_attn_probes is not None:
        runner.model.clip.visual.vis_attn_probes = [
            (int(s.split(':')[0]), float(s.split(':')[1]))
            for s in args.vis_attn_probes.split(',')
        ]
    if args.vis_ffn_probes is not None:
        runner.model.clip.visual.vis_ffn_probes = [
            (int(s.split(':')[0]), float(s.split(':')[1]))
            for s in args.vis_ffn_probes.split(',')
        ]

    # Text path ablation: recompute query_features with selected paths
    if args.text_active_paths is not None:
        active_paths = [p.strip() for p in args.text_active_paths.split(',')]
        runner.model.set_text_active_paths(active_paths)
    elif args.text_ffn_decay:
        runner.model.set_text_ffn_decay_weights(
            decay_start=args.text_ffn_decay_start,
            min_weight=args.text_ffn_decay_min,
        )
    elif args.text_late_emphasis:
        runner.model.set_text_late_emphasis(
            late_start=args.text_late_start,
            early_scale=args.text_early_scale,
        )
    elif args.text_ffn_region_suppress:
        runner.model.set_text_ffn_region_suppress(
            ffn_start=args.text_ffn_region_start,
            ffn_end=args.text_ffn_region_end,
            ffn_scale=args.text_ffn_region_scale,
            attn_scale=args.text_attn_scale,
            embed_scale=args.text_embed_scale,
            ffn_nondrop_scale=args.text_ffn_nondrop_scale,
        )
    elif args.text_late_attn_decay:
        runner.model.set_text_late_attn_decay(
            decay_start=args.text_late_attn_decay_start,
            min_weight=args.text_late_attn_decay_min,
        )
    elif args.text_early_attn_suppress:
        runner.model.set_text_early_attn_suppress(
            suppress_end=args.text_early_attn_end,
            early_scale=args.text_early_attn_scale,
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