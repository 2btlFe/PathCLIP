#!/usr/bin/env python3
"""
plot_path_analysis.py

Plot A (per model × vis/txt):
  x-axis = all paths (conv, Layer_0_attn, Layer_0_ffn, ...),
  one subplot per metric column.
  Bars colored by type (conv/embed=purple, attn=blue, ffn=red).

Plot B (per model × vis/txt):
  x-axis = layer index,
  attn and ffn as separate lines (solid / dashed),
  one subplot per metric column.

Usage:
  python plot_path_analysis.py               # all 3 models
  python plot_path_analysis.py --models vitb16 vitl14
"""

import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

MODELS = ['vitb16', 'vitl14', 'vith14']
MODEL_LABELS = {
    'vitb16': 'ViT-B/16 (openai, crop=224)',
    'vitl14': 'ViT-L/14 (openai, crop=336)',
    'vith14': 'ViT-H/14 (laion2b, crop=336)',
}

# ── Metric definitions ─────────────────────────────────────────────────────────
VIS_METRICS = [
    ('locality_ap',           'Locality AP',           '#1565C0', False),
    ('l1_norm',               'L1 Norm',               '#E65100', False),
    ('text_align_single',     'Text-Align (single)',   '#2E7D32', False),
    ('text_align_drop',       'Text-Align (drop)',     '#6A1B9A', False),
    ('text_align_drop_delta', 'ΔText-Align (drop)',    '#C62828', True),
]

TXT_METRICS = [
    ('l1_norm',              'L1 Norm',                '#E65100', False),
    ('vis_align_single',     'Vis-Align (single)',     '#2E7D32', False),
    ('vis_align_drop',       'Vis-Align (drop)',       '#6A1B9A', False),
    ('vis_align_drop_delta', 'ΔVis-Align (drop)',      '#C62828', True),
    ('inter_cls_sim_single', 'Inter-Class Sim (single)','#1565C0',False),
    ('inter_cls_sim_drop',   'Inter-Class Sim (drop)', '#0277BD', False),
]

ATTN_C  = '#1565C0'  # deep blue
FFN_C   = '#C62828'  # deep red
CONV_C  = '#2E7D32'  # deep green
EMBED_C = '#6A1B9A'  # deep purple
BASE_C  = '#F57F17'  # amber


# ── Helpers ───────────────────────────────────────────────────────────────────
def load(model, out_dir, dataset_size):
    with open(os.path.join(out_dir, f'path_analysis_{model}_s{dataset_size}.json')) as f:
        return json.load(f)


def n_layers(section, prefix='Layer_'):
    nums = [int(k.split('_')[1]) for k in section if k.startswith(prefix)]
    return max(nums) + 1 if nums else 0


def path_order(section, has_special):
    """Return ordered path keys (special first, then Layer_i_attn/ffn)."""
    n = n_layers(section)
    ordered = ([has_special] if has_special in section else []) + \
              [f'Layer_{i}_{t}' for i in range(n) for t in ('attn', 'ffn')]
    return [k for k in ordered if k in section]


def bar_color(k):
    if k in ('conv', 'embed'):
        return CONV_C if k == 'conv' else EMBED_C
    return ATTN_C if k.endswith('_attn') else FFN_C


# ── Plot A: all paths on x-axis ───────────────────────────────────────────────
def plot_all_paths(model, section, metrics, special_key,
                   baseline_acc, baseline_ics, out_path, title_suffix):
    keys     = path_order(section, special_key)
    x        = np.arange(len(keys))
    colors   = [bar_color(k) for k in keys]
    n_m      = len(metrics)

    fig, axes = plt.subplots(n_m, 1,
                             figsize=(max(16, len(keys) * 0.22), n_m * 2.6),
                             sharex=True)
    if n_m == 1:
        axes = [axes]

    fig.suptitle(f'{MODEL_LABELS[model]} — {title_suffix}  (all paths)',
                 fontsize=11, y=1.002)

    for ax, (metric, label, mc, is_delta) in zip(axes, metrics):
        y = np.array([section.get(k, {}).get(metric, np.nan) for k in keys],
                     dtype=float)

        ax.bar(x, y, color=colors, alpha=0.55, width=0.75, zorder=2)
        ax.plot(x, y, '-o', color='#333333', linewidth=0.9,
                markersize=2.5, zorder=3, alpha=0.8)

        # Reference lines
        if is_delta:
            ax.axhline(0, color='black', linewidth=0.7, alpha=0.6, zorder=1)
        if baseline_acc is not None and metric in ('text_align_drop', 'vis_align_drop',
                                                    'text_align_single', 'vis_align_single'):
            ax.axhline(baseline_acc, color=BASE_C, linewidth=1.1, linestyle='--',
                       alpha=0.85, zorder=1, label=f'baseline {baseline_acc:.3f}')
            ax.legend(fontsize=6.5, loc='upper right')
        if baseline_ics is not None and 'inter_cls' in metric:
            ax.axhline(baseline_ics, color=BASE_C, linewidth=1.1, linestyle='--',
                       alpha=0.85, zorder=1, label=f'baseline ICS {baseline_ics:.3f}')
            ax.legend(fontsize=6.5, loc='upper right')

        # Separator after special key
        if keys and keys[0] in ('conv', 'embed'):
            ax.axvline(0.5, color='gray', linewidth=0.6, linestyle=':', alpha=0.5)

        ax.set_ylabel(label, fontsize=8)
        ax.grid(True, axis='y', alpha=0.25)
        ax.tick_params(axis='y', labelsize=7)

    # shared x tick labels
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(keys, rotation=90, fontsize=5.5)

    # legend for bar colors
    legend_h = [mpatches.Patch(color=CONV_C if special_key == 'conv' else EMBED_C,
                                label=special_key),
                mpatches.Patch(color=ATTN_C, label='attn'),
                mpatches.Patch(color=FFN_C,  label='ffn')]
    fig.legend(handles=legend_h, loc='lower center', ncol=3,
               fontsize=8, bbox_to_anchor=(0.5, -0.01))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  {out_path}')


# ── Plot B: attn vs FFN by layer index ───────────────────────────────────────
def plot_layer_attn_ffn(model, section, metrics, n_lay,
                         special_key, baseline_acc, baseline_ics,
                         out_path, title_suffix):
    n_m = len(metrics)
    ncols = min(n_m, 3)
    nrows = (n_m + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 5.5, nrows * 3.8))
    axes_flat = np.array(axes).ravel() if n_m > 1 else [axes]
    fig.suptitle(f'{MODEL_LABELS[model]} — {title_suffix}  (attn vs FFN by layer)',
                 fontsize=11)

    li = list(range(n_lay))
    special_val = section.get(special_key, {})

    for i, (metric, label, mc, is_delta) in enumerate(metrics):
        ax = axes_flat[i]
        attn_y = [section.get(f'Layer_{j}_attn', {}).get(metric, np.nan) for j in li]
        ffn_y  = [section.get(f'Layer_{j}_ffn',  {}).get(metric, np.nan) for j in li]

        ax.plot(li, attn_y, '-o', color=ATTN_C, linewidth=1.8, markersize=4,
                label='attn', zorder=3)
        ax.plot(li, ffn_y,  '--s', color=FFN_C, linewidth=1.8, markersize=4,
                label='ffn',  zorder=3)

        # Special key (conv / embed) as horizontal reference
        if metric in special_val:
            ax.axhline(special_val[metric],
                       color=CONV_C if special_key == 'conv' else EMBED_C,
                       linewidth=1.3, linestyle=':', alpha=0.8,
                       label=special_key)

        if is_delta:
            ax.axhline(0, color='black', linewidth=0.7, alpha=0.5)

        if baseline_acc is not None and metric in ('text_align_drop', 'vis_align_drop',
                                                    'text_align_single', 'vis_align_single'):
            ax.axhline(baseline_acc, color=BASE_C, linewidth=1.1, linestyle='--',
                       alpha=0.85, label=f'baseline')

        if baseline_ics is not None and 'inter_cls' in metric:
            ax.axhline(baseline_ics, color=BASE_C, linewidth=1.1, linestyle='--',
                       alpha=0.85, label='baseline ICS')

        ax.set_title(label, fontsize=9, pad=3)
        ax.set_xlabel('Layer index', fontsize=8)
        step = max(1, n_lay // 12)
        ax.set_xticks(range(0, n_lay, step))
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc='best')
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',  nargs='+', default=MODELS)
    parser.add_argument('--dataset-size', type=int, default=50, choices=[50, 300, 919],
                        help='ImageNet-S variant: 50 / 300 / 919.')
    parser.add_argument('--out-dir', default='path_analysis_results')
    args = parser.parse_args()

    plots_dir = os.path.join(args.out_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    tag = f's{args.dataset_size}'

    for model in args.models:
        fp = os.path.join(args.out_dir, f'path_analysis_{model}_{tag}.json')
        if not os.path.exists(fp):
            print(f'  Skip {model} (no JSON found: {fp})')
            continue

        print(f'\n[{model}]')
        results = load(model, args.out_dir, args.dataset_size)
        vis = results['visual']
        txt = results['text']

        nv = n_layers(vis)
        nt = n_layers(txt)
        b_vis_acc = vis.get('_baseline_acc')
        b_txt_acc = txt.get('_baseline_acc')
        b_txt_ics = txt.get('_baseline_inter_cls_sim')

        # Plot A: visual – all paths
        plot_all_paths(
            model, vis, VIS_METRICS, 'conv',
            b_vis_acc, None,
            os.path.join(plots_dir, f'{model}_{tag}_vis_A_all_paths.png'),
            'Visual Paths')

        # Plot B: visual – layer attn vs ffn
        plot_layer_attn_ffn(
            model, vis, VIS_METRICS, nv,
            'conv', b_vis_acc, None,
            os.path.join(plots_dir, f'{model}_{tag}_vis_B_layer.png'),
            'Visual Paths')

        # Plot A: text – all paths
        plot_all_paths(
            model, txt, TXT_METRICS, 'embed',
            b_txt_acc, b_txt_ics,
            os.path.join(plots_dir, f'{model}_{tag}_txt_A_all_paths.png'),
            'Text Paths')

        # Plot B: text – layer attn vs ffn
        plot_layer_attn_ffn(
            model, txt, TXT_METRICS, nt,
            'embed', b_txt_acc, b_txt_ics,
            os.path.join(plots_dir, f'{model}_{tag}_txt_B_layer.png'),
            'Text Paths')

    print(f'\nDone. Plots → {plots_dir}/')


if __name__ == '__main__':
    main()
