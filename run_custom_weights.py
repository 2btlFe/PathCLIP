#!/usr/bin/env python3
"""
Edit the weight arrays below, then just run:  python run_custom_weights.py

For each dataset in DATASETS this runs 1) visual-only 2) text-only 3) visual+text,
using the new `--weight-policy custom` / `--visual-custom-weights` / `--text-custom-weights`
flags on eval.py (raw hand-picked weights, no formula/policy in between -- same idea as
the EVA-CLIP repo's visual_custom_weights/text_custom_weights, ported to this repo).

Backbone / config table (see CFG_PREFIX below):
  vitb16 (openai)   -> cfg_{ds}.py               (default, no override needed)
  vitb16_openclip   -> cfg_{ds}_openclip_b16.py
  vitb16_metaclip   -> cfg_{ds}_metaclip_b16.py
  vitl14            -> cfg_{ds}_vitl14.py
  vith14            -> vith_proxyclip_config/cfg_{ds}.py
"""
import os
import json
import subprocess

# ─── EDIT THESE ──────────────────────────────────────────────────────────────
# Visual path weights. ATTN_WEIGHT/FFN_WEIGHT must have one entry per visual
# layer (11 for ViT-B/16, 23 for ViT-L/14, 31 for ViT-H/14).
# "attn 유지 + ffn 억제, 마지막 두 층(9,10)만 예외" -- based on the inter-path
# interaction analysis: attn carries locality and ffn erodes it in every ViT-Base
# backbone, but Layer_9_ffn/Layer_10_ffn are also the biggest text-align synergy
# pair, so they're boosted instead of suppressed like the rest of ffn. conv kept
# low since conv+attn is the worst anti-synergy pair for locality in all 4 models.
CONV_WEIGHT = 0.42
ATTN_WEIGHT = [1.0] * 11
FFN_WEIGHT  = [0.4] * 9 + [1.3, 1.3]

# Text path weights: only keys you list are overridden, everything else defaults to 1.0.
TEXT_WEIGHTS = {f'Layer_{i}_ffn': 0.0 for i in range(10)}   # layers 0-9 suppressed

DATASETS = ['voc21']    # quick check first; expand to the other 7 once this looks good

CFG_PREFIX = '_metaclip_b16'          # '', '_openclip_b16', '_metaclip_b16', '_vitl14'; vith14 handled separately below
CFG_DIR = 'configs'      # use 'configs/vith_proxyclip_config' for vith14
ATTN_TYPE = 'maskedclip'
GPU = 0
WORK_DIR_ROOT = 'work_logs/custom_weights'
RUN_VISUAL_ONLY = True
RUN_TEXT_ONLY = False
RUN_VISUAL_AND_TEXT = False
# ──────────────────────────────────────────────────────────────────────────────


def visual_weight_list():
    """[conv, Layer_0_attn, Layer_0_ffn, Layer_1_attn, Layer_1_ffn, ...] -- positional,
    must match path order exactly (see PathWeightPolicy._custom)."""
    assert len(ATTN_WEIGHT) == len(FFN_WEIGHT), 'ATTN_WEIGHT and FFN_WEIGHT must be the same length'
    w = [CONV_WEIGHT]
    for a, f in zip(ATTN_WEIGHT, FFN_WEIGHT):
        w += [a, f]
    return w


def run(cfg_path, extra_args, work_dir):
    cmd = ['python', 'eval.py', '--config', cfg_path, '--attn-type', ATTN_TYPE,
           '--work-dir', work_dir] + extra_args
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU))
    print('>>>', ' '.join(cmd))
    subprocess.run(cmd, env=env, check=True)


def main():
    visual_w = json.dumps(visual_weight_list())
    text_w = json.dumps(TEXT_WEIGHTS)

    for ds in DATASETS:
        cfg = os.path.join(CFG_DIR, f'cfg_{ds}{CFG_PREFIX}.py')

        if RUN_VISUAL_ONLY:
            run(cfg,
                ['--weight-policy', 'custom', '--visual-custom-weights', visual_w],
                f'{WORK_DIR_ROOT}/{ds}_visual')

        if RUN_TEXT_ONLY:
            run(cfg,
                ['--text-custom-weights', text_w],
                f'{WORK_DIR_ROOT}/{ds}_text')

        if RUN_VISUAL_AND_TEXT:
            run(cfg,
                ['--weight-policy', 'custom', '--visual-custom-weights', visual_w,
                 '--text-custom-weights', text_w],
                f'{WORK_DIR_ROOT}/{ds}_visual_text')


if __name__ == '__main__':
    main()
