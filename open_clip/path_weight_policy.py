"""Path weighting policies for ProxyCLIP weighted path decomposition.

Each policy returns a dict {path_name: weight} where weight is either
  - a float  (global scalar weight)
  - a (B, N) tensor  (per-patch weight)

Usage:
    policy = PathWeightPolicy('bell', n_layers=11)
    weights = policy.compute_weights(paths, text_features)
    s = PathWeightPolicy.weighted_sum(paths, weights)
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F


def _get_path_keys(n_layers=11):
    keys = ['conv']
    for i in range(n_layers):
        keys += [f'Layer_{i}_attn', f'Layer_{i}_ffn']
    return keys


class PathWeightPolicy:
    POLICIES = ['uniform', 'bell', 'dual_bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive', 'spatial_variance', 'attn_boost_ffn_cut', 'multi_layer_fusion', 'measured_boost', 'locality_semantic_gap', 'multi_layer_fusion_lsg', 'dual_stream']

    def __init__(self, policy='uniform', n_layers=11, **kwargs):
        assert policy in self.POLICIES, f"Unknown policy: {policy}. Choose from {self.POLICIES}"
        self.policy = policy
        self.n_layers = n_layers
        self.kwargs = kwargs
        self._ablation_weights = None
        self.proj_fn = None  # callable: (B, ..., D_internal) → (B, ..., D_embed)

    # ──────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────

    def load_ablation_weights(self, ablation_dir):
        """Load 'only' mIoU from ablation results and use as weights (softmax-normalised)."""
        # Support both flat (ablation/only/) and nested (ablation_dir/only/) structures
        if os.path.isdir(os.path.join(ablation_dir, 'only')):
            only_dir = os.path.join(ablation_dir, 'only')
        else:
            only_dir = ablation_dir  # flat structure

        keys = _get_path_keys(self.n_layers)
        miou = {}
        for k in keys:
            result_file = os.path.join(only_dir, f'only_{k}', 'results.txt')
            miou[k] = 0.0
            if os.path.exists(result_file):
                with open(result_file) as f:
                    for line in f:
                        if line.startswith('mIoU'):
                            try:
                                miou[k] = float(line.split(':')[1].strip())
                            except Exception:
                                pass
                            break

        vals = torch.tensor([max(miou.get(k, 0.0), 0.0) for k in keys], dtype=torch.float32)
        # Softmax normalised, then scale so mean = 1 (preserves total signal)
        w = F.softmax(vals, dim=0) * len(keys)
        self._ablation_weights = {k: w[i].item() for i, k in enumerate(keys)}

    def compute_weights(self, paths, text_features=None):
        """Compute per-path weights.

        Args:
            paths: OrderedDict {name: tensor(B, N, C)}
            text_features: tensor(num_queries, D) or None

        Returns:
            dict {name: float | tensor(B, N)}
        """
        if self.policy == 'uniform':
            return {k: 1.0 for k in paths}
        elif self.policy == 'bell':
            return self._bell(paths)
        elif self.policy == 'ablation':
            return self._ablation(paths)
        elif self.policy == 'text_align':
            return self._text_align(paths, text_features)
        elif self.policy == 'discriminability':
            return self._discriminability(paths, text_features)
        elif self.policy == 'scale_adaptive':
            return self._scale_adaptive(paths)
        elif self.policy == 'dual_bell':
            return self._dual_bell(paths)
        elif self.policy == 'spatial_variance':
            return self._spatial_variance(paths)
        elif self.policy == 'attn_boost_ffn_cut':
            return self._attn_boost_ffn_cut(paths)
        elif self.policy == 'multi_layer_fusion':
            return self._multi_layer_fusion(paths)
        elif self.policy == 'measured_boost':
            return self._measured_boost(paths)
        elif self.policy == 'locality_semantic_gap':
            return self._locality_semantic_gap(paths)
        elif self.policy == 'multi_layer_fusion_lsg':
            return self._multi_layer_fusion_lsg(paths)
        elif self.policy == 'dual_stream':
            return self._dual_stream(paths)

    @staticmethod
    def weighted_sum(paths, weights):
        """Weighted sum over path contributions.

        Handles scalar, (B,) per-image, and (B, N) per-patch tensor weights.
        Does NOT normalise so scale is preserved.
        """
        result = None
        for k, delta in paths.items():
            w = weights.get(k, 1.0)
            if isinstance(w, torch.Tensor):
                if w.dim() == 1:          # (B,) per-image → broadcast to (B, 1, 1)
                    weighted = delta * w.view(-1, 1, 1).to(delta.dtype)
                else:                     # (B, N) per-patch → broadcast to (B, N, 1)
                    weighted = delta * w.unsqueeze(-1).to(delta.dtype)
            else:
                weighted = delta * w
            result = weighted if result is None else result + weighted
        return result

    # ──────────────────────────────────────────────────────
    # Policy implementations
    # ──────────────────────────────────────────────────────

    def _bell(self, paths):
        """Bell (Gaussian) curve centred slightly past the midpoint."""
        keys = list(paths.keys())
        n = len(keys)
        center = self.kwargs.get('bell_center', 0.6)
        sigma  = self.kwargs.get('bell_sigma',  0.3)
        return {
            k: math.exp(-((i / (n - 1) - center) ** 2) / (2 * sigma ** 2))
            for i, k in enumerate(keys)
        }

    def _dual_bell(self, paths):
        """Separate Gaussian curves for attn and ffn paths; conv gets its own weight.

        attn paths: center=attn_center, sigma=attn_sigma
        ffn  paths: center=ffn_center,  sigma=ffn_sigma
        conv path : weight=conv_weight  (default 1.0)

        Depth position i/(n-1) is computed over ALL paths so the same positional
        scale is used, but the Gaussian parameters differ by path type.

        dual_bell_additive=True switches to weight = 1.0 + boost * gaussian instead of
        weight = gaussian outright. Plain (non-additive) dual_bell can push weight
        near 0 far from the chosen center -- harmless in SC-CLIP's dual-branch design,
        but in PathCLIP's single weighted-sum branch a near-zero weight deletes that
        layer's signal outright (confirmed empirically: narrowing sigma to 0.2 collapsed
        VOC21 to 45.34, see multi_layer_fusion's additive fix for the same failure mode).
        Additive mode keeps every layer at >=1.0, only adding a bell-shaped boost on
        top, so attn/ffn can each get their own boost shape without ever zeroing a path.
          dual_bell_attn_boost : peak additive boost magnitude for attn paths (default 1.0).
          dual_bell_ffn_boost  : peak additive boost magnitude for ffn paths (default 1.0).
        """
        keys = list(paths.keys())
        n = len(keys)
        attn_c = self.kwargs.get('attn_center', 0.5)
        attn_s = self.kwargs.get('attn_sigma',  0.3)
        ffn_c  = self.kwargs.get('ffn_center',  0.6)
        ffn_s  = self.kwargs.get('ffn_sigma',   0.3)
        conv_w = self.kwargs.get('conv_weight',  1.0)
        additive = self.kwargs.get('dual_bell_additive', False)
        attn_boost = self.kwargs.get('dual_bell_attn_boost', 1.0)
        ffn_boost  = self.kwargs.get('dual_bell_ffn_boost', 1.0)
        weights = {}
        for i, k in enumerate(keys):
            depth = i / (n - 1)
            if k == 'conv':
                weights[k] = conv_w
            elif k.endswith('_attn'):
                g = math.exp(-((depth - attn_c) ** 2) / (2 * attn_s ** 2))
                weights[k] = (1.0 + attn_boost * g) if additive else g
            else:  # _ffn
                g = math.exp(-((depth - ffn_c) ** 2) / (2 * ffn_s ** 2))
                weights[k] = (1.0 + ffn_boost * g) if additive else g
        return weights

    def _attn_boost_ffn_cut(self, paths):
        """Asymmetric depth-shaping motivated by per-path Fourier/locality/text-align
        analysis (fourier_path_analysis.py): attn paths are the locally-coherent
        component (best AP at mid-late depth, but small scale at every depth vs ffn),
        while ffn paths only become text-aligned in the late layers (early ffn is both
        spatially incoherent and text-misaligned). Rather than a symmetric bell that
        also suppresses already-good late attn / late ffn, this ramps attn UP over
        [attn_boost_start, attn_boost_end] (peaking at attn_boost_peak) back down to a
        baseline of 1.0 (never below), and ramps ffn DOWN near depth 0 back up to a
        baseline of 1.0 by ffn_cut_end (never above) -- so late attn and late/mid ffn
        are left untouched at their natural (uniform) weight.
        """
        keys = list(paths.keys())
        n = len(keys)

        attn_boost = self.kwargs.get('attn_boost', 1.4)
        attn_start = self.kwargs.get('attn_boost_start', 0.0)
        attn_peak  = self.kwargs.get('attn_boost_peak', 0.3)
        attn_end   = self.kwargs.get('attn_boost_end', 0.65)
        ffn_cut    = self.kwargs.get('ffn_cut', 0.5)
        ffn_cut_end = self.kwargs.get('ffn_cut_end', 0.35)
        conv_w     = self.kwargs.get('conv_weight', 1.0)

        attn_xp = [attn_start, attn_peak, attn_end, 1.0]
        attn_fp = [1.0, attn_boost, 1.0, 1.0]
        ffn_xp  = [0.0, ffn_cut_end, 1.0]
        ffn_fp  = [ffn_cut, 1.0, 1.0]

        weights = {}
        for i, k in enumerate(keys):
            depth = i / (n - 1)
            if k == 'conv':
                weights[k] = conv_w
            elif k.endswith('_attn'):
                weights[k] = float(np.interp(depth, attn_xp, attn_fp))
            else:  # _ffn
                weights[k] = float(np.interp(depth, ffn_xp, ffn_fp))
        return weights

    def _multi_layer_fusion(self, paths):
        """SC-CLIP-style multi-layer feature fusion, expressed as telescoping weights
        over path deltas (mirrors SC-CLIP's exact_uniform: model.py:371-383, which
        re-derives add_uniform's sum(feats_list[ms:me]) from attn/ffn deltas).

        SC-CLIP sums the cumulative hidden state x_i (not the delta) for every
        block i in range(start_layer, end_layer) -- start inclusive, end EXCLUSIVE,
        i.e. python range semantics: fused = sum_{i=ms}^{me-1} x_i, where
        x_i = conv + sum_{j<=i} (attn_j + ffn_j). Expanding this sum, conv and any
        delta at layer j <= ms get the full window length (me - ms) as coefficient
        (they appear in every term), a delta at ms < j < me gets coefficient
        (me - j) (a linear ramp down to 1 at j == me-1), and a delta at j >= me is
        dropped entirely (weight 0).

        SC-CLIP feeds this as a SEPARATE branch added on top of a full-depth main
        branch (x = x + re_feats), so layers outside [ms, me) are never actually
        deleted -- they're still present via the main branch. PathCLIP has only a
        single weighted-sum branch, so a literal weight=0 outside the window
        deletes that signal entirely. Set additive=True to instead use
        weight = 1.0 (uniform baseline, nothing dropped) + telescoped coefficient,
        which reproduces SC-CLIP's "boost the [ms,me) window on top of everything"
        behaviour without ever zeroing out a layer.

        Extra knobs (all default to no-ops, reproducing the plain additive fusion):
          fusion_apply_to    : 'both'|'attn'|'ffn'|'none' -- which path TYPE gets the
                               telescoped window boost (the other type, or everything
                               when 'none', stays at its uniform baseline).
          attn_start_layer,
          attn_end_layer     : override [start_layer, end_layer) for attn paths only.
                               Falls back to start_layer/end_layer when unset, so attn
                               and ffn can be boosted over different depth windows
                               (e.g. attn windowed mid-depth, ffn windowed late) instead
                               of sharing one window.
          ffn_start_layer,
          ffn_end_layer      : same override, for ffn paths only.
          attn_scale         : global multiplier applied to every attn weight.
          attn_early_boost   : multiplier applied to attn at depth 0, ramping back to
                               1.0 by attn_early_boost_end (use >1.0 to boost early
                               attn paths specifically, on top of the fusion window).
          attn_early_boost_end : depth (0-1) where the attn_early_boost ramp recovers.
          ffn_scale          : global multiplier applied to every ffn weight.
          ffn_early_cut      : multiplier applied to ffn at depth 0, ramping back to
                               1.0 by ffn_early_cut_end (mirrors attn_boost_ffn_cut's
                               early-ffn suppression, layered on top of fusion).
          ffn_early_cut_end  : depth (0-1) where the ffn_early_cut ramp recovers.
          attn_region, attn_region_scale : multiply ONLY attn paths whose layer index
                               falls in 'early'|'mid'|'late' (n_layers split into three
                               roughly-equal thirds) by attn_region_scale. Lets a single
                               depth band be nudged instead of scaling all attn paths
                               uniformly (attn_scale).
          ffn_region, ffn_region_scale   : same, for ffn paths only.
          global_scale       : final multiplier applied to every weight.
        """
        def _region_bounds(n_layers):
            third = n_layers / 3.0
            early_hi = int(round(third)) - 1
            mid_hi = int(round(2 * third)) - 1
            return {'early': (0, early_hi), 'mid': (early_hi + 1, mid_hi), 'late': (mid_hi + 1, n_layers - 1),
                    'midlate': (early_hi + 1, n_layers - 1)}

        ms_default = self.kwargs.get('start_layer', 3)
        me_default = self.kwargs.get('end_layer', 10)
        ms_attn = self.kwargs.get('attn_start_layer')
        ms_attn = ms_default if ms_attn is None else ms_attn
        me_attn = self.kwargs.get('attn_end_layer')
        me_attn = me_default if me_attn is None else me_attn
        ms_ffn = self.kwargs.get('ffn_start_layer')
        ms_ffn = ms_default if ms_ffn is None else ms_ffn
        me_ffn = self.kwargs.get('ffn_end_layer')
        me_ffn = me_default if me_ffn is None else me_ffn

        additive = self.kwargs.get('fusion_additive', False)
        apply_to = self.kwargs.get('fusion_apply_to', 'both')
        attn_scale = self.kwargs.get('attn_scale', 1.0)
        attn_early_boost = self.kwargs.get('attn_early_boost', 1.0)
        attn_early_boost_end = self.kwargs.get('attn_early_boost_end', 0.35)
        ffn_scale = self.kwargs.get('ffn_scale', 1.0)
        ffn_early_cut = self.kwargs.get('ffn_early_cut', 1.0)
        ffn_early_cut_end = self.kwargs.get('ffn_early_cut_end', 0.35)
        attn_region = self.kwargs.get('attn_region')
        attn_region_scale = self.kwargs.get('attn_region_scale', 1.0)
        ffn_region = self.kwargs.get('ffn_region')
        ffn_region_scale = self.kwargs.get('ffn_region_scale', 1.0)
        global_scale = self.kwargs.get('global_scale', 1.0)

        region_bounds = _region_bounds(self.n_layers)
        keys = list(paths.keys())
        n = len(keys)
        window_attn = me_attn - ms_attn
        window_ffn = me_ffn - ms_ffn
        base = 1.0 if additive else 0.0
        weights = {}
        for i, k in enumerate(keys):
            if k == 'conv':
                c_sum, c_count = 0.0, 0
                if apply_to in ('both', 'attn'):
                    c_sum += window_attn; c_count += 1
                if apply_to in ('both', 'ffn'):
                    c_sum += window_ffn; c_count += 1
                w = base + (c_sum / c_count if c_count else 0.0)
            else:
                j = int(k.split('_')[1])
                is_attn = k.endswith('_attn')
                ms, me, window = (ms_attn, me_attn, window_attn) if is_attn else (ms_ffn, me_ffn, window_ffn)
                if j <= ms:
                    c_j = window
                elif j < me:
                    c_j = me - j
                else:
                    c_j = 0
                use_boost = (apply_to == 'both') or (apply_to == 'attn' and is_attn) or (apply_to == 'ffn' and not is_attn)
                w = base + (c_j if use_boost else 0)
                depth = i / (n - 1)
                if is_attn:
                    w *= attn_scale
                    if depth < attn_early_boost_end:
                        ramp = attn_early_boost + (1.0 - attn_early_boost) * (depth / attn_early_boost_end)
                        w *= ramp
                else:
                    w *= ffn_scale
                    if depth < ffn_early_cut_end:
                        ramp = ffn_early_cut + (1.0 - ffn_early_cut) * (depth / ffn_early_cut_end)
                        w *= ramp
                if is_attn and attn_region is not None:
                    lo, hi = region_bounds[attn_region]
                    if lo <= j <= hi:
                        w *= attn_region_scale
                if (not is_attn) and ffn_region is not None:
                    lo, hi = region_bounds[ffn_region]
                    if lo <= j <= hi:
                        w *= ffn_region_scale
            weights[k] = float(w) * global_scale
        return weights

    def _measured_boost(self, paths):
        """Boost each path in proportion to its OWN measured per-path metric from
        fourier_path_analysis.py's path_metrics.json (real numbers, not a guessed
        curve shape):
          attn paths -> boosted by their measured locality_ap (self-similarity vs
                        GT same-class AP). attn's locality is decent everywhere and
                        clearly better mid-to-late, so this naturally peaks there.
          ffn  paths -> boosted by their measured text_align (MaskCLIP zero-shot
                        pixel acc). ffn's text-alignment is heavily concentrated in
                        the last 2-3 layers (e.g. Layer_10_ffn=0.53 vs Layer_0_ffn
                        =0.04), so this naturally produces a sharp late-ffn boost
                        instead of a hand-tuned bell.
        Both metrics are min-max normalised to [0, 1] within their own path type,
        then weight = 1.0 + k * normalized_metric -- additive on top of uniform, so
        nothing is ever pushed below the baseline (the same lesson learned from
        multi_layer_fusion: cutting weak paths showed ~0 effect, only boosting
        strong paths moved mIoU).
        """
        metrics_path = self.kwargs.get('metrics_path') or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..',
            'outputs', 'fourier_path_analysis', 'path_metrics.json')
        with open(metrics_path) as f:
            m = json.load(f)
        mkeys = m['path_keys']
        loc = dict(zip(mkeys, m['locality_ap']))
        txt = dict(zip(mkeys, m['text_align']))

        k_attn = self.kwargs.get('measured_k_attn', 1.0)
        k_ffn  = self.kwargs.get('measured_k_ffn', 1.0)

        attn_vals = np.array([loc[k] for k in mkeys if k.endswith('_attn')])
        ffn_vals  = np.array([txt[k] for k in mkeys if k.endswith('_ffn')])
        a_lo, a_hi = attn_vals.min(), attn_vals.max()
        f_lo, f_hi = ffn_vals.min(), ffn_vals.max()

        weights = {}
        for k in paths:
            if k == 'conv':
                weights[k] = 1.0
            elif k.endswith('_attn'):
                norm = (loc[k] - a_lo) / (a_hi - a_lo + 1e-8)
                weights[k] = 1.0 + k_attn * norm
            else:
                norm = (txt[k] - f_lo) / (f_hi - f_lo + 1e-8)
                weights[k] = 1.0 + k_ffn * norm
        return weights

    def _ablation(self, paths):
        """Weights derived from ablation 'only' mIoU scores."""
        if self._ablation_weights is None:
            return {k: 1.0 for k in paths}
        return {k: self._ablation_weights.get(k, 1.0) for k in paths}

    def _text_align(self, paths, text_features):
        """Per-image: max cosine similarity between pooled path delta and text.

        text_align_additive=True switches to weight = 1.0 + boost * sim instead of
        weight = sim outright. Plain mode sets weight directly to a cosine similarity
        (typically << 1), which shrinks every path non-uniformly and can collapse the
        single weighted-sum branch (confirmed empirically: VOC21 16.43 / Cityscapes 15.58).
        Additive mode keeps every path at >=1.0, only adding a similarity-proportional
        boost on top, mirroring multi_layer_fusion's additive fix for the same failure mode.
          text_align_boost : peak additive boost magnitude (additive mode only). Default 1.0.
        """
        if text_features is None:
            return {k: 1.0 for k in paths}
        additive = self.kwargs.get('text_align_additive', False)
        boost = self.kwargs.get('text_align_boost', 1.0)
        t = F.normalize(text_features.float(), dim=-1)   # (Q, D_embed)
        embed_dim = t.shape[-1]
        weights = {}
        for k, delta in paths.items():
            pooled = delta.float().mean(dim=1)            # (B, D_internal)
            if self.proj_fn is not None and pooled.shape[-1] != embed_dim:
                pooled = self.proj_fn(pooled)             # (B, D_embed)
            pooled = F.normalize(pooled, dim=-1)
            sim = (pooled @ t.T).max(dim=-1).values       # (B,)
            raw = max(sim.mean().item(), 0.0)
            weights[k] = (1.0 + boost * raw) if additive else raw
        return weights

    def _discriminability(self, paths, text_features):
        """Per-patch: gap between max-class and mean-class cosine similarity.

        discriminability_additive=True switches to weight = 1.0 + boost * gap instead
        of weight = gap outright (gap floored at 0 → many patches got weight ~0 outright,
        deleting that path's signal for those patches in PathCLIP's single weighted-sum
        branch; confirmed empirically: VOC21 45.48 / Cityscapes 37.33, both below uniform).
        Additive mode keeps every patch at >=1.0, only adding a gap-proportional boost.
          discriminability_boost : peak additive boost magnitude (additive mode only). Default 1.0.
        """
        if text_features is None:
            return {k: 1.0 for k in paths}
        additive = self.kwargs.get('discriminability_additive', False)
        boost = self.kwargs.get('discriminability_boost', 1.0)
        t = F.normalize(text_features.float(), dim=-1)   # (Q, D_embed)
        embed_dim = t.shape[-1]
        weights = {}
        for k, delta in paths.items():
            d = delta.float()                             # (B, N, D_internal)
            if self.proj_fn is not None and d.shape[-1] != embed_dim:
                d = self.proj_fn(d)                       # (B, N, D_embed)
            d = F.normalize(d, dim=-1)
            sim = torch.einsum('bnd,qd->bnq', d, t)      # (B, N, Q)
            gap = (sim.max(dim=-1).values - sim.mean(dim=-1)).clamp(min=0.0)  # (B, N)
            weights[k] = (1.0 + boost * gap) if additive else gap
        return weights

    def _spatial_variance(self, paths):
        """Per-image weight proportional to spatial variance of each path delta.

        w_i^type = sqrt( Var_patch(δ_i^type) ), normalised so mean weight = 1.

        Highlights:
          - early paths  (low spatial variance → spatially uniform)
          - attn vs FFN when attention is degenerate  (low attn variance)
        sqrt dampens the extreme dynamic range (e.g. EVA02 Layer_10_ffn ≫ early).

        spatial_variance_additive=True switches to weight = 1.0 + boost *
        max(stack - 1, 0) instead of weight = stack outright. Plain mode only
        normalises the MEAN to 1 across paths, so below-average paths can still sit
        near 0 and get deleted outright in PathCLIP's single weighted-sum branch
        (confirmed empirically: VOC21 58.60 / Cityscapes 36.46, both below uniform).
        Additive mode floors every path at 1.0 and only boosts above-average paths,
        instead of also suppressing below-average ones.
          spatial_variance_boost : peak additive boost magnitude (additive mode only). Default 1.0.
        """
        keys = list(paths.keys())
        additive = self.kwargs.get('spatial_variance_additive', False)
        boost = self.kwargs.get('spatial_variance_boost', 1.0)
        # Raw spatial variance: (B,) per path
        raw = []
        for k in keys:
            delta = paths[k]                           # (B, N, C)
            var = delta.float().var(dim=1).mean(dim=-1).clamp(min=1e-8)  # (B,)
            raw.append(var)

        stack = torch.stack(raw, dim=0)                # (n_paths, B)
        stack = stack.sqrt()                           # dampen extreme ratios
        # Normalise per image: mean weight across paths = 1
        stack = stack / (stack.mean(dim=0, keepdim=True) + 1e-8)

        if additive:
            stack = 1.0 + boost * (stack - 1.0).clamp(min=0.0)

        return {k: stack[i] for i, k in enumerate(keys)}

    def _naive_layer_sum(self, paths):
        """Naive multi-layer FEATURE ensemble (not path decomposition).

        Mimics: combined = x_last + sum_{i=start}^{end} x_i
        where x_i is the cumulative residual-stream hidden state after layer i
        (i.e. the literal layer feature, NOT the incremental attn/ffn delta).

        Since x_i = conv + sum_{j<=i} (attn_j + ffn_j), this naive feature-sum
        reduces to a closed-form per-layer path weight (attn_j and ffn_j always
        share the same weight, since raw features don't distinguish sub-paths):
            w_conv = 1 + (end - start + 1)
            w_j    = 1 + c_j,   c_j = #{i in [start, end] : i >= j}
        This weighting is depth-ANTI-monotonic by construction: early layers
        (j <= start) are counted (end-start+1) extra times, late layers decay
        to 1. It's the "naive ProxyCLIP" baseline this project's fine-grained
        path weighting (bell / dual_bell) is meant to beat.
        """
        keys = list(paths.keys())
        n_layers = self.n_layers
        start = int(self.kwargs.get('layer_sum_start', 4))
        end   = int(self.kwargs.get('layer_sum_end', n_layers - 1))

        weights = {'conv': 1.0 + (end - start + 1)}
        for j in range(n_layers):
            if j <= start:
                c_j = end - start + 1
            elif j <= end:
                c_j = end - j + 1
            else:
                c_j = 0
            w = 1.0 + c_j
            weights[f'Layer_{j}_attn'] = w
            weights[f'Layer_{j}_ffn']  = w
        return {k: weights.get(k, 1.0) for k in keys}

    def _scale_adaptive(self, paths):
        """Per-patch scale-adaptive: cluster size from a middle reference path.

        Small cluster (small object) → upweight middle paths.
        Large cluster (large object) → upweight late paths.
        """
        keys = list(paths.keys())
        n = len(keys)

        # Pick middle path as reference for clustering
        ref_key = keys[int(n * self.kwargs.get('ref_depth', 0.5))]
        ref = F.normalize(paths[ref_key].float(), dim=-1)  # (B, N, C)
        B, N, _ = ref.shape

        # Per-patch cluster size: # patches with cosine sim > threshold
        sim_mat = torch.bmm(ref, ref.transpose(1, 2))      # (B, N, N)
        theta = self.kwargs.get('cluster_threshold', 0.5)
        alpha = (sim_mat > theta).float().sum(dim=-1) / N  # (B, N) ∈ [0,1]

        lam = self.kwargs.get('lambda_scale', 1.0)
        weights = {}
        for i, k in enumerate(keys):
            depth = i / (n - 1)
            if 0.3 <= depth <= 0.7:   # middle paths
                w = 1.0 + lam * (1.0 - alpha)   # (B, N): small obj → high weight
            elif depth > 0.7:          # late paths
                w = 1.0 + lam * alpha            # (B, N): large obj → high weight
            else:                      # early paths
                w = torch.ones(B, N, device=ref.device)
            weights[k] = w
        return weights

    def _locality_semantic_gap(self, paths):
        """Per-patch boost where attn's locality signal and ffn's semantic signal disagree.

        attn paths encode spatial locality (nearby/similar patches under attn = a
        locally coherent region); ffn paths encode semantic differentiation. For each
        patch, self-similarity under the layer-averaged attn delta measures how
        "locally redundant" it is; self-similarity under the layer-averaged ffn delta
        measures how "semantically redundant" it is. A large gap between the two means
        the patch is locality-coherent but semantically distinct (or vice versa) --
        exactly the boundary/small-object case path ensembling should reinforce harder.

        avg_attn = mean over all *_attn paths;  avg_ffn = mean over all *_ffn paths.
        selfsim_type[n] = mean cosine similarity of patch n to every OTHER patch m,
        computed separately for avg_attn and avg_ffn.
        gap[n] = |selfsim_attn[n] - selfsim_ffn[n]|  (B, N), in [0, 2].

        At every patch, ALL attn paths get boosted by kappa_attn * gap (reinforcing
        locality where the two signals disagree) and ALL ffn paths get boosted by
        kappa_ffn * gap (reinforcing semantics) -- weight = 1.0 + kappa * gap, so no
        path ever drops below the uniform baseline. conv stays at 1.0.
          lsg_kappa_attn : peak per-patch boost magnitude for attn paths. Default 1.0.
          lsg_kappa_ffn  : peak per-patch boost magnitude for ffn paths. Default 1.0.
        """
        kappa_attn = self.kwargs.get('lsg_kappa_attn', 1.0)
        kappa_ffn = self.kwargs.get('lsg_kappa_ffn', 1.0)
        gap = self._selfsim_gap(paths)  # (B, N)

        weights = {}
        for k in paths:
            if k.endswith('_attn'):
                weights[k] = 1.0 + kappa_attn * gap
            elif k.endswith('_ffn'):
                weights[k] = 1.0 + kappa_ffn * gap
            else:
                weights[k] = 1.0
        return weights

    def _selfsim_gap(self, paths):
        """Per-patch |selfsim_attn - selfsim_ffn|, shared by locality_semantic_gap
        and multi_layer_fusion_lsg. See _locality_semantic_gap for the derivation."""
        attn_keys = [k for k in paths if k.endswith('_attn')]
        ffn_keys = [k for k in paths if k.endswith('_ffn')]

        def _selfsim(keys):
            avg = torch.stack([paths[k].float() for k in keys], dim=0).mean(dim=0)  # (B, N, C)
            avg = F.normalize(avg, dim=-1)
            sim_mat = torch.bmm(avg, avg.transpose(1, 2))   # (B, N, N), diag == 1
            N = sim_mat.shape[-1]
            return (sim_mat.sum(dim=-1) - 1.0) / max(N - 1, 1)  # (B, N), self excluded

        selfsim_attn = _selfsim(attn_keys)
        selfsim_ffn = _selfsim(ffn_keys)
        return (selfsim_attn - selfsim_ffn).abs()

    def _multi_layer_fusion_lsg(self, paths):
        """multi_layer_fusion's depth shape as the floor, with the per-patch
        locality/semantic self-sim gap (see _locality_semantic_gap) layered on top
        instead of a flat 1.0 floor.

        weight[k] = depth_weight[k] + kappa_type * gap[patch]

        depth_weight[k] comes from _multi_layer_fusion using the SAME start_layer/
        end_layer/fusion_additive/... knobs (defaults reproduce window_late: 6, 11,
        additive=True), so the proven per-layer shape is preserved exactly for
        low-gap patches. Patches where attn's locality signal and ffn's semantic
        signal disagree get an extra boost on top of that depth floor -- testing
        whether the per-patch content-adaptive signal helps once it's stacked on the
        depth shape that's actually been shown to carry the real signal, rather than
        on a flat uniform floor (locality_semantic_gap alone landed at 61.11/38.03,
        barely above the uniform baseline -- this checks whether the same boost adds
        anything once window_late's shape is already doing the heavy lifting).
          lsg_kappa_attn, lsg_kappa_ffn : same knobs as locality_semantic_gap.
        """
        depth_weights = self._multi_layer_fusion(paths)
        kappa_attn = self.kwargs.get('lsg_kappa_attn', 1.0)
        kappa_ffn = self.kwargs.get('lsg_kappa_ffn', 1.0)
        gap = self._selfsim_gap(paths)  # (B, N)

        weights = {}
        for k in paths:
            base = depth_weights[k]
            if k.endswith('_attn'):
                weights[k] = base + kappa_attn * gap
            elif k.endswith('_ffn'):
                weights[k] = base + kappa_ffn * gap
            else:
                weights[k] = base
        return weights

    def _dual_stream(self, paths):
        """Attn and FFN have completely independent depth profiles, each described by
        a window shape plus an optional tail suppression.

        Weight formula per layer j:
            attn_j = (1 + window_coeff(j, attn_start, attn_end))
                     * (attn_tail_scale  if j >= attn_tail_start  else 1.0)
            ffn_j  = (1 + window_coeff(j, ffn_start,  ffn_end))
                     * (ffn_tail_scale   if j >= ffn_tail_start   else 1.0)

        Window formula (same as _multi_layer_fusion additive mode):
            c_j = (end - start)   if j <= start   ← plateau
            c_j = (end - j)       if start < j < end  ← linear ramp down
            c_j = 0               if j >= end

        With start=6, end=11 this gives the "window_late" shape:
            j=0-6: 6.0,  j=7: 5.0,  j=8: 4.0,  j=9: 3.0,  j=10: 2.0

        Tail suppression multiplies layers from attn_tail_start onward by
        attn_tail_scale. Setting attn_tail_start=4, attn_tail_scale=0.80
        exactly reproduces the attn_midlate_20 weight profile (best joint
        result to date: VOC=63.56, City=41.88).

        Parameters (passed via kwargs / CLI):
            attn_start_layer  (int,   default 6)   : attn window start (ms)
            attn_end_layer    (int,   default 11)   : attn window end   (me)
            attn_tail_start   (int,   default n_layers=no suppress) : layer from which tail suppression begins
            attn_tail_scale   (float, default 1.0)                  : multiplier for j >= attn_tail_start
            attn_head_end     (int,   default 0=no suppress)        : layer up to which head suppression applies (j < attn_head_end)
            attn_head_scale   (float, default 1.0)                  : multiplier for j < attn_head_end
            ffn_start_layer   (int,   default 6)
            ffn_end_layer     (int,   default 11)
            ffn_tail_start    (int,   default n_layers=no suppress)
            ffn_tail_scale    (float, default 1.0)
            ffn_head_end      (int,   default 0=no suppress)        : layer up to which early FFN suppression applies (j < ffn_head_end)
            ffn_head_scale    (float, default 1.0)                  : multiplier for j < ffn_head_end
            attn_last_scale   (float, default 1.0)                  : extra multiplier applied ONLY to j == n_layers-1 attn (stacks on top of tail_scale)
            ffn_last_scale    (float, default 1.0)                  : same for ffn last layer
            attn_ramp_start   (int,   default None=use window mode) : if set, replaces attn window+tail with a linear ramp:
                                                                        j < ramp_start  → attn_plateau_weight
                                                                        j in [ramp_start, n-1] → linearly from attn_ramp_hi to attn_ramp_lo
            attn_plateau_weight (float, default 6.0)
            attn_ramp_hi      (float, default 4.8) : attn weight at j = attn_ramp_start
            attn_ramp_lo      (float, default 0.3) : attn weight at j = n_layers-1
            conv_weight       (float, default 1 + ffn_end - ffn_start)
        """
        n = self.n_layers
        _attn_ms = self.kwargs.get('attn_start_layer'); attn_ms = 6  if _attn_ms is None else int(_attn_ms)
        _attn_me = self.kwargs.get('attn_end_layer');   attn_me = 11 if _attn_me is None else int(_attn_me)
        _ats = self.kwargs.get('attn_tail_start'); attn_tail_start = n if _ats is None else int(_ats)
        attn_tail_scale = float(self.kwargs.get('attn_tail_scale', 1.0))
        _ahe = self.kwargs.get('attn_head_end');   attn_head_end   = 0 if _ahe is None else int(_ahe)
        attn_head_scale = float(self.kwargs.get('attn_head_scale', 1.0))
        attn_last_scale = float(self.kwargs.get('attn_last_scale', 1.0))

        _ffn_ms = self.kwargs.get('ffn_start_layer');   ffn_ms  = 6  if _ffn_ms is None else int(_ffn_ms)
        _ffn_me = self.kwargs.get('ffn_end_layer');     ffn_me  = 11 if _ffn_me is None else int(_ffn_me)
        _fts = self.kwargs.get('ffn_tail_start');  ffn_tail_start  = n if _fts is None else int(_fts)
        ffn_tail_scale  = float(self.kwargs.get('ffn_tail_scale',  1.0))
        _fhe = self.kwargs.get('ffn_head_end');    ffn_head_end    = 0 if _fhe is None else int(_fhe)
        ffn_head_scale  = float(self.kwargs.get('ffn_head_scale',  1.0))
        ffn_last_scale  = float(self.kwargs.get('ffn_last_scale',  1.0))

        # Linear ramp mode for attn: plateau → linear decrease to near-zero.
        # Completely replaces window+tail logic when attn_ramp_start is set.
        _arp = self.kwargs.get('attn_ramp_start')
        attn_ramp_start = None if _arp is None else int(_arp)
        attn_plateau_weight = float(self.kwargs.get('attn_plateau_weight', 6.0))
        attn_ramp_hi = float(self.kwargs.get('attn_ramp_hi', 4.8))
        attn_ramp_lo = float(self.kwargs.get('attn_ramp_lo', 0.3))

        # ds_conv_weight overrides; fall back to ffn window height (matches mlf convention).
        # Deliberately NOT using 'conv_weight' kwarg — that defaults to 1.0 in eval.py's
        # argparse and would silently override our desired 6.0 default.
        _dcw = self.kwargs.get('ds_conv_weight')
        conv_w = (1.0 + (ffn_me - ffn_ms)) if _dcw is None else float(_dcw)

        def window_coeff(j, ms, me):
            if j <= ms:
                return me - ms
            elif j < me:
                return me - j
            else:
                return 0

        def attn_ramp_weight(j):
            if j < attn_ramp_start:
                return attn_plateau_weight
            span = max(1, n - 1 - attn_ramp_start)
            t = (j - attn_ramp_start) / span
            return attn_ramp_hi + (attn_ramp_lo - attn_ramp_hi) * t

        weights = {}
        for k in paths:
            if k == 'conv':
                weights[k] = conv_w
            else:
                j = int(k.split('_')[1])
                if k.endswith('_attn'):
                    if attn_ramp_start is not None:
                        w = attn_ramp_weight(j)
                    else:
                        w = 1.0 + window_coeff(j, attn_ms, attn_me)
                        if j >= attn_tail_start:
                            w *= attn_tail_scale
                        if j < attn_head_end:
                            w *= attn_head_scale
                        if j == n - 1:
                            w *= attn_last_scale
                else:
                    w = 1.0 + window_coeff(j, ffn_ms, ffn_me)
                    if j >= ffn_tail_start:
                        w *= ffn_tail_scale
                    if j < ffn_head_end:
                        w *= ffn_head_scale
                    if j == n - 1:
                        w *= ffn_last_scale
                weights[k] = float(w)
        return weights
