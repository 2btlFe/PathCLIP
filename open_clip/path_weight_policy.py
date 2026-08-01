import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import ipdb


def _get_path_keys(n_layers=11):
    keys = ['conv']
    for i in range(n_layers):
        keys += [f'Layer_{i}_attn', f'Layer_{i}_ffn']
    return keys


class PathWeightPolicy:
    POLICIES = ['uniform', 'bell', 'dual_bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive', 'spatial_variance', 'attn_boost_ffn_cut', 'multi_layer_fusion', 'measured_boost', 'locality_semantic_gap', 'multi_layer_fusion_lsg', 'dual_stream', 'cls_attn_routing', 'custom']

    def __init__(self, policy='uniform', n_layers=11, **kwargs):
        assert policy in self.POLICIES, f"Unknown policy: {policy}. Choose from {self.POLICIES}"
        self.policy = policy
        self.n_layers = n_layers
        self.kwargs = kwargs
        self._ablation_weights = None
        self.proj_fn = None

    # ──────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────

    def load_ablation_weights(self, ablation_dir):
        """Load 'only' mIoU from ablation results and use as weights (softmax-normalised)."""
        if os.path.isdir(os.path.join(ablation_dir, 'only')):
            only_dir = os.path.join(ablation_dir, 'only')
        else:
            only_dir = ablation_dir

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
        w = F.softmax(vals, dim=0) * len(keys)
        self._ablation_weights = {k: w[i].item() for i, k in enumerate(keys)}

    def compute_weights(self, paths, text_features=None, cls_attn=None):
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
        elif self.policy == 'cls_attn_routing':
            return self._cls_attn_routing(paths, cls_attn)
        elif self.policy == 'custom':
            return self._custom(paths)

    @staticmethod
    def weighted_sum(paths, weights):
        """Weighted sum over path contributions (LND format). Does not normalise."""
        result = None
        for k, delta in paths.items():
            w = weights.get(k, 1.0)
            if isinstance(w, torch.Tensor):
                if w.dim() == 1:          # (B,) per-image
                    weighted = delta * w.unsqueeze(0).unsqueeze(-1).to(delta.dtype)
                else:                     # (B, N) per-patch
                    B_sz, N = w.shape
                    cls_w = torch.ones(B_sz, 1, device=w.device, dtype=w.dtype)
                    w_full = torch.cat([cls_w, w], dim=1)          # (B, L)
                    weighted = delta * w_full.permute(1, 0).unsqueeze(-1).to(delta.dtype)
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
        """Separate Gaussian curves for attn and ffn paths; conv gets its own weight."""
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
        """Depth-shaped weighting: ramp attn up mid-depth, ramp early ffn down."""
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
        """SC-CLIP-style multi-layer feature fusion via telescoping path delta weights."""
        def _region_bounds(n_layers):
            third = n_layers / 3.0
            early_hi = int(round(third)) - 1
            mid_hi = int(round(2 * third)) - 1
            return {'early': (0, early_hi), 'mid': (early_hi + 1, mid_hi), 'late': (mid_hi + 1, n_layers - 1),
                    'midlate': (early_hi + 1, n_layers - 1),
                    'verylate': (max(n_layers - 2, mid_hi + 1), n_layers - 1),
                    'verylate3': (max(n_layers - 3, mid_hi + 1), n_layers - 1)}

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
        """Boost each path by its measured locality_ap (attn) or text_align (ffn) metric."""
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
        """Per-image weight by cosine similarity between pooled path delta and text."""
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
                pooled = self.proj_fn(pooled)
            pooled = F.normalize(pooled, dim=-1)
            sim = (pooled @ t.T).max(dim=-1).values       # (B,)
            raw = max(sim.mean().item(), 0.0)
            weights[k] = (1.0 + boost * raw) if additive else raw
        return weights

    def _discriminability(self, paths, text_features):
        """Per-patch weight by max-vs-mean class cosine similarity gap."""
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
                d = self.proj_fn(d)
            d = F.normalize(d, dim=-1)
            sim = torch.einsum('bnd,qd->bnq', d, t)      # (B, N, Q)
            gap = (sim.max(dim=-1).values - sim.mean(dim=-1)).clamp(min=0.0)  # (B, N)
            weights[k] = (1.0 + boost * gap) if additive else gap
        return weights

    def _spatial_variance(self, paths):
        """Per-image weight proportional to sqrt of spatial variance of each path delta."""
        keys = list(paths.keys())
        additive = self.kwargs.get('spatial_variance_additive', False)
        boost = self.kwargs.get('spatial_variance_boost', 1.0)
        raw = []
        for k in keys:
            delta = paths[k]                           # (B, N, C)
            var = delta.float().var(dim=1).mean(dim=-1).clamp(min=1e-8)  # (B,)
            raw.append(var)

        stack = torch.stack(raw, dim=0)                # (n_paths, B)
        stack = stack.sqrt()
        stack = stack / (stack.mean(dim=0, keepdim=True) + 1e-8)

        if additive:
            stack = 1.0 + boost * (stack - 1.0).clamp(min=0.0)

        return {k: stack[i] for i, k in enumerate(keys)}

    def _naive_layer_sum(self, paths):
        """Naive multi-layer feature ensemble expressed as closed-form path weights."""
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
        """Per-patch scale-adaptive weighting based on cluster size from a reference path."""
        keys = list(paths.keys())
        n = len(keys)

        ref_key = keys[int(n * self.kwargs.get('ref_depth', 0.5))]
        ref = F.normalize(paths[ref_key].float(), dim=-1)  # (B, N, C)
        B, N, _ = ref.shape

        sim_mat = torch.bmm(ref, ref.transpose(1, 2))      # (B, N, N)
        theta = self.kwargs.get('cluster_threshold', 0.5)
        alpha = (sim_mat > theta).float().sum(dim=-1) / N  # (B, N) ∈ [0,1]

        lam = self.kwargs.get('lambda_scale', 1.0)
        weights = {}
        for i, k in enumerate(keys):
            depth = i / (n - 1)
            if 0.3 <= depth <= 0.7:
                w = 1.0 + lam * (1.0 - alpha)
            elif depth > 0.7:
                w = 1.0 + lam * alpha
            else:
                w = torch.ones(B, N, device=ref.device)
            weights[k] = w
        return weights

    def _locality_semantic_gap(self, paths):
        """Per-patch boost where attn locality and ffn semantic signals disagree."""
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
        """Per-patch |selfsim_attn - selfsim_ffn|."""
        attn_keys = [k for k in paths if k.endswith('_attn')]
        ffn_keys = [k for k in paths if k.endswith('_ffn')]

        def _selfsim(keys):
            avg = torch.stack([paths[k].float() for k in keys], dim=0).mean(dim=0)  # (B, N, C)
            avg = F.normalize(avg, dim=-1)
            sim_mat = torch.bmm(avg, avg.transpose(1, 2))   # (B, N, N)
            N = sim_mat.shape[-1]
            return (sim_mat.sum(dim=-1) - 1.0) / max(N - 1, 1)  # (B, N)

        selfsim_attn = _selfsim(attn_keys)
        selfsim_ffn = _selfsim(ffn_keys)
        return (selfsim_attn - selfsim_ffn).abs()

    def _multi_layer_fusion_lsg(self, paths):
        """multi_layer_fusion depth weights with per-patch locality/semantic gap layered on top."""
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

    def _cls_attn_routing(self, paths, cls_attn):
        """Per-patch suppression of late paths guided by mid-layer CLS attention."""
        if cls_attn is None:
            n = self.n_layers
            wl_start = self.kwargs.get('car_wl_start', 6)
            wl_end   = self.kwargs.get('car_wl_end',   11)
            window = wl_end - wl_start
            weights = {}
            for k in paths:
                if k == 'conv':
                    weights[k] = 1.0 + window
                else:
                    j = int(k.split('_')[1])
                    c_j = window if j <= wl_start else (wl_end - j if j < wl_end else 0)
                    weights[k] = 1.0 + c_j
            return weights

        late_start = self.kwargs.get('car_late_start', 8)
        alpha      = self.kwargs.get('car_alpha',      0.3)
        target     = self.kwargs.get('car_target',     'attn')
        wl_start   = self.kwargs.get('car_wl_start',   6)
        wl_end     = self.kwargs.get('car_wl_end',     11)
        window = wl_end - wl_start

        car_normalize = self.kwargs.get('car_normalize', 'rank')
        B_sz, N = cls_attn.shape

        if car_normalize == 'binary':
            attn_norm = cls_attn.to(cls_attn.dtype)
        elif car_normalize == 'rank':
            ranks = cls_attn.argsort(dim=-1).argsort(dim=-1).float()
            attn_norm = (ranks / max(N - 1, 1)).to(cls_attn.dtype)
        elif car_normalize == 'relative':
            mean_attn = cls_attn.mean(dim=-1, keepdim=True)
            clamp_val = self.kwargs.get('car_norm_clip', 3.0)
            attn_rel  = cls_attn / (mean_attn + 1e-8)
            attn_norm = (attn_rel.clamp(max=clamp_val) / clamp_val).to(cls_attn.dtype)
        else:  # 'minmax'
            attn_min   = cls_attn.min(dim=-1, keepdim=True).values
            attn_max   = cls_attn.max(dim=-1, keepdim=True).values
            attn_range = attn_max - attn_min
            attn_norm  = torch.where(
                attn_range > 1e-4,
                (cls_attn - attn_min) / attn_range,
                torch.zeros_like(cls_attn),
            ).to(cls_attn.dtype)

        per_patch_scale = 1.0 - (1.0 - alpha) * attn_norm  # (B, N)

        weights = {}
        for k in paths:
            if k == 'conv':
                weights[k] = float(1.0 + window)
                continue
            j = int(k.split('_')[1])
            c_j = window if j <= wl_start else (wl_end - j if j < wl_end else 0)
            base = float(1.0 + c_j)
            is_attn = k.endswith('_attn')
            is_ffn  = k.endswith('_ffn')

            route_this = (
                (is_attn and target in ('attn', 'both')) or
                (is_ffn  and target in ('ffn',  'both'))
            )
            if route_this and j >= late_start:
                weights[k] = base * per_patch_scale
            else:
                weights[k] = base
        return weights

    def _dual_stream(self, paths):
        """Independent depth profiles for attn and ffn, with optional tail suppression for attn."""
        n = self.n_layers
        a_start = self.kwargs.get('ds_attn_start', 6)
        a_end   = self.kwargs.get('ds_attn_end',   11)
        f_start = self.kwargs.get('ds_ffn_start',  6)
        f_end   = self.kwargs.get('ds_ffn_end',    11)
        tail       = self.kwargs.get('ds_attn_tail',       2)
        tail_scale = self.kwargs.get('ds_attn_tail_scale', 0.15)
        mid_scale  = self.kwargs.get('ds_attn_mid_scale',  1.0)
        mid_start  = self.kwargs.get('ds_attn_mid_start',  int(round(n / 3.0)))

        a_win = a_end - a_start
        f_win = f_end - f_start

        weights = {}
        for k in paths:
            if k == 'conv':
                weights[k] = 1.0 + (a_win + f_win) / 2.0
                continue
            j       = int(k.split('_')[1])
            is_attn = k.endswith('_attn')
            ms, me, win = (a_start, a_end, a_win) if is_attn else (f_start, f_end, f_win)
            c_j = win if j <= ms else (me - j if j < me else 0)
            w   = 1.0 + c_j
            if is_attn and j >= n - tail:
                w *= tail_scale
            elif is_attn and j >= mid_start:
                w *= mid_scale
            weights[k] = w
        return weights

    def _custom(self, paths):
        """Direct user-supplied weights: dict {path_name: weight} or positional list."""
        w = self.kwargs.get('weights')
        assert w is not None, "custom policy requires kwargs['weights']"
        if isinstance(w, dict):
            return {k: w.get(k, 1.0) for k in paths}
        keys = list(paths.keys())
        assert len(w) == len(keys), (
            f"custom weight list length {len(w)} != number of paths {len(keys)} "
            f"(expected order: conv, Layer_0_attn, Layer_0_ffn, Layer_1_attn, ...)")
        return {k: w[i] for i, k in enumerate(keys)}
