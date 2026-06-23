"""Path weighting policies for ProxyCLIP weighted path decomposition.

Each policy returns a dict {path_name: weight} where weight is either
  - a float  (global scalar weight)
  - a (B, N) tensor  (per-patch weight)

Usage:
    policy = PathWeightPolicy('bell', n_layers=11)
    weights = policy.compute_weights(paths, text_features)
    s = PathWeightPolicy.weighted_sum(paths, weights)
"""
import math
import os

import torch
import torch.nn.functional as F


def _get_path_keys(n_layers=11):
    keys = ['conv']
    for i in range(n_layers):
        keys += [f'Layer_{i}_attn', f'Layer_{i}_ffn']
    return keys


class PathWeightPolicy:
    POLICIES = ['uniform', 'bell', 'dual_bell', 'ablation', 'text_align', 'discriminability', 'scale_adaptive', 'spatial_variance', 'naive_layer_sum']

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
        elif self.policy == 'naive_layer_sum':
            return self._naive_layer_sum(paths)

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
        """
        keys = list(paths.keys())
        n = len(keys)
        attn_c = self.kwargs.get('attn_center', 0.5)
        attn_s = self.kwargs.get('attn_sigma',  0.3)
        ffn_c  = self.kwargs.get('ffn_center',  0.6)
        ffn_s  = self.kwargs.get('ffn_sigma',   0.3)
        conv_w = self.kwargs.get('conv_weight',  1.0)
        weights = {}
        for i, k in enumerate(keys):
            depth = i / (n - 1)
            if k == 'conv':
                weights[k] = conv_w
            elif k.endswith('_attn'):
                weights[k] = math.exp(-((depth - attn_c) ** 2) / (2 * attn_s ** 2))
            else:  # _ffn
                weights[k] = math.exp(-((depth - ffn_c) ** 2) / (2 * ffn_s ** 2))
        return weights

    def _ablation(self, paths):
        """Weights derived from ablation 'only' mIoU scores."""
        if self._ablation_weights is None:
            return {k: 1.0 for k in paths}
        return {k: self._ablation_weights.get(k, 1.0) for k in paths}

    def _text_align(self, paths, text_features):
        """Per-image: max cosine similarity between pooled path delta and text."""
        if text_features is None:
            return {k: 1.0 for k in paths}
        t = F.normalize(text_features.float(), dim=-1)   # (Q, D_embed)
        embed_dim = t.shape[-1]
        weights = {}
        for k, delta in paths.items():
            pooled = delta.float().mean(dim=1)            # (B, D_internal)
            if self.proj_fn is not None and pooled.shape[-1] != embed_dim:
                pooled = self.proj_fn(pooled)             # (B, D_embed)
            pooled = F.normalize(pooled, dim=-1)
            sim = (pooled @ t.T).max(dim=-1).values       # (B,)
            weights[k] = max(sim.mean().item(), 0.0)
        return weights

    def _discriminability(self, paths, text_features):
        """Per-patch: gap between max-class and mean-class cosine similarity."""
        if text_features is None:
            return {k: 1.0 for k in paths}
        t = F.normalize(text_features.float(), dim=-1)   # (Q, D_embed)
        embed_dim = t.shape[-1]
        weights = {}
        for k, delta in paths.items():
            d = delta.float()                             # (B, N, D_internal)
            if self.proj_fn is not None and d.shape[-1] != embed_dim:
                d = self.proj_fn(d)                       # (B, N, D_embed)
            d = F.normalize(d, dim=-1)
            sim = torch.einsum('bnd,qd->bnq', d, t)      # (B, N, Q)
            gap = sim.max(dim=-1).values - sim.mean(dim=-1)  # (B, N)
            weights[k] = gap.clamp(min=0.0)
        return weights

    def _spatial_variance(self, paths):
        """Per-image weight proportional to spatial variance of each path delta.

        w_i^type = sqrt( Var_patch(δ_i^type) ), normalised so mean weight = 1.

        Automatically suppresses:
          - early paths  (low spatial variance → spatially uniform)
          - attn vs FFN when attention is degenerate  (low attn variance)
        sqrt dampens the extreme dynamic range (e.g. EVA02 Layer_10_ffn ≫ early).
        """
        keys = list(paths.keys())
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
