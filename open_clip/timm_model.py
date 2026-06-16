""" timm model adapter

Wraps timm (https://github.com/rwightman/pytorch-image-models) models for use as a vision tower in CLIP model.
"""
import logging
import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import ipdb

try:
    import timm
    from timm.models.layers import Mlp, to_2tuple
    try:
        # old timm imports < 0.8.1
        from timm.models.layers.attention_pool2d import RotAttentionPool2d
        from timm.models.layers.attention_pool2d import AttentionPool2d as AbsAttentionPool2d
    except ImportError:
        # new timm imports >= 0.8.1
        from timm.layers import RotAttentionPool2d
        from timm.layers import AttentionPool2d as AbsAttentionPool2d
except ImportError:
    timm = None

from .utils import freeze_batch_norm_2d
from .path_weight_policy import PathWeightPolicy


class TimmModel(nn.Module):
    """ timm model adapter
    """

    def __init__(
            self,
            model_name,
            embed_dim,
            image_size=224,
            pool='avg',
            proj='linear',
            proj_bias=False,
            drop=0.,
            drop_path=None,
            patch_drop=None,
            pretrained=False,
    ):
        super().__init__()
        if timm is None:
            raise RuntimeError("Please `pip install timm` to use timm models.")
        self.image_size = to_2tuple(image_size)

        # setup kwargs that may not be common across all models
        timm_kwargs = {}
        if drop_path is not None:
            timm_kwargs['drop_path_rate'] = drop_path
        if patch_drop is not None:
            timm_kwargs['patch_drop_rate'] = patch_drop
        if 'eva' in model_name.lower() or 'siglip' in model_name.lower():
            # Enable bilinear interpolation of positional embeddings for arbitrary input sizes
            timm_kwargs['dynamic_img_size'] = True

        custom_pool = pool in ('abs_attn', 'rot_attn')
        if proj:
            assert proj in ("linear", "mlp", "none")
        extra_proj = proj in ("linear", "mlp")
        if not extra_proj and not custom_pool:
            # use network classifier head as projection if no proj specified and no custom pooling used
            # if projection is explicitly set to "none" will be pass through from network trunk
            proj_dim = 0 if proj == 'none' else embed_dim
            self.trunk = timm.create_model(
                model_name,
                num_classes=proj_dim,
                global_pool=pool,
                pretrained=pretrained,
                **timm_kwargs,
            )
            prev_chs = embed_dim
        else:
            self.trunk = timm.create_model(
                model_name,
                pretrained=pretrained,
                **timm_kwargs,
            )
            feat_size = self.trunk.default_cfg.get('pool_size', None)
            feature_ndim = 1 if not feat_size else 2
            if custom_pool:
                assert feature_ndim == 2
                # if attn pooling used, remove both classifier and default pool
                self.trunk.reset_classifier(0, global_pool='')
            else:
                # reset global pool if pool config set, otherwise leave as network default
                reset_kwargs = dict(global_pool=pool) if pool else {}
                self.trunk.reset_classifier(0, **reset_kwargs)
            prev_chs = self.trunk.num_features

        head_layers = OrderedDict()

        # Add custom pooling to head
        if pool == 'abs_attn':
            head_layers['pool'] = AbsAttentionPool2d(prev_chs, feat_size=feat_size, out_features=embed_dim)
            prev_chs = embed_dim
        elif pool == 'rot_attn':
            head_layers['pool'] = RotAttentionPool2d(prev_chs, out_features=embed_dim)
            prev_chs = embed_dim

        # NOTE attention pool ends with a projection layer, so proj should usually be set to '' if such pooling is used
        if proj == 'linear':
            head_layers['drop'] = nn.Dropout(drop)
            head_layers['proj'] = nn.Linear(prev_chs, embed_dim, bias=proj_bias)
        elif proj == 'mlp':
            head_layers['mlp'] = Mlp(prev_chs, 2 * embed_dim, embed_dim, drop=(drop, 0), bias=(True, proj_bias))

        self.head = nn.Sequential(head_layers)

        # expose patch_size for compatibility with VisionTransformer interface
        pe = self.trunk.patch_embed
        raw = getattr(pe, 'patch_size', None) or getattr(pe, 'proj', pe).kernel_size
        self.patch_size = raw if isinstance(raw, (tuple, list)) else (raw, raw)

        self.active_paths = None  # if set, only these path keys contribute to s
        self.attn_type = 'proxyclip'  # 'proxyclip' | 'csa' | 'plain'
        self.weight_policy = None    # PathWeightPolicy instance or None
        self.text_features_for_policy = None  # (Q, D) set by segmentor for text-conditioned policies

    def _sum_paths(self, paths, x_ref):
        """Weighted sum of path contributions, respecting active_paths and weight_policy."""
        if self.weight_policy is not None:
            weights = self.weight_policy.compute_weights(paths, self.text_features_for_policy)
            return PathWeightPolicy.weighted_sum(paths, weights)
        if self.active_paths is None:
            return sum(paths.values())
        active_vals = [v for k, v in paths.items() if k in self.active_paths]
        return sum(active_vals) if active_vals else torch.zeros_like(x_ref)

    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        """ lock modules
        Args:
            unlocked_groups (int): leave last n layer groups unlocked (default: 0)
        """
        if not unlocked_groups:
            # lock full model
            for param in self.trunk.parameters():
                param.requires_grad = False
            if freeze_bn_stats:
                freeze_batch_norm_2d(self.trunk)
        else:
            # NOTE: partial freeze requires latest timm (master) branch and is subject to change
            try:
                # FIXME import here until API stable and in an official release
                from timm.models.helpers import group_parameters, group_modules
            except ImportError:
                raise RuntimeError(
                    'Please install latest timm `pip install git+https://github.com/rwightman/pytorch-image-models`')
            matcher = self.trunk.group_matcher()
            gparams = group_parameters(self.trunk, matcher)
            max_layer_id = max(gparams.keys())
            max_layer_id = max_layer_id - unlocked_groups
            for group_idx in range(max_layer_id + 1):
                group = gparams[group_idx]
                for param in group:
                    self.trunk.get_parameter(param).requires_grad = False
            if freeze_bn_stats:
                gmodules = group_modules(self.trunk, matcher, reverse=True)
                gmodules = {k for k, v in gmodules.items() if v <= max_layer_id}
                freeze_batch_norm_2d(self.trunk, gmodules)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        try:
            self.trunk.set_grad_checkpointing(enable)
        except Exception as e:
            logging.warning('grad checkpointing not supported for this timm image tower, continuing without...')

    def _is_eva_trunk(self):
        """True if trunk blocks are EvaBlock (separate q/k/v, rope, gamma_1)."""
        return hasattr(self.trunk.blocks[0], 'gamma_1')

    def forward(self, x, ex_feats=None, beta=1.2, gamma=3.0):
        if self.attn_type == 'plain':
            return self._forward_plain(x)
        if not hasattr(self.trunk, 'blocks'):
            x = self.trunk(x)
            x = self.head(x)
            return x
        # ProxyCLIP needs ex_feats; CSA computes its own attention map from Q/K
        if ex_feats is None and self.attn_type == 'proxyclip':
            x = self.trunk(x)
            x = self.head(x)
            return x
        if self._is_eva_trunk():
            return self._forward_eva_custom(x, ex_feats, beta, gamma)
        return self._forward_siglip_custom(x, ex_feats, beta, gamma)

    def _forward_plain(self, x):
        """Standard trunk forward returning spatial tokens (no custom attention, no pooling)."""
        trunk = self.trunk
        if self._is_eva_trunk():
            x = trunk.patch_embed(x)
            x, rope = trunk._pos_embed(x)
            for blk in trunk.blocks:
                x = blk(x, rope=rope)
            if hasattr(trunk, 'norm') and trunk.norm is not None:
                x = trunk.norm(x)
            if isinstance(trunk.head, nn.Linear):
                x = F.linear(x, trunk.head.weight, trunk.head.bias)
            return x[:, 1:, :]  # exclude CLS token, return spatial only
        else:
            # SigLIP2: no CLS, all tokens are spatial
            x = trunk.patch_embed(x)
            x = trunk._pos_embed(x)
            for blk in trunk.blocks:
                x = blk(x)
            if hasattr(trunk, 'norm') and trunk.norm is not None:
                x = trunk.norm(x)
            x = self.head(x)  # Linear projection operates token-wise
            return x  # (B, N, embed_dim)

    def _forward_eva_custom(self, x, ex_feats, beta, gamma):
        trunk = self.trunk

        x = trunk.patch_embed(x)
        x, rope = trunk._pos_embed(x)

        # Path decomposition for blocks[:-1]
        paths = {}
        paths['conv'] = x.clone()

        for idx, blk in enumerate(trunk.blocks[:-1]):
            if blk.gamma_1 is None:
                attn_path = blk.drop_path1(blk.attn(blk.norm1(x), rope=rope))
                ffn_path = blk.drop_path2(blk.mlp(blk.norm2(x + attn_path)))
            else:
                attn_path = blk.drop_path1(blk.gamma_1 * blk.attn(blk.norm1(x), rope=rope))
                ffn_path = blk.drop_path2(blk.gamma_2 * blk.mlp(blk.norm2(x + attn_path)))
            paths[f'Layer_{idx}_attn'] = attn_path
            paths[f'Layer_{idx}_ffn'] = ffn_path
            x = x + attn_path + ffn_path

        s = self._sum_paths(paths, x)

        # Last block: VFM-guided custom attention (no residual, no FFN)
        N_spatial = s.shape[1] - 1  # exclude CLS
        feat_h = feat_w = int(math.sqrt(N_spatial))
        last_blk = trunk.blocks[-1]
        x_ln = last_blk.norm1(s)
        x = self.custom_attn_eva(last_blk.attn, x_ln, ex_feats, beta, gamma, (feat_h, feat_w))

        # Post-transformer norm
        if hasattr(trunk, 'norm') and trunk.norm is not None:
            x = trunk.norm(x)

        # Token-wise projection (trunk.head: Linear(internal_dim → embed_dim))
        if isinstance(trunk.head, nn.Linear):
            x = F.linear(x, trunk.head.weight, trunk.head.bias)

        return x  # (B, H*W, embed_dim)

    def custom_attn_eva(self, attn, x, ex_feats=None, beta=1.2, gamma=3.0, token_size=(16, 16)):
        """VFM-guided (proxyclip) or Q/K self-similarity (csa) attention for EVA02.

        EVA02 uses separate q_proj/k_proj/v_proj and a post-attention LayerNorm.
        """
        B, N, C = x.shape
        num_heads = attn.num_heads
        head_dim = C // num_heads

        # Value projection: (B, N, C) → (B*num_heads, N, head_dim)
        v = attn.v_proj(x).reshape(B, N, num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B * num_heads, N, head_dim)

        if self.attn_type == 'proxyclip':
            # --- ProxyCLIP: VFM-guided attention map from ex_feats ---
            exH, exW = ex_feats.shape[-2], ex_feats.shape[-1]
            q_k = F.normalize(ex_feats.flatten(2, 3), dim=1)           # (B, C_ex, H*W)
            similarity = torch.einsum('b c m, b c n -> b m n', q_k, q_k)
            similarity = (similarity - similarity.mean() * beta) * gamma
            similarity[similarity < 0.0] = float('-inf')
            mask = similarity.unsqueeze(1).expand(-1, num_heads, -1, -1)
            attn_weights = F.softmax(mask.reshape(B * num_heads, exH * exW, exH * exW), dim=-1)

            # Interpolate spatial v tokens (exclude CLS) to ex_feats resolution
            v_sp = v[:, 1:, :].reshape(B * num_heads, token_size[0], token_size[1], head_dim)
            v_sp = v_sp.permute(0, 3, 1, 2)
            v_sp = F.interpolate(v_sp, size=(exH, exW), mode='bilinear', align_corners=False)
            v_sp = v_sp.permute(0, 2, 3, 1).reshape(B * num_heads, exH * exW, head_dim)

            out = torch.bmm(attn_weights, v_sp)
            out = out.reshape(B, num_heads, exH * exW, head_dim).permute(0, 2, 1, 3)
            out = out.reshape(B, exH * exW, C)

        else:
            # --- CSA: Q·Qᵀ + K·Kᵀ self-similarity on spatial tokens ---
            scale = head_dim ** -0.5
            q = attn.q_proj(x).reshape(B, N, num_heads, head_dim).permute(0, 2, 1, 3)
            k = attn.k_proj(x).reshape(B, N, num_heads, head_dim).permute(0, 2, 1, 3)
            q = q.reshape(B * num_heads, N, head_dim)
            k = k.reshape(B * num_heads, N, head_dim)

            # Spatial tokens only (exclude CLS at index 0)
            q_sp = q[:, 1:, :]   # (B*nh, N_sp, hd)
            k_sp = k[:, 1:, :]
            v_sp = v[:, 1:, :]

            q_attn = torch.bmm(q_sp, q_sp.transpose(1, 2)) * scale   # (B*nh, N_sp, N_sp)
            k_attn = torch.bmm(k_sp, k_sp.transpose(1, 2)) * scale
            attn_weights = F.softmax(q_attn, dim=-1) + F.softmax(k_attn, dim=-1)

            N_sp = v_sp.shape[1]
            out = torch.bmm(attn_weights, v_sp)
            out = out.reshape(B, num_heads, N_sp, head_dim).permute(0, 2, 1, 3)
            out = out.reshape(B, N_sp, C)

        # EVA post-attention norm + output projection
        out = attn.norm(out)
        out = attn.proj(out)
        return out

    def _forward_siglip_custom(self, x, ex_feats, beta, gamma):
        """Custom forward for SigLIP2 / standard timm ViT blocks (ls1/ls2, fused qkv, no rope)."""
        trunk = self.trunk

        x = trunk.patch_embed(x)
        x = trunk._pos_embed(x)   # returns Tensor directly (no rope)

        # Path decomposition for blocks[:-1]
        paths = {}
        paths['conv'] = x.clone()

        for idx, blk in enumerate(trunk.blocks[:-1]):
            attn_path = blk.drop_path1(blk.ls1(blk.attn(blk.norm1(x))))
            ffn_path = blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x + attn_path))))
            paths[f'Layer_{idx}_attn'] = attn_path
            paths[f'Layer_{idx}_ffn'] = ffn_path
            x = x + attn_path + ffn_path

        s = self._sum_paths(paths, x)

        # Last block: VFM-guided custom attention
        # SigLIP2 has no CLS token — all tokens are spatial
        N_spatial = s.shape[1]
        feat_h = feat_w = int(math.sqrt(N_spatial))
        last_blk = trunk.blocks[-1]
        x_ln = last_blk.norm1(s)
        x = self.custom_attn_siglip(last_blk.attn, x_ln, ex_feats, beta, gamma, (feat_h, feat_w))

        # Post-transformer norm
        if hasattr(trunk, 'norm') and trunk.norm is not None:
            x = trunk.norm(x)

        # Projection: trunk.head is Identity for SigLIP, use TimmModel.head
        x = self.head(x)
        return x  # (B, H*W, embed_dim)

    def custom_attn_siglip(self, attn, x, ex_feats=None, beta=1.2, gamma=3.0, token_size=(14, 14)):
        """VFM-guided (proxyclip) or Q/K self-similarity (csa) attention for SigLIP2.

        SigLIP2 uses fused qkv and has no CLS token (all tokens are spatial).
        """
        B, N, C = x.shape
        num_heads = attn.num_heads
        head_dim = C // num_heads

        # Fused QKV projection → split → (B, nh, N, hd)
        qkv = attn.qkv(x).reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # (B, nh, N, hd)

        # Flatten heads: (B*nh, N, hd)
        q = q.reshape(B * num_heads, N, head_dim)
        k = k.reshape(B * num_heads, N, head_dim)
        v = v.reshape(B * num_heads, N, head_dim)

        if self.attn_type == 'proxyclip':
            # --- ProxyCLIP: VFM-guided attention map from ex_feats ---
            exH, exW = ex_feats.shape[-2], ex_feats.shape[-1]
            q_k = F.normalize(ex_feats.flatten(2, 3), dim=1)
            similarity = torch.einsum('b c m, b c n -> b m n', q_k, q_k)
            similarity = (similarity - similarity.mean() * beta) * gamma
            similarity[similarity < 0.0] = float('-inf')
            mask = similarity.unsqueeze(1).expand(-1, num_heads, -1, -1)
            attn_weights = F.softmax(mask.reshape(B * num_heads, exH * exW, exH * exW), dim=-1)

            # Interpolate spatial v tokens to ex_feats resolution
            v_sp = v.reshape(B * num_heads, token_size[0], token_size[1], head_dim)
            v_sp = v_sp.permute(0, 3, 1, 2)
            v_sp = F.interpolate(v_sp, size=(exH, exW), mode='bilinear', align_corners=False)
            v_sp = v_sp.permute(0, 2, 3, 1).reshape(B * num_heads, exH * exW, head_dim)

            out = torch.bmm(attn_weights, v_sp)
            out = out.reshape(B, num_heads, exH * exW, head_dim).permute(0, 2, 1, 3)
            out = out.reshape(B, exH * exW, C)

        else:
            # --- CSA: Q·Qᵀ + K·Kᵀ self-similarity (SigLIP2: no CLS, all spatial) ---
            scale = head_dim ** -0.5
            q_attn = torch.bmm(q, q.transpose(1, 2)) * scale   # (B*nh, N, N)
            k_attn = torch.bmm(k, k.transpose(1, 2)) * scale
            attn_weights = F.softmax(q_attn, dim=-1) + F.softmax(k_attn, dim=-1)

            out = torch.bmm(attn_weights, v)
            out = out.reshape(B, num_heads, N, head_dim).permute(0, 2, 1, 3)
            out = out.reshape(B, N, C)

        # Output projection (SigLIP uses attn.proj, no post-attn norm)
        out = attn.proj(out)
        return out
