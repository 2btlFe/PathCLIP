import torch
import torch.nn as nn
import sys

sys.path.append("..")

from prompts.imagenet_template import openai_imagenet_template, sub_imagenet_template

from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmengine.structures import PixelData

from mmseg.registry import MODELS

from torchvision import transforms
import torch.nn.functional as F
from einops import rearrange

from open_clip import create_model, tokenizer
from segment_anything import sam_model_registry

from mae import models_vit
from mae.pos_embed import interpolate_pos_embed

from myutils import UnNormalize
import ipdb

@MODELS.register_module()
class ProxyCLIPSegmentation(BaseSegmentor):
    def __init__(self, clip_type, model_type, vfm_model, name_path, checkpoint=None, device=torch.device('cuda'),
                 prob_thd=0.0, logit_scale=40, beta=1.2, gamma=3.0, slide_stride=112, slide_crop=336,
                 active_paths=None, attn_type='proxyclip', area_thd=None):
        
        data_preprocessor = SegDataPreProcessor(
            mean=[122.771, 116.746, 104.094],
            std=[68.501, 66.632, 70.323],
            bgr_to_rgb=True
        )
        super().__init__(data_preprocessor=data_preprocessor)

        self.clip = create_model(model_type, pretrained=clip_type, precision='fp16')
        self.clip.eval().to(device)
        try:
            import open_clip as _oc
            self.tokenizer = _oc.get_tokenizer(model_type)
        except Exception:
            self.tokenizer = tokenizer.tokenize
        if active_paths is not None:
            self.clip.visual.active_paths = active_paths
        self.clip.visual.attn_type = attn_type

        _NO_VFM = ('plain', 'clearclip', 'sclip', 'maskedclip')
        self.vfm_model = vfm_model
        if attn_type in _NO_VFM:
            pass  # no VFM needed for plain/ClearCLIP/SCLIP/MaskCLIP
        elif vfm_model == 'sam':
            self.vfm = sam_model_registry["vit_b"](checkpoint=checkpoint)
            # self.vfm = sam_model_registry["vit_l"](checkpoint=checkpoint)

        elif vfm_model == 'dino':
            # self.vfm = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
            # self.vfm = torch.hub.load('facebookresearch/dino:main', 'dino_vits8')
            # self.vfm = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
            self.vfm = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8')

        elif vfm_model == 'dinov2':
            # self.vfm = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_reg')
            self.vfm = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')

        elif vfm_model == 'mae':
            self.vfm = models_vit.__dict__['vit_base_patch16'](img_size=slide_crop, num_classes=0, global_pool=False)
            checkpoint_model = torch.load(checkpoint, map_location='cpu')['model']
            state_dict = self.vfm.state_dict()
            for k in ['head.weight', 'head.bias']:
                if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                    print(f"Removing key {k} from pretrained checkpoint")
                    del checkpoint_model[k]
            # interpolate position embedding
            interpolate_pos_embed(self.vfm, checkpoint_model)
            # load pre-trained model
            self.vfm.load_state_dict(checkpoint_model, strict=False)
        else:
            print("vlm_model not supported")

        if attn_type not in _NO_VFM:
            self.vfm = self.vfm.half()
            for p in self.vfm.parameters():
                p.requires_grad = False
            self.vfm.eval().to(device)

        self.unnorm = UnNormalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        query_words, self.query_idx = get_cls_idx(name_path)
        self.num_queries = len(query_words)
        self.num_classes = max(self.query_idx) + 1
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)

        self._query_words = query_words
        self.query_features = self._encode_query_features(query_words, device)


        self.dtype = self.query_features.dtype
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.area_thd = area_thd
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.beta = beta
        self.gamma = gamma

    def _encode_query_features(self, query_words, device=None):
        if device is None:
            device = next(self.clip.parameters()).device
        query_features = []
        with torch.no_grad():
            for qw in query_words:
                query = self.tokenizer([temp(qw) for temp in openai_imagenet_template]).to(device)
                feature = self.clip.encode_text(query)
                feature /= feature.norm(dim=-1, keepdim=True)
                feature = feature.mean(dim=0)
                feature /= feature.norm()
                query_features.append(feature.unsqueeze(0))
        return torch.cat(query_features, dim=0).detach()

    def set_text_active_paths(self, active_paths):
        """Set text path decomposition and recompute query_features.
        active_paths: list of path keys, e.g. ['embed','Layer_0_attn',...] or None to reset.
        """
        self.clip.transformer.active_text_paths = active_paths
        self.clip.transformer.text_path_weights = None
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    def set_text_ffn_decay_weights(self, decay_start=8, min_weight=0.2):
        """Gradually reduce late FFN weights (Exp E).
        Layer decay_start..end get FFN weights linearly from (1-step) down to min_weight.
        e.g. decay_start=8, min_weight=0.2 → L8:0.8, L9:0.6, L10:0.4, L11:0.2
        """
        n_layers = len(self.clip.transformer.resblocks)
        n_late = n_layers - decay_start
        weights = {'embed': 1.0}
        for i in range(n_layers):
            weights[f'Layer_{i}_attn'] = 1.0
            if i < decay_start:
                weights[f'Layer_{i}_ffn'] = 1.0
            else:
                t = (i - decay_start + 1) / n_late
                weights[f'Layer_{i}_ffn'] = max(0.0, 1.0 - (1.0 - min_weight) * t)
        self.clip.transformer.active_text_paths = None
        self.clip.transformer.text_path_weights = weights
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    def set_text_ffn_region_suppress(self, ffn_start=0, ffn_end=6, ffn_scale=0.5,
                                      attn_scale=1.0, embed_scale=1.0, ffn_nondrop_scale=1.0):
        """Suppress FFN paths in layers [ffn_start, ffn_end) by ffn_scale.
        attn_scale: uniform weight for all attn paths (default 1.0).
        embed_scale: weight for embed path (default 1.0).
        ffn_nondrop_scale: weight for FFN layers outside the drop range (default 1.0).
        """
        n_layers = len(self.clip.transformer.resblocks)
        weights = {'embed': embed_scale}
        for i in range(n_layers):
            weights[f'Layer_{i}_attn'] = attn_scale
            if ffn_start <= i < ffn_end:
                weights[f'Layer_{i}_ffn'] = ffn_scale
            else:
                weights[f'Layer_{i}_ffn'] = ffn_nondrop_scale
        self.clip.transformer.active_text_paths = None
        self.clip.transformer.text_path_weights = weights
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    def set_text_late_attn_decay(self, decay_start=8, min_weight=0.2):
        """Linearly reduce late attn weights; FFN unchanged.
        Mirror of set_text_ffn_decay_weights but for attn paths.
        """
        n_layers = len(self.clip.transformer.resblocks)
        n_late = n_layers - decay_start
        weights = {'embed': 1.0}
        for i in range(n_layers):
            if i < decay_start:
                weights[f'Layer_{i}_attn'] = 1.0
            else:
                t = (i - decay_start + 1) / n_late
                weights[f'Layer_{i}_attn'] = max(0.0, 1.0 - (1.0 - min_weight) * t)
            weights[f'Layer_{i}_ffn'] = 1.0
        self.clip.transformer.active_text_paths = None
        self.clip.transformer.text_path_weights = weights
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    def set_text_early_attn_suppress(self, suppress_end=6, early_scale=0.5):
        """Suppress early attn layers (j < suppress_end) by early_scale; FFN unchanged.
        Tests whether early cross-token context in text is necessary.
        """
        n_layers = len(self.clip.transformer.resblocks)
        weights = {'embed': 1.0}
        for i in range(n_layers):
            weights[f'Layer_{i}_attn'] = early_scale if i < suppress_end else 1.0
            weights[f'Layer_{i}_ffn'] = 1.0
        self.clip.transformer.active_text_paths = None
        self.clip.transformer.text_path_weights = weights
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    def set_text_custom_weights(self, weights):
        """Direct user-supplied text path weights -- no formula, just a lookup.
        weights: dict {path_name: weight}, e.g. {'embed':1.0,'Layer_0_attn':1.0,
                 'Layer_0_ffn':0.0, ...}. Missing keys default to 1.0 inside the
                 transformer's weighted-sum (see VisionTransformer/TextTransformer
                 usage of text_path_weights).
        """
        self.clip.transformer.active_text_paths = None
        self.clip.transformer.text_path_weights = dict(weights)
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    def set_text_late_emphasis(self, late_start=8, early_scale=0.5):
        """Suppress early text layers uniformly; later layers stay at 1.0.
        Hypothesis: later layers hold more semantic context for the EOT token.
        """
        n_layers = len(self.clip.transformer.resblocks)
        weights = {'embed': early_scale}
        for i in range(n_layers):
            s = 1.0 if i >= late_start else early_scale
            weights[f'Layer_{i}_attn'] = s
            weights[f'Layer_{i}_ffn'] = s
        self.clip.transformer.active_text_paths = None
        self.clip.transformer.text_path_weights = weights
        self.query_features = self._encode_query_features(self._query_words)
        self.dtype = self.query_features.dtype

    @torch.no_grad()
    def forward_feature(self, img, logit_size=None):
        if type(img) == list:
            img = img[0]

        clip_token_size = img.shape[-2] // self.clip.visual.patch_size[0], img.shape[-1] // self.clip.visual.patch_size[1]

        # Inject text features for text-conditioned weight policies (VisionTransformer & TimmModel)
        if getattr(self.clip.visual, 'weight_policy', None) is not None:
            self.clip.visual.text_features_for_policy = self.query_features

        imgs_norm = [self.norm(self.unnorm(img[i])) for i in range(len(img))]
        imgs_norm = torch.stack(imgs_norm, dim=0)
        imgs_norm = imgs_norm.half()

        # CSA / plain / ClearCLIP-family: no VFM needed
        if self.clip.visual.attn_type in ('csa', 'plain', 'clearclip', 'sclip', 'maskedclip'):
            I, J = clip_token_size
            ex_feats = None

        elif self.vfm_model == 'sam':
            patch_size = self.vfm.image_encoder.patch_embed.proj.kernel_size
            imgs_norm = F.interpolate(imgs_norm, size=(1024, 1024), mode='bilinear', align_corners=False)
            I, J = imgs_norm.shape[-2] // patch_size[0], imgs_norm.shape[-2] // patch_size[1]
            ex_feats = self.vfm.image_encoder(imgs_norm)

        elif self.vfm_model == 'dino':
            feat_out = {}
            def hook_fn_forward_qkv(module, input, output):
                feat_out["qkv"] = output
            self.vfm._modules["blocks"][-1]._modules["attn"]._modules["qkv"].register_forward_hook(
                hook_fn_forward_qkv)

            # Forward pass in the model
            feat = self.vfm.get_intermediate_layers(imgs_norm)[0]

            nb_im = feat.shape[0]  # Batch size
            nb_tokens = feat.shape[1]  # Number of tokens
            nh = self.vfm.blocks[0].attn.num_heads  # Number of heads

            qkv = (
                feat_out["qkv"]
                .reshape(nb_im, nb_tokens, 3, nh, -1 // nh)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]
            k = k.transpose(1, 2).reshape(nb_im, nb_tokens, -1)[:, 1:, :]
            q = q.transpose(1, 2).reshape(nb_im, nb_tokens, -1)[:, 1:, :]
            v = v.transpose(1, 2).reshape(nb_im, nb_tokens, -1)[:, 1:, :]

            patch_size = self.vfm.patch_embed.patch_size
            I, J = imgs_norm[0].shape[-2] // patch_size, imgs_norm[0].shape[-2] // patch_size

            # ex_feats = q.reshape(nb_im, I, J, -1).permute(0, 3, 1, 2)
            # ex_feats = k.reshape(nb_im, I, J, -1).permute(0, 3, 1, 2)
            # ex_feats = v.reshape(nb_im, I, J, -1).permute(0, 3, 1, 2)
            ex_feats = feat[:, 1:, :].reshape(nb_im, I, J, -1).permute(0, 3, 1, 2)

        elif self.vfm_model == 'dinov2':
            patch_size = self.vfm.patch_embed.patch_size
            I, J = imgs_norm.shape[-2] // patch_size[0], imgs_norm.shape[-2] // patch_size[1]
            ex_feats = self.vfm.get_intermediate_layers(imgs_norm, reshape=True)[0]

        elif self.vfm_model == 'mae':
            patch_size = self.vfm.patch_embed.patch_size
            imgs_norm = F.interpolate(imgs_norm, size=(self.slide_crop, self.slide_crop), mode='bilinear', align_corners=False)
            I, J = imgs_norm.shape[-2] // patch_size[0], imgs_norm.shape[-2] // patch_size[1]
            image_feat = self.vfm.forward_features(imgs_norm)
            ex_feats = rearrange(image_feat, 'b (h w) c -> b c h w', h=I, w=J)

        else:
            I, J = clip_token_size
            ex_feats = None
        
        image_features = self.clip.encode_image(img.half(),
                                               external_feats=ex_feats,
                                               beta=self.beta,
                                               gamma=self.gamma)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        logits = image_features @ self.query_features.T
        logits = logits.permute(0, 2, 1).reshape(-1, logits.shape[-1], I, J)

        if logit_size == None:
            logits = nn.functional.interpolate(logits, size=img.shape[-2:], mode='bilinear')
        else:
            logits = nn.functional.interpolate(logits, size=logit_size, mode='bilinear')

        return logits

    def forward_slide(self, img, img_metas, stride=112, crop_size=224):
        """Inference by sliding-window with overlap.
        If h_crop > h_img or w_crop > w_img, the small patch will be used to
        decode without padding.
        """
        if type(img) == list:
            img = img[0].unsqueeze(0)
        if type(stride) == int:
            stride = (stride, stride)
        if type(crop_size) == int:
            crop_size = (crop_size, crop_size)

        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        out_channels = self.num_queries
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img))

        crop_imgs = []
        bboxs = []
        pads = []

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]

                # pad image when (image_size % patch_size != 0)
                H, W = crop_img.shape[2:]  # original image shape
                pad = self.compute_padsize(H, W, 56)
                pads.append(pad)

                if any(pad):
                    crop_img = nn.functional.pad(crop_img, pad)  # zero padding
                
                crop_imgs.append(crop_img)
                bboxs.append((x1, x2, y1, y2))
                
        crop_imgs = torch.cat(crop_imgs, dim=0)

        # Oracle routing: build per-crop binary patch masks from GT
        if getattr(self, '_oracle_gt', None) is not None and len(self._oracle_gt) > 0:
            patch_size = self.clip.visual.patch_size[0]
            oracle_masks = []
            for (x1, x2, y1, y2), pad in zip(bboxs, pads):
                gt = self._oracle_gt[0]  # (H_img, W_img), batch_size=1 assumed
                gt_crop = gt[y1:y2, x1:x2].float()
                # Resize GT crop to padded crop size, then to patch grid
                H_pad = (y2 - y1) + pad[2] + pad[3]
                W_pad = (x2 - x1) + pad[0] + pad[1]
                I_p, J_p = H_pad // patch_size, W_pad // patch_size
                binary = ((gt_crop > 0) & (gt_crop != 255)).float()
                binary_patch = F.interpolate(
                    binary.unsqueeze(0).unsqueeze(0), size=(I_p, J_p), mode='nearest'
                ).squeeze()  # (I_p, J_p)
                oracle_masks.append(binary_patch.reshape(1, -1))  # (1, N_patches)
            self.clip.visual.oracle_mask = torch.cat(oracle_masks, dim=0).to(crop_imgs.dtype)
        else:
            self.clip.visual.oracle_mask = None

        crop_seg_logit = self.forward_feature(crop_imgs).detach()
        self.clip.visual.oracle_mask = None  # clear after use
        
        for idx in range(len(bboxs)):
            x1, x2, y1, y2 = bboxs[idx]
            logit_idx = crop_seg_logit[idx].unsqueeze(0)
            pad = pads[idx]

            if any(pad):
                l, t = pad[0], pad[2]
                logit_idx = logit_idx[:, :, t:t+(y2-y1), l:l+(x2-x1)]

            preds += nn.functional.pad(logit_idx,
                                        (int(x1), int(preds.shape[3] - x2), int(y1),
                                        int(preds.shape[2] - y2)))

            count_mat[:, :, y1:y2, x1:x2] += 1
        
        preds = preds / count_mat
        img_size = img_metas[0]['ori_shape'][:2]
        logits = nn.functional.interpolate(preds, size=img_size, mode='bilinear')

        return logits

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]
        else:
            batch_img_metas = [
                                  dict(
                                      ori_shape=inputs.shape[2:],
                                      img_shape=inputs.shape[2:],
                                      pad_shape=inputs.shape[2:],
                                      padding_size=[0, 0, 0, 0])
                              ] * inputs.shape[0]

        # Oracle routing: store GT masks resized to input spatial resolution
        if getattr(self, 'oracle_routing', False) and data_samples is not None:
            h_img, w_img = inputs.shape[2:]
            oracle_gt = []
            for ds in data_samples:
                if hasattr(ds, 'gt_sem_seg'):
                    gt = ds.gt_sem_seg.data.float()  # (1, H, W) or (H, W)
                    if gt.dim() == 2:
                        gt = gt.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                    elif gt.dim() == 3:
                        gt = gt.unsqueeze(0)              # (1, 1, H, W)
                    gt_resized = F.interpolate(gt, size=(h_img, w_img), mode='nearest')
                    oracle_gt.append(gt_resized.squeeze().long().to(inputs.device))
            self._oracle_gt = oracle_gt if oracle_gt else None
        else:
            self._oracle_gt = None

        if self.slide_crop > 0:
            seg_logits = self.forward_slide(inputs, batch_img_metas, self.slide_stride, self.slide_crop)
        else:
            seg_logits = self.forward_feature(inputs, batch_img_metas[0]['ori_shape'])

        return self.postprocess_result(seg_logits, data_samples)

    def postprocess_result(self, seg_logits, data_samples):
        batch_size = seg_logits.shape[0]
        for i in range(batch_size):
            seg_logits = seg_logits[i] * self.logit_scale
            seg_logits = seg_logits.softmax(0)  # n_queries * w * h

            num_cls, num_queries = max(self.query_idx) + 1, len(self.query_idx)
            if num_cls != num_queries:
                seg_logits = seg_logits.unsqueeze(0)
                cls_index = nn.functional.one_hot(self.query_idx)
                cls_index = cls_index.T.view(num_cls, num_queries, 1, 1)
                seg_logits = (seg_logits * cls_index).max(1)[0]

            if self.area_thd is not None:
                # Force segmentations with area < self.area_thd to 0 (background)
                predictions = nn.functional.one_hot(seg_logits.argmax(0), num_cls).to(seg_logits.dtype)
                area_pred = predictions[:, :, 1:].sum((0, 1), keepdim=True)  # prone background
                area_pred = (area_pred > self.area_thd * area_pred.sum()).to(seg_logits.dtype)          
                seg_logits[1:] *= area_pred.transpose(0, -1)

            seg_pred = seg_logits.argmax(0, keepdim=True)
            seg_pred[seg_logits.max(0, keepdim=True)[0] < self.prob_thd] = 0

            if data_samples is None:
                return seg_pred
            else:
                data_samples[i].set_data({
                    'seg_logits':
                        PixelData(**{'data': seg_logits}),
                    'pred_sem_seg':
                        PixelData(**{'data': seg_pred})
                })
        return data_samples

    def compute_padsize(self, H: int, W: int, patch_size: int):
        l, r, t, b = 0, 0, 0, 0
        if W % patch_size:
            lr = patch_size - (W % patch_size)
            l = lr // 2
            r = lr - l

        if H % patch_size:
            tb = patch_size - (H % patch_size)
            t = tb // 2
            b = tb - t

        return l, r, t, b

    def _forward(data_samples):
        """
        """

    def inference(self, img, batch_img_metas):
        """
        """

    def encode_decode(self, inputs, batch_img_metas):
        """
        """

    def extract_feat(self, inputs):
        """
        """

    def loss(self, inputs, data_samples):
        """
        """


def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = [], []
    for idx in range(num_cls):
        names_i = name_sets[idx].split('; ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices