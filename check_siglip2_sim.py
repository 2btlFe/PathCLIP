"""Check: are SigLIP2 spatial tokens text-aligned?"""
import sys
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from open_clip import create_model, get_tokenizer
from prompts.imagenet_template import openai_imagenet_template

device = 'cuda'

# ── 1. Load a real image ───────────────────────────────────────────────
img_path = '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2009_003747.jpg'

raw = Image.open(img_path).convert('RGB')

# SigLIP2 normalization: mean/std = 0.5
siglip_tf = T.Compose([
    T.Resize((336, 336)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
# CLIP normalization
clip_tf = T.Compose([
    T.Resize((336, 336)),
    T.ToTensor(),
    T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]),
])

img_siglip = siglip_tf(raw).unsqueeze(0).half().to(device)  # (1,3,336,336)
img_clip   = clip_tf(raw).unsqueeze(0).half().to(device)

# ── 2. SigLIP2 ────────────────────────────────────────────────────────
print("Loading SigLIP2 (hf-hub)...")
siglip = create_model('hf-hub:timm/ViT-B-16-SigLIP2', pretrained=None,
                      precision='fp16').to(device).eval()
siglip_tok = get_tokenizer('hf-hub:timm/ViT-B-16-SigLIP2')

# Check model's own logit_scale / logit_bias
if hasattr(siglip, 'logit_scale'):
    print(f"  logit_scale : {siglip.logit_scale.exp().item():.2f}")
if hasattr(siglip, 'logit_bias'):
    print(f"  logit_bias  : {siglip.logit_bias.item():.4f}")

siglip.visual.attn_type = 'plain'

VOC = ['aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow',
       'diningtable','dog','horse','motorbike','person',
       'pottedplant','sheep','sofa','train','tvmonitor']

def encode_text(model, tokenizer, classes):
    feats = []
    with torch.no_grad():
        for cls in classes:
            toks = tokenizer([t(cls) for t in openai_imagenet_template]).to(device)
            f = model.encode_text(toks)
            f = F.normalize(f, dim=-1).mean(0)
            feats.append(F.normalize(f, dim=-1))
    return torch.stack(feats)

siglip_text = encode_text(siglip, siglip_tok, VOC)  # (20, 768)

with torch.no_grad():
    spatial = siglip.visual(img_siglip)  # (1, 441, D) in plain mode

spatial_norm = F.normalize(spatial[0], dim=-1)  # (441, D)
sim = spatial_norm @ siglip_text.T              # (441, 20)

print(f"\n=== [SigLIP2] Spatial token x Text (real dog image) ===")
print(f"  mean={sim.mean().item():.4f}  max={sim.max().item():.4f}  "
      f"min={sim.min().item():.4f}  std={sim.std().item():.4f}")
print("  Per-class max over all tokens:")
for cls, s in zip(VOC, sim.max(0).values):
    marker = " <--" if cls == 'dog' else ""
    print(f"    {cls:15s}: {s.item():.4f}{marker}")

# Pooled reference
pooled = F.normalize(spatial_norm.mean(0), dim=-1)
sim_p = pooled @ siglip_text.T
print(f"\n  Pooled token x Text:")
for cls, s in zip(VOC, sim_p):
    marker = " <--" if cls == 'dog' else ""
    print(f"    {cls:15s}: {s.item():.4f}{marker}")

# ── 3. SigLIP2 global embedding (bypass our custom forward) ──────────
print("\n=== [SigLIP2] Global embedding via standard trunk (no custom attn) ===")
siglip.visual.attn_type = 'proxyclip'  # triggers fallback: trunk(x) + head(x)
with torch.no_grad():
    global_feat = siglip.visual(img_siglip, ex_feats=None)  # (1, D) pooled
    global_feat = F.normalize(global_feat, dim=-1)
sim_g = global_feat @ siglip_text.T
for cls, s in zip(VOC, sim_g[0]):
    marker = " <--" if cls == 'dog' else ""
    print(f"    {cls:15s}: {s.item():.4f}{marker}")
siglip.visual.attn_type = 'plain'  # restore

# ── 4. SigLIP2: simple template instead of 80 openai templates ────────
print("\n=== [SigLIP2] Simple template: 'a photo of a {cls}' ===")
def encode_text_simple(model, tokenizer, classes):
    feats = []
    with torch.no_grad():
        for cls in classes:
            toks = tokenizer([f'a photo of a {cls}']).to(device)
            f = model.encode_text(toks)
            feats.append(F.normalize(f[0], dim=-1))
    return torch.stack(feats)

siglip_text_simple = encode_text_simple(siglip, siglip_tok, VOC)
siglip.visual.attn_type = 'plain'
with torch.no_grad():
    spatial2 = siglip.visual(img_siglip)
spatial2_norm = F.normalize(spatial2[0], dim=-1)
sim2 = spatial2_norm @ siglip_text_simple.T
print(f"  mean={sim2.mean().item():.4f}  max={sim2.max().item():.4f}")
print("  Per-class max:")
for cls, s in zip(VOC, sim2.max(0).values):
    marker = " <--" if cls == 'dog' else ""
    print(f"    {cls:15s}: {s.item():.4f}{marker}")
