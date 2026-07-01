"""Enhanced visualization: single layer vs. average-of-layers CLS attention."""
import sys, os, torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from open_clip import create_model
from open_clip.transformer import VisionTransformer

MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])
preprocess = transforms.Compose([
    transforms.Resize((336, 336)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def denorm(t):
    t = t * STD[:, None, None] + MEAN[:, None, None]
    return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)

def rank_norm(v):
    return v.argsort().argsort().float() / max(len(v) - 1, 1)

def heatmap_overlay(img_np, values_1d, h, w, alpha=0.6, cmap='hot'):
    grid = rank_norm(values_1d).reshape(h, w).numpy()
    rgba = cm.get_cmap(cmap)(grid)
    hm = (rgba[:, :, :3] * 255).astype(np.uint8)
    hm_up = np.array(Image.fromarray(hm).resize((336, 336), Image.NEAREST))
    return (img_np * (1-alpha) + hm_up * alpha).clip(0,255).astype(np.uint8)


def extract_all_cls_attn(visual, img_t, layers=(4, 5, 6)):
    """Capture CLS attention at multiple layers in ONE forward pass."""
    captured = {}

    # Temporarily patch VisionTransformer.forward to intercept all target layers
    original_resblocks = visual.transformer.resblocks

    class CapturingWrapper:
        def __init__(self, blk, layer_idx):
            self.blk = blk
            self.layer_idx = layer_idx
        def __call__(self, x):
            return self.blk(x)

    cls_attns = {l: None for l in layers}

    # Monkey-patch approach: wrap each target block
    x = img_t
    B, nc, w, h = img_t.shape
    x = visual.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    from open_clip.transformer import _expand_token
    x = torch.cat([_expand_token(visual.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
    if x.shape[1] != visual.positional_embedding.shape[0]:
        x = x + visual.interpolate_pos_encoding(x, w, h).to(x.dtype)
    else:
        x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)  # NLD -> LND

    with torch.no_grad():
        for idx, blk in enumerate(visual.transformer.resblocks[:-1]):
            x_norm = blk.ln_1(x)
            if idx in layers:
                _, attn_w = blk.attn(x_norm, x_norm, x_norm, need_weights=True)
                cls_attns[idx] = attn_w[0, 0, 1:].float().cpu()  # (N_patches,)
            attn_path = blk.ls_1(blk.attention(q_x=x_norm))
            ffn_path  = blk.ls_2(blk.mlp(blk.ln_2(x + attn_path)))
            x = x + attn_path + ffn_path

    return cls_attns


IMG_PATHS = [
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000032.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000039.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000042.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000061.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000123.jpg',
]

device = torch.device('cuda')
model  = create_model('ViT-B/16', pretrained='openai', precision='fp16').to(device).eval()
visual = model.visual
visual.attn_type = 'clearclip'
visual.weight_policy = None

LAYERS = (4, 5, 6)
N_SIDE = 336 // 16   # 21

# Columns: original | L4 | L5 | L6 | avg(L4,L5,L6)
COLS = len(LAYERS) + 2
fig, axes = plt.subplots(len(IMG_PATHS), COLS, figsize=(COLS * 3.0, len(IMG_PATHS) * 3.0))
col_titles = ['Original'] + [f'CLS-attn L{l}' for l in LAYERS] + ['avg(L4+L5+L6)']
for ci, t in enumerate(col_titles):
    axes[0, ci].set_title(t, fontsize=9)

for row, img_path in enumerate(IMG_PATHS):
    img_pil = Image.open(img_path).convert('RGB')
    img_t   = preprocess(img_pil).unsqueeze(0).half().to(device)
    img_np  = denorm(preprocess(img_pil))

    cls_attns = extract_all_cls_attn(visual, img_t, layers=LAYERS)

    axes[row, 0].imshow(img_np)
    axes[row, 0].axis('off')

    for ci, layer in enumerate(LAYERS):
        ca = cls_attns[layer]
        axes[row, ci+1].imshow(heatmap_overlay(img_np, ca, N_SIDE, N_SIDE))
        axes[row, ci+1].axis('off')

    # Average across layers
    ca_avg = torch.stack([cls_attns[l] for l in LAYERS]).mean(0)
    axes[row, COLS-1].imshow(heatmap_overlay(img_np, ca_avg, N_SIDE, N_SIDE))
    axes[row, COLS-1].axis('off')

plt.tight_layout()
plt.savefig('cls_attn_v2.png', dpi=110, bbox_inches='tight')
print('Saved → cls_attn_v2.png')
