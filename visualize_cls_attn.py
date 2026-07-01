"""Visualize CLS attention routing: verify per-patch object/background detection."""
import sys
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from open_clip import create_model
from open_clip.path_weight_policy import PathWeightPolicy


# ── Config ─────────────────────────────────────────────────────────────────
IMG_PATHS = [
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000032.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000039.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000042.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000061.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000123.jpg',
]
CAR_ATTN_LAYER = 6
CAR_ALPHA      = 0.3
PATCH_SIZE     = 16
CROP_SIZE      = 336          # must be divisible by patch_size
OUT_PATH       = 'cls_attn_visualization.png'
# ───────────────────────────────────────────────────────────────────────────


# CLIP normalisation / denormalisation
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])
preprocess = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def denorm(t):
    """(C, H, W) normalised → uint8 (H, W, C)."""
    t = t * STD[:, None, None] + MEAN[:, None, None]
    return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def extract_cls_attn(visual, img_tensor, target_layer):
    """Run forward; intercept CLS attention at target_layer. Returns (H_grid, W_grid) map."""
    captured = {}
    orig_forward = visual.forward

    # We patch the loop inside VisionTransformer by temporarily overriding weight_policy
    policy = PathWeightPolicy('cls_attn_routing', n_layers=11,
                              car_attn_layer=target_layer,
                              car_late_start=8, car_alpha=CAR_ALPHA,
                              car_normalize='rank')
    old_policy = visual.weight_policy
    visual.weight_policy = policy

    orig_compute = policy.compute_weights
    def hook(paths, text_features=None, cls_attn=None):
        captured['cls_attn'] = cls_attn   # (B, N_patches)
        return orig_compute(paths, text_features, cls_attn)
    policy.compute_weights = hook

    with torch.no_grad():
        visual(img_tensor)

    visual.weight_policy = old_policy
    return captured.get('cls_attn')   # (1, N_patches)


def make_heatmap(values_1d, h, w, colormap='hot'):
    """1-D patch values → (h, w, 3) uint8 image."""
    grid = values_1d.reshape(h, w).numpy()
    grid_norm = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
    rgba = cm.get_cmap(colormap)(grid_norm)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def overlay(img_rgb, heatmap, alpha=0.55):
    """Blend heatmap onto image."""
    return (img_rgb.astype(float) * (1 - alpha) + heatmap.astype(float) * alpha).clip(0, 255).astype(np.uint8)


# ── Main ───────────────────────────────────────────────────────────────────
device = torch.device('cuda')
model  = create_model('ViT-B/16', pretrained='openai', precision='fp16').to(device).eval()
visual = model.visual
visual.attn_type = 'clearclip'
visual.text_features_for_policy = None

n_patches_side = CROP_SIZE // PATCH_SIZE   # e.g., 21 for 336/16

cols = 5          # raw | L4 | L5 | L6 | scale
n_imgs = len(IMG_PATHS)
fig, axes = plt.subplots(n_imgs, cols, figsize=(cols * 3.2, n_imgs * 3.2))
fig.suptitle(f'CLS Attention Routing  (α={CAR_ALPHA})', fontsize=13, y=1.01)

col_titles = ['Original', 'CLS-attn L4', 'CLS-attn L5', 'CLS-attn L6',
              f'Suppression scale\n(L6, α={CAR_ALPHA})']

for col_idx, title in enumerate(col_titles):
    axes[0, col_idx].set_title(title, fontsize=9)

for row, img_path in enumerate(IMG_PATHS):
    img_pil = Image.open(img_path).convert('RGB')
    img_t   = preprocess(img_pil).unsqueeze(0).half().to(device)
    img_np  = denorm(preprocess(img_pil))

    # Col 0: original
    axes[row, 0].imshow(img_np)
    axes[row, 0].axis('off')
    axes[row, 0].set_ylabel(os.path.basename(img_path)[:14], fontsize=7, rotation=0, labelpad=60)

    # Cols 1-3: CLS attention at layers 4, 5, 6
    for col, layer in enumerate([4, 5, 6]):
        ca = extract_cls_attn(visual, img_t, layer)   # (1, N)
        ca_cpu = ca[0].float().cpu()

        # Rank normalise
        ranks = ca_cpu.argsort().argsort().float() / (len(ca_cpu) - 1)   # [0,1]
        hm = make_heatmap(ranks, n_patches_side, n_patches_side, colormap='hot')
        hm_up = np.array(Image.fromarray(hm).resize((CROP_SIZE, CROP_SIZE), Image.NEAREST))
        axes[row, col + 1].imshow(overlay(img_np, hm_up, alpha=0.6))
        axes[row, col + 1].axis('off')

    # Col 4: per-patch suppression scale (layer 6)
    ca = extract_cls_attn(visual, img_t, 6)
    ca_cpu = ca[0].float().cpu()
    ranks = ca_cpu.argsort().argsort().float() / (len(ca_cpu) - 1)
    scale = 1.0 - (1.0 - CAR_ALPHA) * ranks   # ∈ [α, 1] — lower = more suppression
    hm_scale = make_heatmap(1.0 - scale, n_patches_side, n_patches_side, colormap='Blues')  # higher = more suppression
    hm_scale_up = np.array(Image.fromarray(hm_scale).resize((CROP_SIZE, CROP_SIZE), Image.NEAREST))
    axes[row, 4].imshow(overlay(img_np, hm_scale_up, alpha=0.6))
    axes[row, 4].axis('off')

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=110, bbox_inches='tight')
print(f'Saved → {OUT_PATH}')
