"""CLS attention at every layer (0-10) for a set of VOC images."""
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
from open_clip.transformer import _expand_token

MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])
preprocess = transforms.Compose([
    transforms.Resize((336, 336)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
def denorm(t):
    t = t * STD[:, None, None] + MEAN[:, None, None]
    return (t.clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)

def rank_norm(v):
    return v.argsort().argsort().float() / max(len(v)-1, 1)

def overlay(img, vals, h, w, alpha=0.65):
    grid = rank_norm(vals).reshape(h, w).numpy()
    rgba = cm.get_cmap('hot')(grid)
    hm = np.array(Image.fromarray((rgba[:,:,:3]*255).astype(np.uint8)).resize((336,336), Image.NEAREST))
    return (img*(1-alpha) + hm*alpha).clip(0,255).astype(np.uint8)

def extract_all_layers(visual, img_t):
    """Extract CLS attention at layers 0-10 in one forward pass."""
    B, nc, w, h = img_t.shape
    x = visual.conv1(img_t)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([_expand_token(visual.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
    if x.shape[1] != visual.positional_embedding.shape[0]:
        x = x + visual.interpolate_pos_encoding(x, w, h).to(x.dtype)
    else:
        x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x).permute(1, 0, 2)  # LND

    result = {}
    with torch.no_grad():
        for idx, blk in enumerate(visual.transformer.resblocks[:-1]):  # layers 0-10
            x_norm = blk.ln_1(x)
            _, aw = blk.attn(x_norm, x_norm, x_norm, need_weights=True)
            result[idx] = aw[0, 0, 1:].float().cpu()   # CLS→patches, (N_patches,)
            attn_path = blk.ls_1(blk.attention(q_x=x_norm))
            x = x + attn_path + blk.ls_2(blk.mlp(blk.ln_2(x + attn_path)))
    return result   # dict {0..10: tensor(N,)}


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

N_LAYERS = 11
N_SIDE   = 336 // 16   # 21
COLS     = 1 + N_LAYERS  # orig + 11 layers

fig, axes = plt.subplots(len(IMG_PATHS), COLS,
                         figsize=(COLS * 2.4, len(IMG_PATHS) * 2.4))
axes[0, 0].set_title('Original', fontsize=8)
for l in range(N_LAYERS):
    axes[0, l+1].set_title(f'L{l}', fontsize=8)

for row, img_path in enumerate(IMG_PATHS):
    img_pil = Image.open(img_path).convert('RGB')
    img_t   = preprocess(img_pil).unsqueeze(0).half().to(device)
    img_np  = denorm(preprocess(img_pil))

    cas = extract_all_layers(visual, img_t)

    axes[row, 0].imshow(img_np)
    axes[row, 0].axis('off')
    axes[row, 0].set_ylabel(os.path.basename(img_path)[:16], fontsize=6,
                            rotation=0, labelpad=60, va='center')

    for l in range(N_LAYERS):
        axes[row, l+1].imshow(overlay(img_np, cas[l], N_SIDE, N_SIDE))
        axes[row, l+1].axis('off')

plt.suptitle('CLS attention (rank-normalised) — layers 0-10', fontsize=11, y=1.01)
plt.tight_layout()
out = 'cls_attn_all_layers.png'
plt.savefig(out, dpi=100, bbox_inches='tight')
print(f'Saved → {out}')
