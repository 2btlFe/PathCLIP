"""Compare early (4-6) vs late (8-10) CLS attention as object masks."""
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

def overlay(img, vals, h, w, alpha=0.65, cmap='hot'):
    grid = rank_norm(vals).reshape(h, w).numpy()
    rgba = cm.get_cmap(cmap)(grid)
    hm = np.array(Image.fromarray((rgba[:,:,:3]*255).astype(np.uint8)).resize((336,336),Image.NEAREST))
    return (img*(1-alpha)+hm*alpha).clip(0,255).astype(np.uint8)

def extract_cls_attns(visual, img_t, layers):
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
        for idx, blk in enumerate(visual.transformer.resblocks[:-1]):
            x_norm = blk.ln_1(x)
            if idx in layers:
                _, aw = blk.attn(x_norm, x_norm, x_norm, need_weights=True)
                result[idx] = aw[0, 0, 1:].float().cpu()  # CLS→patches
            attn_path = blk.ls_1(blk.attention(q_x=x_norm))
            x = x + attn_path + blk.ls_2(blk.mlp(blk.ln_2(x + attn_path)))
    return result

IMG_PATHS = [
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000032.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000039.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000042.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000061.jpg',
    '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages/2007_000123.jpg',
]
ALL_LAYERS = (4, 5, 6, 8, 9)
N = 336 // 16

device = torch.device('cuda')
model = create_model('ViT-B/16', pretrained='openai', precision='fp16').to(device).eval()
visual = model.visual
visual.attn_type = 'clearclip'
visual.weight_policy = None

# Cols: orig | L4 | L5 | L6 | avg(4-6) | L8 | L9 | avg(8-9)
fig, axes = plt.subplots(len(IMG_PATHS), 8, figsize=(8*2.8, len(IMG_PATHS)*2.8))
titles = ['Original','L4','L5','L6','avg\n(4-6)','L8','L9','avg\n(8-9)']
for c,t in enumerate(titles): axes[0,c].set_title(t, fontsize=8)

for row, img_path in enumerate(IMG_PATHS):
    img_pil = Image.open(img_path).convert('RGB')
    img_t = preprocess(img_pil).unsqueeze(0).half().to(device)
    img_np = denorm(preprocess(img_pil))
    cas = extract_cls_attns(visual, img_t, layers=ALL_LAYERS)

    axes[row, 0].imshow(img_np); axes[row, 0].axis('off')
    for ci, l in enumerate([4, 5, 6]):
        axes[row, ci+1].imshow(overlay(img_np, cas[l], N, N)); axes[row, ci+1].axis('off')
    avg_early = torch.stack([cas[l] for l in [4,5,6]]).mean(0)
    axes[row, 4].imshow(overlay(img_np, avg_early, N, N)); axes[row, 4].axis('off')
    for ci, l in enumerate([8, 9]):
        axes[row, ci+5].imshow(overlay(img_np, cas[l], N, N)); axes[row, ci+5].axis('off')
    avg_late = torch.stack([cas[l] for l in [8, 9]]).mean(0)
    axes[row, 7].imshow(overlay(img_np, avg_late, N, N)); axes[row, 7].axis('off')

plt.tight_layout()
plt.savefig('cls_attn_v3.png', dpi=100, bbox_inches='tight')
print('Saved → cls_attn_v3.png')
