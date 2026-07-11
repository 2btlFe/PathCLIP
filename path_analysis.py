#!/usr/bin/env python3
"""
path_analysis.py

Visual & Text path analysis for CLIP ViT-B/16, ViT-L/14, ViT-H/14 on VOC21 val.

Visual paths (blocks 0..n-2, all except the last):
  1. Locality AP      — GT-mask cosine-sim AP (intra vs inter-class patch similarity)
  2. Text-Alignment   — MaskCLIP pixel acc  (single-path / drop-path)
  3. Scale (L1)       — mean L1 norm of path deltas (patch tokens, excl. CLS)

Text paths (all blocks):
  1. Visual-Alignment — ProxyCLIP pixel acc (single-path / drop-path)
  2. Inter-Class Sim  — mean pairwise cosine similarity of class embeddings
  3. Scale (L1)       — mean L1 norm at EoT token position

Usage:
  python path_analysis.py --model vitb16
  python path_analysis.py --model vitl14
  python path_analysis.py --model vith14
"""

import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.metrics import average_precision_score
from collections import defaultdict

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import open_clip
from open_clip.path_weight_policy import PathWeightPolicy

# ── Model configs ─────────────────────────────────────────────────────────────
MODELS = {
    'vitb16':         dict(model_type='ViT-B-16',          pretrained='openai',            crop=224, patch=16),
    'vitb16_openclip':dict(model_type='ViT-B-16',          pretrained='laion2b_s34b_b88k', crop=224, patch=16),
    'vitb16_metaclip':dict(model_type='ViT-B-16-quickgelu',pretrained='metaclip_fullcc',   crop=224, patch=16),
    'vitl14': dict(model_type='ViT-L-14',  pretrained='openai',            crop=336, patch=14),
    'vith14': dict(model_type='ViT-H-14',  pretrained='laion2b_s32b_b79k', crop=336, patch=14),
}

VOC_DIR = '/workspace/hdd0/byeongcheol/TF_dataset/VOC2012'

VOC21_CLASSES = [
    'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike',
    'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor',
]
N_CLS = len(VOC21_CLASSES)

TEMPLATES = ['a photo of a {}.', 'a {}.']

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275,  0.40821073])
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])
DINO_MEAN = torch.tensor([0.485, 0.456, 0.406])
DINO_STD  = torch.tensor([0.229, 0.224, 0.225])

BATCH  = 4
DEVICE = 'cuda'


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data(n, crop, patch):
    grid      = crop // patch
    dino_grid = crop // 8

    txt = os.path.join(VOC_DIR, 'ImageSets', 'Segmentation', 'val.txt')
    with open(txt) as f:
        names = [l.strip() for l in f][:n]

    img_tfm = transforms.Compose([
        transforms.Resize((crop, crop)),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN.tolist(), CLIP_STD.tolist()),
    ])

    imgs, masks_clip, masks_dino = [], [], []
    for name in names:
        ip = os.path.join(VOC_DIR, 'JPEGImages',        f'{name}.jpg')
        mp = os.path.join(VOC_DIR, 'SegmentationClass', f'{name}.png')
        if not (os.path.exists(ip) and os.path.exists(mp)):
            continue
        imgs.append(img_tfm(Image.open(ip).convert('RGB')))
        m = Image.open(mp)
        masks_clip.append(np.array(m.resize((grid,      grid),      Image.NEAREST)))
        masks_dino.append(np.array(m.resize((dino_grid, dino_grid), Image.NEAREST)))

    print(f'  Loaded {len(imgs)} images  clip_grid={grid}  dino_grid={dino_grid}')
    return imgs, masks_clip, masks_dino


# ── Path key lists ────────────────────────────────────────────────────────────
def vis_keys(n_all_blocks):
    """Keys for visual intermediate blocks 0..(n-2), plus 'conv'."""
    n = n_all_blocks - 1
    return ['conv'] + [f'Layer_{i}_{t}' for i in range(n) for t in ('attn', 'ffn')]

def txt_keys(n_blocks):
    return ['embed'] + [f'Layer_{i}_{t}' for i in range(n_blocks) for t in ('attn', 'ffn')]


# ── Visual path capture hook ──────────────────────────────────────────────────
class VisCapture:
    """weight_policy that records path deltas and returns uniform weights."""
    proj_fn = None
    def __init__(self):
        self.paths = {}

    def compute_weights(self, paths, text_features=None, cls_attn=None):
        self.paths = {k: v.detach() for k, v in paths.items()}
        return {k: 1.0 for k in paths}


# ── MaskCLIP inference on arbitrary accumulated s ────────────────────────────
@torch.no_grad()
def run_maskclip(visual, s_lnd, text_feats):
    """
    s_lnd     : (L, B, D_int) LND on GPU  - path sum before last block
    text_feats: (N_cls, D_emb) on GPU
    Returns   : (B, N_patch, N_cls) logits
    """
    last_blk = visual.transformer.resblocks[-1]
    x = visual.custom_attn(last_blk.attn, last_blk.ln_1(s_lnd),
                            clip_type='MaskCLIP')          # (N_patch, B, D_int) LND
    x = x.permute(1, 0, 2)                                # (B, N_patch, D_int)
    x = visual.ln_post(x.float())
    x = x @ visual.proj.float()                           # (B, N_patch, D_emb)
    return F.normalize(x, dim=-1) @ text_feats.T          # (B, N_patch, N_cls)


# ── Pixel accuracy ─────────────────────────────────────────────────────────────
def pixel_acc(logits, masks):
    """
    logits: (B, N, N_cls)  on any device
    masks : list of B (H,W) numpy arrays  (val 0-20 or 255)
    Returns (n_correct, n_total) as ints.
    """
    preds   = logits.argmax(dim=-1).cpu().numpy()
    correct = total = 0
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid   = gt_flat != 255
        correct += int((preds[b][valid] == gt_flat[valid]).sum())
        total   += int(valid.sum())
    return correct, total


# ── Text path capture (manual forward) ───────────────────────────────────────
@torch.no_grad()
def encode_text_capture(model, tokenizer):
    """
    Manual forward of text encoder for all 21 VOC classes (first template).
    Transformer operates in LND; paths are stored as NLD (21, n_ctx, D_int).

    Returns:
      feats      : (21, D_emb) normalized on CPU
      paths_dict : {key -> (21, n_ctx, D_int)} NLD on CPU
      eot_idx    : (21,) int  EoT token index per class
    """
    transformer = model.transformer
    cast_dtype  = transformer.get_cast_dtype()

    toks_list = [tokenizer(TEMPLATES[0].format(cls))[0] for cls in VOC21_CLASSES]
    tokens    = torch.stack(toks_list).to(DEVICE)          # (21, n_ctx)
    eot_idx   = tokens.argmax(dim=-1).cpu()                # (21,)

    x = model.token_embedding(tokens).to(cast_dtype)       # (21, n_ctx, D) NLD
    x = x + model.positional_embedding.to(cast_dtype)
    x = x.permute(1, 0, 2)                                 # NLD → LND: (n_ctx, 21, D)

    attn_mask  = model.attn_mask
    # Store 'embed' in NLD for consistent downstream use
    paths_dict = {'embed': x.permute(1,0,2).detach().cpu()}  # (21, n_ctx, D)

    for idx, r in enumerate(transformer.resblocks):
        x_norm    = r.ln_1(x)                              # (n_ctx, 21, D) LND
        attn_path = r.ls_1(r.attention(q_x=x_norm, attn_mask=attn_mask))
        ffn_path  = r.ls_2(r.mlp(r.ln_2(x + attn_path)))
        # Convert to NLD before storing
        paths_dict[f'Layer_{idx}_attn'] = attn_path.permute(1,0,2).detach().cpu()
        paths_dict[f'Layer_{idx}_ffn']  = ffn_path.permute(1,0,2).detach().cpu()
        x = x + attn_path + ffn_path

    # Final class embeddings
    x = x.permute(1, 0, 2)                                 # LND → NLD
    x = model.ln_final(x)                                  # (21, n_ctx, D)
    x_pool = x[torch.arange(N_CLS), eot_idx.to(DEVICE)]   # (21, D)
    if model.text_projection is not None:
        x_pool = x_pool @ model.text_projection
    feats = F.normalize(x_pool.float(), dim=-1).cpu()      # (21, D_emb)

    return feats, paths_dict, eot_idx


# ── Text ablated encoding ─────────────────────────────────────────────────────
@torch.no_grad()
def encode_text_ablated(model, tokenizer, weights_dict):
    """
    Encode 21 VOC21 classes with text_path_weights = weights_dict.
    Returns (21, D_emb) normalized on GPU.
    """
    model.transformer.active_text_paths = None
    model.transformer.text_path_weights = weights_dict

    feats = []
    for cls in VOC21_CLASSES:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()                # (n_tmpl, D_emb)
        feats.append(F.normalize(f.mean(0), dim=-1))

    model.transformer.text_path_weights = None
    return torch.stack(feats)                              # (21, D_emb) on GPU


# ── ProxyCLIP visual features ─────────────────────────────────────────────────
@torch.no_grad()
def proxyclip_vis_feats(model, dino, batch_gpu, crop):
    """
    batch_gpu : (B, 3, H, W) CLIP-normalized fp16 on GPU
    Returns   : (B, N_dino, D_emb) normalized fp32 on CPU
    """
    cm = CLIP_MEAN.to(DEVICE).view(1,3,1,1).half()
    cs = CLIP_STD.to(DEVICE).view(1,3,1,1).half()
    dm = DINO_MEAN.to(DEVICE).view(1,3,1,1).half()
    ds = DINO_STD.to(DEVICE).view(1,3,1,1).half()
    imgs_dino = ((batch_gpu * cs + cm) - dm) / ds         # (B,3,H,W) fp16

    feat = dino.get_intermediate_layers(imgs_dino.float())[0]  # (B, 1+N_dino, D_dino)

    patch_size = dino.patch_embed.patch_size
    dino_grid  = crop // patch_size
    B          = feat.shape[0]
    ex_feats   = feat[:, 1:].reshape(B, dino_grid, dino_grid, -1).permute(0,3,1,2).half()

    img_feats = model.encode_image(batch_gpu, external_feats=ex_feats, beta=1.2, gamma=3.0)
    return F.normalize(img_feats.float(), dim=-1).cpu()    # (B, N_dino, D_emb)


# ── Inter-class cosine similarity ─────────────────────────────────────────────
def inter_class_sim(feats):
    """feats: (N, D) unit-normalized. Returns mean off-diagonal cosine sim."""
    N   = feats.shape[0]
    sim = feats @ feats.T
    return float((sim.sum() - sim.trace()) / (N * (N - 1)))


# ═══════════════════════════════════════════════════════════════════════════════
def analyze(model_key: str, n_images: int = 200, out_dir: str = 'path_analysis_results'):
    cfg   = MODELS[model_key]
    crop  = cfg['crop']
    patch = cfg['patch']

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  {model_key}  |  {cfg["model_type"]}  |  {cfg["pretrained"]}')
    print(f'  crop={crop}  patch={patch}  clip_grid={crop//patch}  dino_grid={crop//8}')
    print(f'{"="*65}')

    # ── 1. Data ────────────────────────────────────────────────────────────────
    print('\n[1/6] Loading data ...')
    imgs, masks_clip, masks_dino = load_data(n_images, crop, patch)
    N = len(imgs)

    # ── 2. CLIP model ──────────────────────────────────────────────────────────
    print('[2/6] Loading CLIP ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
    model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(cfg['model_type'])
    visual    = model.visual

    n_vis_all  = len(visual.transformer.resblocks)
    n_txt_blks = len(model.transformer.resblocks)
    v_keys     = vis_keys(n_vis_all)
    t_keys     = txt_keys(n_txt_blks)
    print(f'  n_vis_blocks={n_vis_all}  n_txt_blocks={n_txt_blks}')
    print(f'  vis_paths={len(v_keys)}  txt_paths={len(t_keys)}')

    # ── 3. Baseline text features ──────────────────────────────────────────────
    print('[3/6] Baseline text features ...')
    visual.attn_type = 'maskedclip'
    tf_base = []
    for cls in VOC21_CLASSES:
        toks = torch.cat([tokenizer(t.format(cls)) for t in TEMPLATES]).to(DEVICE)
        f = model.encode_text(toks).float()
        tf_base.append(F.normalize(f.mean(0), dim=-1))
    tf_base = torch.stack(tf_base).to(DEVICE)             # (21, D_emb)

    # ── 4. Visual path analysis ────────────────────────────────────────────────
    print('[4/6] Visual paths (MaskCLIP) ...')

    ap_acc   = defaultdict(list)
    l1_acc   = defaultdict(list)
    ts_ctot  = defaultdict(lambda: [0, 0])
    td_ctot  = defaultdict(lambda: [0, 0])
    tb_ctot  = [0, 0]

    capture = VisCapture()
    visual.weight_policy = capture
    visual.attn_type     = 'maskedclip'

    for b0 in range(0, N, BATCH):
        b1     = min(b0 + BATCH, N)
        batch  = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        bmasks = masks_clip[b0:b1]
        B_cur  = b1 - b0

        model.encode_image(batch, external_feats=None, beta=1.2, gamma=3.0)
        paths  = capture.paths   # {key: (L, B, D) LND on GPU}
        s_base = sum(paths.values())

        c, t = pixel_acc(run_maskclip(visual, s_base, tf_base), bmasks)
        tb_ctot[0] += c; tb_ctot[1] += t

        for k in v_keys:
            pk        = paths[k]
            patch_tok = pk[1:, :, :]       # (N_patch, B, D)

            # Scale: L1
            l1_acc[k].append(patch_tok.abs().mean().item())

            # Locality AP
            pf = F.normalize(patch_tok.permute(1,0,2).float(), dim=-1)  # (B, N_patch, D)
            for n in range(B_cur):
                feat = pf[n]
                sim  = (feat @ feat.T).cpu().numpy()
                gt   = bmasks[n].ravel()
                valid   = gt != 255
                queries = np.where(valid & (gt > 0))[0]
                if len(queries) == 0:
                    continue
                aps = []
                for q in queries:
                    pos = (gt == gt[q]) & valid; pos[q] = False
                    neg = (gt != gt[q]) & valid
                    if pos.sum() == 0 or neg.sum() == 0:
                        continue
                    keep = pos | neg
                    lb   = pos[keep].astype(int)
                    if lb.sum() > 0:
                        aps.append(average_precision_score(lb, sim[q][keep]))
                if aps:
                    ap_acc[k].append(np.mean(aps))

            # Text-alignment: single path
            c, t = pixel_acc(run_maskclip(visual, pk, tf_base), bmasks)
            ts_ctot[k][0] += c; ts_ctot[k][1] += t

            # Text-alignment: drop path
            c, t = pixel_acc(run_maskclip(visual, s_base - pk, tf_base), bmasks)
            td_ctot[k][0] += c; td_ctot[k][1] += t

        if (b0 // BATCH) % 10 == 0 or b1 == N:
            print(f'  VIS {b1}/{N}')

    base_vis_acc = tb_ctot[0] / max(tb_ctot[1], 1)
    vis_results  = {'_baseline_acc': float(base_vis_acc)}
    for k in v_keys:
        sa = ts_ctot[k][0] / max(ts_ctot[k][1], 1)
        da = td_ctot[k][0] / max(td_ctot[k][1], 1)
        vis_results[k] = {
            'locality_ap':           float(np.mean(ap_acc[k])) if ap_acc[k] else 0.0,
            'l1_norm':               float(np.mean(l1_acc[k])),
            'text_align_single':     float(sa),
            'text_align_drop':       float(da),
            'text_align_drop_delta': float(base_vis_acc - da),
        }

    visual.weight_policy = None
    torch.cuda.empty_cache()

    # ── 5. Text path capture + L1 ──────────────────────────────────────────────
    print('[5/6] Text paths ...')
    print('  Capturing text path deltas ...')
    _, txt_paths, eot_idx = encode_text_capture(model, tokenizer)
    # txt_paths: {key -> (21, n_ctx, D_int)} NLD on CPU

    txt_l1 = {}
    for k, v in txt_paths.items():
        eot_tok   = v[torch.arange(N_CLS), eot_idx]   # (21, D)
        txt_l1[k] = float(eot_tok.abs().mean().item())

    # ── 6. ProxyCLIP visual features ──────────────────────────────────────────
    print('  Loading DINO ...')
    dino = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8', verbose=False)
    dino.eval().to(DEVICE)

    visual.attn_type     = 'proxyclip'
    visual.weight_policy = None

    all_vf = []
    for b0 in range(0, N, BATCH):
        b1    = min(b0 + BATCH, N)
        batch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        all_vf.append(proxyclip_vis_feats(model, dino, batch, crop))
        if (b0 // BATCH) % 10 == 0 or b1 == N:
            print(f'  VF {b1}/{N}')

    del dino; torch.cuda.empty_cache()

    dino_masks = masks_dino[:N]

    # Baseline text→visual alignment
    base_tc_c = base_tc_t = 0
    img_off = 0
    for vf in all_vf:
        B_cur  = vf.shape[0]
        logits = vf.to(DEVICE) @ tf_base.T
        c, t   = pixel_acc(logits, dino_masks[img_off:img_off+B_cur])
        base_tc_c += c; base_tc_t += t
        img_off   += B_cur
    base_txt_acc = base_tc_c / max(base_tc_t, 1)
    base_ics     = inter_class_sim(tf_base)

    # Per-path text ablation
    tv_s = {}; tv_d = {}; ics_s = {}; ics_d = {}

    for ti, tk in enumerate(t_keys):
        w_single = {k: 0.0 for k in t_keys}; w_single[tk] = 1.0
        w_drop   = {k: 1.0 for k in t_keys}; w_drop[tk]   = 0.0

        for mode, w in (('single', w_single), ('drop', w_drop)):
            tf_abl = encode_text_ablated(model, tokenizer, w)  # (21, D_emb) GPU

            if mode == 'single':
                ics_s[tk] = inter_class_sim(tf_abl)
            else:
                ics_d[tk] = inter_class_sim(tf_abl)

            correct = total = 0
            img_off = 0
            for vf in all_vf:
                B_cur  = vf.shape[0]
                logits = vf.to(DEVICE) @ tf_abl.T
                c, t   = pixel_acc(logits, dino_masks[img_off:img_off+B_cur])
                correct += c; total += t
                img_off += B_cur

            if mode == 'single':
                tv_s[tk] = (correct, total)
            else:
                tv_d[tk] = (correct, total)

        if (ti + 1) % 10 == 0 or ti + 1 == len(t_keys):
            print(f'  TXT {ti+1}/{len(t_keys)}  ({tk})')

    txt_results = {
        '_baseline_acc':           float(base_txt_acc),
        '_baseline_inter_cls_sim': float(base_ics),
    }
    for k in t_keys:
        sc, st = tv_s[k]; dc, dt = tv_d[k]
        sa = sc / max(st, 1); da = dc / max(dt, 1)
        txt_results[k] = {
            'l1_norm':              txt_l1.get(k, 0.0),
            'vis_align_single':     float(sa),
            'vis_align_drop':       float(da),
            'vis_align_drop_delta': float(base_txt_acc - da),
            'inter_cls_sim_single': ics_s.get(k, 0.0),
            'inter_cls_sim_drop':   ics_d.get(k,   0.0),
        }

    result   = {'visual': vis_results, 'text': txt_results}
    out_path = os.path.join(out_dir, f'path_analysis_{model_key}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\n  Saved → {out_path}')
    return result


# ── Pretty report ──────────────────────────────────────────────────────────────
def report(result, model_key):
    vis = result['visual']
    txt = result['text']

    n_vis = max((int(k.split('_')[1]) for k in vis if k.startswith('Layer_')), default=-1) + 1
    n_txt = max((int(k.split('_')[1]) for k in txt if k.startswith('Layer_')), default=-1) + 1

    def region(i, n):
        t = i / n
        return 'early' if t < 1/3 else ('mid' if t < 2/3 else 'late')

    W   = 120
    sep = '─' * W
    print(f'\n{"="*W}')
    print(f'  PATH ANALYSIS  |  {model_key}')
    print(f'{"="*W}')

    def fmtv(k, d):
        return (f"  {k:28s}  {d['locality_ap']:10.4f}  {d['l1_norm']:8.5f}"
                f"  {d['text_align_single']:9.4f}  {d['text_align_drop']:9.4f}"
                f"  {d['text_align_drop_delta']:+8.4f}")

    print(f'\n[VISUAL]  baseline_acc={vis["_baseline_acc"]:.4f}  n_intermediate_layers={n_vis}')
    print(sep)
    print(f'  {"Key":28s}  {"LocalityAP":>10s}  {"L1Norm":>8s}  {"T_single":>9s}'
          f'  {"T_drop":>9s}  {"ΔT_drop":>8s}')
    print(sep)
    if 'conv' in vis:
        print(fmtv('conv', vis['conv'])); print(sep)
    for r in ('early', 'mid', 'late'):
        for tp in ('attn', 'ffn'):
            for i in range(n_vis):
                k = f'Layer_{i}_{tp}'
                if region(i, n_vis) == r and k in vis:
                    print(fmtv(k, vis[k]))
        print(sep)

    def fmtt(k, d):
        return (f"  {k:28s}  {d['l1_norm']:8.5f}"
                f"  {d['vis_align_single']:9.4f}  {d['vis_align_drop']:9.4f}"
                f"  {d['vis_align_drop_delta']:+8.4f}"
                f"  {d['inter_cls_sim_single']:7.4f}  {d['inter_cls_sim_drop']:7.4f}")

    print(f'\n[TEXT]  baseline_acc={txt["_baseline_acc"]:.4f}'
          f'  baseline_ICS={txt["_baseline_inter_cls_sim"]:.4f}'
          f'  n_text_layers={n_txt}')
    print(sep)
    print(f'  {"Key":28s}  {"L1Norm":>8s}  {"V_single":>9s}  {"V_drop":>9s}'
          f'  {"ΔV_drop":>8s}  {"ICS_s":>7s}  {"ICS_d":>7s}')
    print(sep)
    if 'embed' in txt:
        print(fmtt('embed', txt['embed'])); print(sep)
    for r in ('early', 'mid', 'late'):
        for tp in ('attn', 'ffn'):
            for i in range(n_txt):
                k = f'Layer_{i}_{tp}'
                if region(i, n_txt) == r and k in txt:
                    print(fmtt(k, txt[k]))
        print(sep)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',       required=True, choices=list(MODELS.keys()))
    parser.add_argument('--n-images',    type=int, default=200)
    parser.add_argument('--out-dir',     default='path_analysis_results')
    parser.add_argument('--report-only', action='store_true',
                        help='Print report from saved JSON without re-running.')
    args = parser.parse_args()

    if args.report_only:
        fp = os.path.join(args.out_dir, f'path_analysis_{args.model}.json')
        with open(fp) as f:
            result = json.load(f)
    else:
        result = analyze(args.model, n_images=args.n_images, out_dir=args.out_dir)

    report(result, args.model)
