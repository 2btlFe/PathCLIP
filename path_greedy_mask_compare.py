#!/usr/bin/env python3
"""
path_greedy_mask_compare.py

4-way greedy path-weight comparison using a fixed foreground mask (L3+L4 CLS-attn + K-means).

Objectives (all normalised so baseline = 0, improvement = positive):
  A: mask_IM only        — maximise text IM in foreground mask
  B: retention only      — preserve baseline class-prob distribution in mask
  C: mask_IM + ret       — equal blend (no locality)
  D: loc(capped) + IM+ret — add locality but cap upside at 0 (only penalise if worse)

Round-based annealing: candidate floor decreases each round.
  e.g. floors=[0.5, 0.3, 0.0, 0.0, 0.0] → round 1 uses [0.5..1.0], round 3+ uses [0.0..1.0]

Components (all normalised to 0 at baseline, positive = better):
  im_rel(w)  = (mask_IM(w) - b_im)  / abs(b_im)   in [-1, ∞)
  ret_rel(w) = retention(w) - 1.0                  in [-1, 0]
  loc_rel(w) = min(0, (loc(w) - b_loc) / |b_loc|)  only penalises degradation

Usage:
  CUDA_VISIBLE_DEVICES=0 python path_greedy_mask_compare.py --n-images 150 --n-rounds 5
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/workspace/ssd0/byeongcheol/pathclip/PathCLIP')
import path_analysis as pa
from imagenet_s_utils import IMAGENET_S_ROOTS, build_classes
import open_clip
from path_greedy_autoregressive_weights_unsup import MODELS

DEVICE     = 'cuda'
CANDIDATES = [round(i * 0.1, 1) for i in range(11)]   # 0.0, 0.1, ..., 1.0

# ── args ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--model',          default='vitb16',
               choices=['vitb16', 'vitb16_openclip', 'vitb16_metaclip'])
p.add_argument('--dataset-size',   type=int,   default=300)
p.add_argument('--n-images',        type=int,   default=150)
p.add_argument('--n-clusters',      type=int,   default=5)
p.add_argument('--attn-layers',     default='3,4')
p.add_argument('--pseudo-paths',    default='Layer_3_attn,Layer_4_attn')
p.add_argument('--entropy-temp',    type=float, default=15.0)
p.add_argument('--n-rounds',        type=int,   default=5)
p.add_argument('--anneal-floors',   default='0.5,0.3,0.0,0.0,0.0',
               help='Floor of candidate set per round (comma-separated, length = n_rounds). '
                    'Round 1 uses [floor..1.0], later rounds open up to [0.0..1.0].')
p.add_argument('--pair-lambda',     type=float, default=1.0,
               help='Penalty strength for attn/ffn pairwise constraint.')
p.add_argument('--pair-delta',      type=float, default=0.2,
               help='Margin δ: pairs within δ are free, beyond δ get penalised.')
p.add_argument('--objectives',      default=None,
               help='Comma-separated list of objectives to run (default: all).')
p.add_argument('--search-mode',     default='path', choices=['path', 'layer'],
               help='"path": per-path greedy (23 units); "layer": joint (attn,ffn) per layer (12 units).')
p.add_argument('--joint-filter',    action='store_true',
               help='In layer mode, skip pairs where |c_attn - c_ffn| > pair-delta.')
p.add_argument('--seed',            type=int,   default=42)
p.add_argument('--out-dir',         default='path_analysis_results')
args = p.parse_args()

# parse annealing floors (pad/truncate to n_rounds)
_raw_floors = [float(x) for x in args.anneal_floors.split(',')]
ANNEAL_FLOORS = (_raw_floors + [0.0] * args.n_rounds)[:args.n_rounds]

def candidates_for_round(rnd):
    """Return candidate list for round `rnd` (0-indexed), filtered by floor."""
    floor = ANNEAL_FLOORS[rnd]
    return [c for c in CANDIDATES if c >= floor]

np.random.seed(args.seed)
torch.manual_seed(args.seed)

PSEUDO_KEYS = args.pseudo_paths.split(',')
ATT_LAYERS  = [int(x) for x in args.attn_layers.split(',')]
TEMP        = args.entropy_temp

print(f'=== path_greedy_mask_compare  {args.model} ===')
print(f'  candidates: {CANDIDATES}')
print(f'  mask: K={args.n_clusters}, CLS-attn L{ATT_LAYERS}')

# ── model & data ──────────────────────────────────────────────────────────────
cfg   = MODELS[args.model]
root  = IMAGENET_S_ROOTS[args.dataset_size]
crop, patch = cfg['crop'], cfg['patch']

model, _, _ = open_clip.create_model_and_transforms(
    cfg['model_type'], pretrained=cfg['pretrained'], precision='fp16')
model.eval().to(DEVICE)
model.requires_grad_(False)
visual    = model.visual
visual.attn_type = 'maskedclip'
tokenizer = open_clip.get_tokenizer(cfg['model_type'])

wnids, classes_withbg = build_classes(root, include_background=True)
classes_nobg = classes_withbg[1:]
imgs, masks_clip, _, _ = pa.load_data(root, wnids, args.n_images, crop, patch,
                                       include_background=False)
N       = len(imgs)
grid    = crop // patch
N_patch = grid * grid
n_cls   = len(classes_nobg)
print(f'  {N} images, grid {grid}×{grid}, {n_cls} classes')

# ── text prototypes ───────────────────────────────────────────────────────────
print('  Building text prototypes...')
with torch.no_grad():
    feats = []
    for cls in classes_nobg:
        toks = torch.cat([tokenizer(t.format(cls)) for t in pa.TEMPLATES]).to(DEVICE)
        feats.append(F.normalize(model.encode_text(toks).float().mean(0), dim=-1))
tf_nobg = torch.stack(feats).to(DEVICE)

# ── CLS→patch attention hook ──────────────────────────────────────────────────
cls_attn_store = {li: [] for li in ATT_LAYERS}

def make_cls_hook(li):
    def hook(module, inp, output):
        x = inp[0].detach().float()
        L, B, D = x.shape
        nh = module.num_heads; hd = D // nh
        q, k, _ = F.linear(x, module.in_proj_weight.float(),
                            module.in_proj_bias.float()).chunk(3, dim=-1)
        q = q.contiguous().view(L, B*nh, hd).transpose(0, 1)
        k = k.contiguous().view(L, B*nh, hd).transpose(0, 1)
        attn = F.softmax(torch.bmm(q, k.transpose(1,2)) * (hd**-0.5), dim=-1)
        cls_attn_store[li].append(attn.view(B, nh, L, L).mean(1)[:, 0, 1:].cpu())
    return hook

handles = [visual.transformer.resblocks[li].attn.register_forward_hook(make_cls_hook(li))
           for li in ATT_LAYERS]

# ── capture paths ─────────────────────────────────────────────────────────────
print('  Capturing vision paths...')
path_keys = pa.vis_keys(len(visual.transformer.resblocks))
vis_cap   = pa.VisCapture()
visual.weight_policy = vis_cap
all_patch = {k: [] for k in path_keys}

with torch.no_grad():
    for b0 in range(0, N, pa.BATCH):
        b1 = min(b0 + pa.BATCH, N)
        bch = torch.stack(imgs[b0:b1]).to(DEVICE).half()
        model.encode_image(bch, external_feats=None, beta=1.2, gamma=3.0)
        for k in path_keys:
            all_patch[k].append(vis_cap.paths[k][1:].float().cpu())

for h in handles:
    h.remove()

gpu_paths = {k: torch.cat(all_patch[k], dim=1).to(DEVICE) for k in path_keys}
_, _, D_int = gpu_paths[path_keys[0]].shape
base_sum    = sum(gpu_paths[k].float() for k in path_keys)

cls_attn_map = np.stack(
    [torch.cat(cls_attn_store[li], dim=0).numpy() for li in ATT_LAYERS], axis=0
).mean(0)   # (N, N_patch)

# ── MaskCLIP embed ────────────────────────────────────────────────────────────
last_blk   = visual.transformer.resblocks[-1]
attn_layer = last_blk.attn
num_heads  = attn_layer.num_heads
_mask_eye  = torch.full((N_patch, N_patch), float('-inf'), device=DEVICE, dtype=torch.float16)
_mask_eye.fill_diagonal_(0.0)
_aw        = F.softmax(_mask_eye, dim=-1)

@torch.no_grad()
def embed_from_cumsum(cumsum_fp32):
    s     = cumsum_fp32.half()
    cls_z = torch.zeros((1, N, D_int), dtype=s.dtype, device=DEVICE)
    s_lnd = torch.cat([cls_z, s], dim=0)
    x     = last_blk.ln_1(s_lnd)
    _, B, D = x.shape
    hd    = D // num_heads
    _, _, v = F.linear(x, attn_layer.in_proj_weight,
                        attn_layer.in_proj_bias).chunk(3, dim=-1)
    v   = v.contiguous().view(-1, B * num_heads, hd).transpose(0, 1)
    v_p = v[:, 1:, :]
    aw  = _aw.unsqueeze(0).expand(B * num_heads, -1, -1)
    out = torch.bmm(aw.float(), v_p.float())
    out = out.half().transpose(0, 1).contiguous().view(-1, B, D)
    out = attn_layer.out_proj(out).permute(1, 0, 2)
    out = visual.ln_post(out.float()) @ visual.proj.float()
    return F.normalize(out, dim=-1)                    # (N, N_patch, D_emb)

# ── foreground masks ──────────────────────────────────────────────────────────
print('  Computing foreground masks...')
with torch.no_grad():
    pseudo_feat = embed_from_cumsum(
        sum(gpu_paths[k] for k in PSEUDO_KEYS)).cpu().float().numpy()

fg_masks       = []
cluster_labels = []   # full K-means label map per image (for cluster_IM)
for i in range(N):
    km     = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=0)
    labels = km.fit_predict(pseudo_feat[i])
    ca     = cls_attn_map[i]
    overlap = np.array([ca[labels == c].mean() if (labels==c).any() else 0.
                        for c in range(args.n_clusters)])
    fg_masks.append(labels == int(np.argmax(overlap)))
    cluster_labels.append(labels)

fg_torch      = [torch.from_numpy(m).to(DEVICE) for m in fg_masks]
cluster_torch = [torch.from_numpy(l).to(DEVICE) for l in cluster_labels]
print(f'  FG: mean={np.mean([m.sum() for m in fg_masks]):.1f} patches/img')

# ── pseudo-GT affinity for locality ──────────────────────────────────────────
print('  Building pseudo-GT affinity...')
with torch.no_grad():
    e_ref    = embed_from_cumsum(sum(gpu_paths[k] for k in PSEUDO_KEYS))
    A_pseudo = torch.bmm(e_ref, e_ref.transpose(1, 2))
    eye_mask = (~torch.eye(N_patch, dtype=torch.bool, device=DEVICE)
                .unsqueeze(0).expand(N, -1, -1))

# ── baseline probs in mask ────────────────────────────────────────────────────
# Store as proper probability vectors (sum=1) for KLD computation.
print('  Computing baseline mask probs...')
with torch.no_grad():
    e_base = embed_from_cumsum(base_sum)
    base_probs = []
    for i in range(N):
        logits = e_base[i][fg_torch[i]] @ tf_nobg.T * TEMP
        p      = F.softmax(logits, dim=-1).mean(0)   # (n_cls,), sums to 1
        base_probs.append(p)                          # keep as prob vector (not L2-normed)

# ── evaluate ──────────────────────────────────────────────────────────────────
eps = 1e-8

@torch.no_grad()
def evaluate(cumsum_fp32):
    e_w = embed_from_cumsum(cumsum_fp32)

    # locality  (negative, higher = better)
    A_w      = torch.bmm(e_w, e_w.transpose(1, 2))
    locality = -((A_w - A_pseudo)**2)[eye_mask].mean().item()

    # mask_IM + confidence + hybrid_IM + cluster_IM + retention (KLD)
    im_scores, conf_scores, hyb_scores, clust_scores, ret_scores = [], [], [], [], []
    for i in range(N):
        # all-patch probs
        logits_all = e_w[i] @ tf_nobg.T * TEMP        # (N_patch, n_cls)
        probs_all  = F.softmax(logits_all, dim=-1)
        mean_p_all = probs_all.mean(0)
        div_all_H  = -(mean_p_all * (mean_p_all + eps).log()).sum().item()

        # fg-only probs
        e_fg = e_w[i][fg_torch[i]]
        if e_fg.shape[0] == 0:
            continue
        logits_fg = e_fg @ tf_nobg.T * TEMP
        probs_fg  = F.softmax(logits_fg, dim=-1)
        mean_p_fg = probs_fg.mean(0)

        # mask IM (fg diversity & fg confidence)
        global_H_fg = -(mean_p_fg * (mean_p_fg + eps).log()).sum().item()
        patch_H_fg  = -(probs_fg * (probs_fg + eps).log()).sum(1).mean().item()
        im_scores.append(global_H_fg - patch_H_fg)

        # confidence: -E[H(fg patches)]
        conf_scores.append(-patch_H_fg)

        # hybrid IM: diversity from ALL patches, confidence from fg only
        hyb_scores.append(div_all_H - patch_H_fg)

        # cluster IM: IM at the cluster level (k cluster means as units)
        cl = cluster_torch[i]                          # (N_patch,) cluster labels
        cluster_means = []
        for c in range(args.n_clusters):
            mask_c = (cl == c)
            if mask_c.any():
                cluster_means.append(probs_all[mask_c].mean(0))   # (n_cls,)
        if cluster_means:
            cm     = torch.stack(cluster_means)                    # (k, n_cls)
            marg   = cm.mean(0)                                    # (n_cls,)
            div_H  = -(marg * (marg + eps).log()).sum().item()     # inter-cluster diversity
            conf_H = -(cm * (cm + eps).log()).sum(1).mean().item() # intra-cluster confidence
            clust_scores.append(div_H - conf_H)

        # retention: -KL(p_base || p_w) over fg mean
        p_b = base_probs[i]
        kld = (p_b * torch.log((p_b + eps) / (mean_p_fg + eps))).sum().item()
        ret_scores.append(-kld)

    return {
        'loc':   locality,
        'im':    float(np.mean(im_scores))    if im_scores    else 0.,
        'conf':  float(np.mean(conf_scores))  if conf_scores  else 0.,
        'hyb':   float(np.mean(hyb_scores))   if hyb_scores   else 0.,
        'clust': float(np.mean(clust_scores)) if clust_scores else 0.,  # cluster-level IM
        'ret':   float(np.mean(ret_scores))   if ret_scores   else 0.,
    }

# ── baseline ──────────────────────────────────────────────────────────────────
print('\n  Computing baseline...')
t0     = time.time()
v_base = evaluate(base_sum)
t_eval = time.time() - t0
b_loc, b_im, b_conf, b_hyb, b_clust = (
    v_base['loc'], v_base['im'], v_base['conf'], v_base['hyb'], v_base['clust'])

print(f'  baseline: loc={b_loc:.5f}  im={b_im:.5f}  conf={b_conf:.5f}  '
      f'hyb={b_hyb:.5f}  clust={b_clust:.5f}  ret(-KLD)={v_base["ret"]:.5f}')
_n_cand_total = sum(len(candidates_for_round(r)) for r in range(args.n_rounds))
print(f'  time/eval={t_eval:.3f}s  '
      f'est={(_n_cand_total*len(path_keys)*4)*t_eval/60:.1f}min')
print(f'  anneal floors: {ANNEAL_FLOORS}  '
      f'→ cand sizes: {[len(candidates_for_round(r)) for r in range(args.n_rounds)]}')

def build_cumsum(w_dict):
    cs = base_sum.clone()
    for k in path_keys:
        if abs(w_dict[k] - 1.0) > 1e-9:
            cs -= (1.0 - w_dict[k]) * gpu_paths[k].float()
    return cs

def rel_scores(v):
    """Relative change from baseline; 0 at baseline, positive = better.
    Returns: (im_rel, conf_rel, hyb_rel, clust_rel, ret_rel, loc_rel)
    """
    im_rel    = (v['im']    - b_im)    / abs(b_im)
    conf_rel  = (v['conf']  - b_conf)  / abs(b_conf)
    hyb_rel   = (v['hyb']   - b_hyb)  / abs(b_hyb)
    clust_rel = (v['clust'] - b_clust) / abs(b_clust)  # cluster-level IM, relative
    ret_rel   = v['ret'] / abs(b_im)
    loc_rel   = min(0.0, (v['loc'] - b_loc) / abs(b_loc))
    return im_rel, conf_rel, hyb_rel, clust_rel, ret_rel, loc_rel

# ── soft pairwise constraint: penalise |w_attn_l - w_ffn_l| > delta ──────────
_PAIR_LAM   = args.pair_lambda
_PAIR_DELTA = args.pair_delta
_N_LAYERS   = 11   # blocks 0..10

def pairwise_pen(w_dict):
    """λ * Σ_l [max(0, |w_attn_l - w_ffn_l| - δ)]²"""
    pen = 0.0
    for i in range(_N_LAYERS):
        wa = w_dict.get(f'Layer_{i}_attn', 1.0)
        wf = w_dict.get(f'Layer_{i}_ffn',  1.0)
        excess = abs(wa - wf) - _PAIR_DELTA
        if excess > 0:
            pen += excess ** 2
    return _PAIR_LAM * pen

# all objectives: signature (v, w_dict) → scalar to maximise
# rel_scores returns: (im_rel, conf_rel, hyb_rel, clust_rel, ret_rel, loc_rel)
OBJECTIVES = {
    'mask_IM':        lambda v, w: rel_scores(v)[0],
    'confidence':     lambda v, w: rel_scores(v)[1],
    'conf+loc':       lambda v, w: rel_scores(v)[1] + rel_scores(v)[5],
    'hybrid_IM':      lambda v, w: rel_scores(v)[2],
    'hyb+loc':        lambda v, w: rel_scores(v)[2] + rel_scores(v)[5],
    'cluster_IM':     lambda v, w: rel_scores(v)[3],
    'clust+loc':      lambda v, w: rel_scores(v)[3] + rel_scores(v)[5],
    'IM+loc':         lambda v, w: rel_scores(v)[0] + rel_scores(v)[5],
    'mask_IM+pair':   lambda v, w: rel_scores(v)[0] - pairwise_pen(w),
    'IM+loc+pair':    lambda v, w: rel_scores(v)[0] + rel_scores(v)[5] - pairwise_pen(w),
    'retention':      lambda v, w: rel_scores(v)[4],
    'IM+ret':         lambda v, w: rel_scores(v)[0] + rel_scores(v)[4],
    'IM+ret+loc':     lambda v, w: rel_scores(v)[0] + rel_scores(v)[4] + rel_scores(v)[5],
    'loc_only':       lambda v, w: (v['loc'] - b_loc) / abs(b_loc),
}

# filter by --objectives arg
if args.objectives:
    _keep = set(args.objectives.split(','))
    OBJECTIVES = {k: v for k, v in OBJECTIVES.items() if k in _keep}
    print(f'  Running objectives: {list(OBJECTIVES.keys())}')

print(f'  Pairwise constraint: λ={_PAIR_LAM}, δ={_PAIR_DELTA}')

# ── single-path ordering (on combined im+loc objective) ───────────────────────
print('\n  Computing path ordering...')
_w_uni     = {k: 1.0 for k in path_keys}
s_base_ref = OBJECTIVES.get('IM+loc', lambda v, w: rel_scores(v)[0])(v_base, _w_uni)
single_gain = {}
for k in path_keys:
    best = s_base_ref
    for c in CANDIDATES:
        if abs(c - 1.0) < 1e-9:
            continue
        w_t = {kk: 1.0 for kk in path_keys}; w_t[k] = c
        v   = evaluate(build_cumsum(w_t))
        s   = rel_scores(v)[0] + rel_scores(v)[5]   # IM+loc as ordering reference
        if s > best:
            best = s
    single_gain[k] = best - s_base_ref

ORDER = sorted(path_keys, key=lambda k: -abs(single_gain[k]))
print(f'  Top-5: {ORDER[:5]}')
print(f'  Gain range: [{min(single_gain.values()):.4f}, {max(single_gain.values()):.4f}]')

# ── layer-level ordering (for joint search mode) ─────────────────────────────
# Aggregate per-path gains: layer gain = max(|gain_attn|, |gain_ffn|) for each layer.
LAYER_UNITS  = ['conv'] + [f'Layer_{i}' for i in range(_N_LAYERS)]
layer_gain   = {}
for unit in LAYER_UNITS:
    if unit == 'conv':
        layer_gain[unit] = abs(single_gain.get('conv', 0.))
    else:
        ga = single_gain.get(f'{unit}_attn', 0.)
        gf = single_gain.get(f'{unit}_ffn',  0.)
        layer_gain[unit] = max(abs(ga), abs(gf))
ORDER_LAYERS = sorted(LAYER_UNITS, key=lambda u: -layer_gain[u])
if args.search_mode == 'layer':
    print(f'  [layer mode] top-5 layers: {ORDER_LAYERS[:5]}')

# ── greedy search ─────────────────────────────────────────────────────────────
results = {}
_joint_filter = args.joint_filter   # restrict layer-mode pairs to |c_a-c_f| ≤ delta

for obj_name, score_fn in OBJECTIVES.items():
    print(f'\n--- Greedy [{args.search_mode}]: {obj_name} ---')
    w       = {k: 1.0 for k in path_keys}
    t_start = time.time()

    for rnd in range(args.n_rounds):
        rnd_cands = candidates_for_round(rnd)
        changed   = False

        if args.search_mode == 'path':
            # ── per-path greedy (original) ───────────────────────────────────
            for k in ORDER:
                best_val, best_s = w[k], -1e9
                eval_cands = sorted(set(rnd_cands + [w[k]]))
                for c in eval_cands:
                    w[k] = c
                    s    = score_fn(evaluate(build_cumsum(w)), w)
                    if s > best_s:
                        best_s, best_val = s, c
                if abs(best_val - w[k]) > 1e-9:
                    changed = True
                w[k] = best_val

        else:
            # ── joint layer greedy ───────────────────────────────────────────
            for unit in ORDER_LAYERS:
                eval_cands = sorted(set(rnd_cands + [1.0]))   # always include current
                if unit == 'conv':
                    eval_cands_u = sorted(set(rnd_cands + [w[unit]]))
                    best_val, best_s = w[unit], -1e9
                    for c in eval_cands_u:
                        w[unit] = c
                        s = score_fn(evaluate(build_cumsum(w)), w)
                        if s > best_s:
                            best_s, best_val = s, c
                    if abs(best_val - w[unit]) > 1e-9:
                        changed = True
                    w[unit] = best_val
                else:
                    k_a = f'{unit}_attn'
                    k_f = f'{unit}_ffn'
                    eval_cands_u = sorted(set(rnd_cands + [w[k_a], w[k_f]]))
                    best_a, best_f, best_s = w[k_a], w[k_f], -1e9
                    for c_a in eval_cands_u:
                        for c_f in eval_cands_u:
                            if _joint_filter and abs(c_a - c_f) > _PAIR_DELTA:
                                continue
                            w[k_a] = c_a
                            w[k_f] = c_f
                            s = score_fn(evaluate(build_cumsum(w)), w)
                            if s > best_s:
                                best_s, best_a, best_f = s, c_a, c_f
                    if abs(best_a - w[k_a]) > 1e-9 or abs(best_f - w[k_f]) > 1e-9:
                        changed = True
                    w[k_a] = best_a
                    w[k_f] = best_f

        v = evaluate(build_cumsum(w))
        im_r, cr, hr, clr, ret_r, loc_r = rel_scores(v)
        pp = pairwise_pen(w)
        print(f'  R{rnd+1}(floor={ANNEAL_FLOORS[rnd]},n={len(rnd_cands)}): '
              f'score={score_fn(v,w):+.4f}  '
              f'im_rel={im_r:+.3f}  hyb_rel={hr:+.3f}  clust_rel={clr:+.3f}  '
              f'loc_rel={loc_r:+.3f}  pair_pen={pp:.4f}  '
              f'({time.time()-t_start:.0f}s) conv={not changed}')
        if not changed and rnd >= 2:
            break

    v_final = evaluate(build_cumsum(w))
    results[obj_name] = {'weights': dict(w), 'final': v_final}

# ── summary ───────────────────────────────────────────────────────────────────
print(f'\n{"="*100}')
print(f'{"Objective":<16}  {"mask_IM":>9}  {"hyb":>9}  {"clust":>9}  '
      f'{"im_rel":>7}  {"hyb_rel":>7}  {"clust_rel":>9}  {"loc_rel":>7}  {"pair_pen":>9}')
print(f'{"-"*100}')

w_uni = {k: 1.0 for k in path_keys}
v = v_base
ir, cr, hr, clr, rr, lr = rel_scores(v)
print(f'{"baseline":<16}  {v["im"]:>9.5f}  {v["hyb"]:>9.5f}  {v["clust"]:>9.5f}  '
      f'{ir:>+7.3f}  {hr:>+7.3f}  {clr:>+9.3f}  {lr:>+7.3f}  {pairwise_pen(w_uni):>9.4f}')
for obj_name, res in results.items():
    v  = res['final']
    w_ = res['weights']
    ir, cr, hr, clr, rr, lr = rel_scores(v)
    print(f'{obj_name:<16}  {v["im"]:>9.5f}  {v["hyb"]:>9.5f}  {v["clust"]:>9.5f}  '
          f'{ir:>+7.3f}  {hr:>+7.3f}  {clr:>+9.3f}  {lr:>+7.3f}  {pairwise_pen(w_):>9.4f}')

# ── save ──────────────────────────────────────────────────────────────────────
_anneal_str = 'anneal' + '-'.join(str(int(f*10)) for f in ANNEAL_FLOORS)
_mode_str   = f'_mode{args.search_mode}' if args.search_mode != 'path' else ''
_filt_str   = '_jf' if (args.search_mode == 'layer' and args.joint_filter) else ''
out_json = os.path.join(args.out_dir,
    f'mask_compare_{args.model}_k{args.n_clusters}'
    f'_L{"".join(args.attn_layers.split(","))}'
    f'_r{args.n_rounds}_{_anneal_str}_n{N}{_mode_str}{_filt_str}.json')
os.makedirs(args.out_dir, exist_ok=True)
save_data = {
    'model': args.model, 'n_images': N, 'n_rounds': args.n_rounds,
    'n_clusters': args.n_clusters, 'attn_layers': ATT_LAYERS,
    'search_mode': args.search_mode, 'joint_filter': args.joint_filter,
    'baseline': v_base, 'path_keys': path_keys,
    'objectives': {name: {
        'final': res['final'],
        'weights': {k: round(float(v), 1) for k, v in res['weights'].items()},
    } for name, res in results.items()},
}
with open(out_json, 'w') as f:
    json.dump(save_data, f, indent=2)
print(f'\nSaved → {out_json}')

# ── plot ──────────────────────────────────────────────────────────────────────
obj_names = list(results.keys())
P         = len(path_keys)
x         = np.arange(P)
bar_w     = 0.18
COLORS    = {'mask_IM': '#e74c3c', 'IM+loc': '#8e44ad',
             'mask_IM+pair': '#c0392b', 'IM+loc+pair': '#6c3483',
             'retention': '#2ecc71', 'IM+ret': '#f39c12',
             'IM+ret+loc': '#3498db', 'loc_only': '#1abc9c',
             'confidence': '#e67e22', 'conf+loc': '#d35400',
             'hybrid_IM': '#9b59b6', 'hyb+loc': '#6c3483',
             'cluster_IM': '#27ae60', 'clust+loc': '#1e8449'}

fig, axes = plt.subplots(2, 1, figsize=(20, 9))

# top: path weights
ax = axes[0]
for i, obj in enumerate(obj_names):
    w_arr = np.array([results[obj]['weights'][k] for k in path_keys])
    ax.bar(x + (i - 1.5) * bar_w, w_arr, bar_w, label=obj,
           color=COLORS[obj], alpha=0.85, edgecolor='k', linewidth=0.3)
ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8, label='baseline (1.0)')
ax.set_xticks(x)
ax.set_xticklabels(path_keys, rotation=45, ha='right', fontsize=7)
ax.set_ylabel('Weight'); ax.set_ylim(-0.05, 1.15)
ax.set_title(f'{args.model}  —  Path weights by greedy objective  '
             f'(n={N}, K={args.n_clusters}, CLS-attn L{ATT_LAYERS}, cand={CANDIDATES})')
ax.legend(fontsize=8, ncol=5); ax.grid(axis='y', alpha=0.3)

# bottom: relative scores
ax2 = axes[1]
metrics  = ['im_rel', 'hyb_rel', 'clust_rel', 'loc_rel']
m_colors = ['#e74c3c', '#9b59b6', '#27ae60', '#95a5a6']
m_labels = ['mask_IM (rel)', 'hybrid_IM (rel)', 'cluster_IM (rel)', 'locality (rel, capped)']
n_obj    = len(obj_names)
bar_w2   = 0.18

rows = ['baseline'] + obj_names
for mi, (met, col, lab) in enumerate(zip(metrics, m_colors, m_labels)):
    ys = []
    for row in rows:
        if row == 'baseline':
            v = v_base
        else:
            v = results[row]['final']
        ir, cr, hr, clr, rr, lr = rel_scores(v)
        ys.append({'im_rel': ir, 'hyb_rel': hr, 'clust_rel': clr, 'loc_rel': lr}[met])
    ax2.bar(np.arange(len(rows)) + (mi - 1) * bar_w2, ys, bar_w2,
            label=lab, color=col, alpha=0.85, edgecolor='k', linewidth=0.3)

ax2.axhline(0.0, color='gray', linestyle='--', linewidth=0.8)
ax2.set_xticks(np.arange(len(rows)))
ax2.set_xticklabels(rows, fontsize=9)
ax2.set_ylabel('Relative change from baseline')
ax2.set_title('Score components (relative to baseline; 0 = same as baseline)')
ax2.legend(fontsize=8); ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
out_png = out_json.replace('.json', '.png')
plt.savefig(out_png, dpi=150, bbox_inches='tight')
print(f'Plot → {out_png}')
