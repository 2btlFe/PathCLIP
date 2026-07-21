#!/usr/bin/env python3
"""
realdata_common.py

Pure-Python (no CLIP/open_clip dependency) pieces shared by
path_shapley_ig_realdata.py (main repo) and the EVA repo's
path_hessian_conditional_importance_eva.py / any other EVA real-dataset
script -- factored out specifically so the EVA repo can import the dataset
registry and eval-metric functions WITHOUT triggering an `import
path_analysis` -> `import open_clip` chain that would collide with EVA's
own same-named `open_clip` package already on sys.path (Python caches the
first-imported `open_clip` in sys.modules, so a second, differently-rooted
`open_clip` package of the same name silently reuses the wrong one).

Deliberately duplicated (not re-exported) from path_shapley_ig_realdata.py
to avoid touching that already-validated script; keep the two in sync if
either changes.
"""
import os
import glob
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _read_classes(path):
    lines = [l.strip() for l in open(path).read().splitlines() if l.strip()]
    return lines


DATASETS = {
    'voc21': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/SegmentationClass',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOC2012/ImageSets/Segmentation/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_voc21.txt'),
        has_background=True,
        ignore_index=255,
        reduce_zero_label=False,
    ),
    'cityscapes': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/cityscapes/leftImg8bit/val',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/cityscapes/gtFine/val',
        val_list=None,
        img_ext='_leftImg8bit.png', mask_ext='_gtFine_labelTrainIds.png',
        classes_file=os.path.join(_HERE, 'configs/cls_city_scapes.txt'),
        has_background=False,
        ignore_index=255,
        reduce_zero_label=False,
    ),
    'ade20k': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/ADEChallengeData2016/images/validation',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/ADEChallengeData2016/annotations/validation',
        val_list=None,
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_ade20k.txt'),
        has_background=False,
        ignore_index=255,
        reduce_zero_label=True,
    ),
    'context59': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/SegmentationClassContext',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_context59.txt'),
        has_background=False,
        ignore_index=255,
        reduce_zero_label=True,
    ),
    'context60': dict(
        img_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/JPEGImages',
        mask_dir='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/SegmentationClassContext',
        val_list='/workspace/hdd0/byeongcheol/TF_dataset/VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt',
        img_ext='.jpg', mask_ext='.png',
        classes_file=os.path.join(_HERE, 'configs/cls_context60.txt'),
        has_background=True,
        ignore_index=255,
        reduce_zero_label=False,
    ),
}


def build_file_list(cfg, n_images):
    if cfg['val_list'] is not None:
        names = open(cfg['val_list']).read().split()[:n_images]
        img_paths = [os.path.join(cfg['img_dir'], n + cfg['img_ext']) for n in names]
        mask_paths = [os.path.join(cfg['mask_dir'], n + cfg['mask_ext']) for n in names]
    else:
        img_paths_all = sorted(glob.glob(os.path.join(cfg['img_dir'], '**', '*' + cfg['img_ext']), recursive=True))
        img_paths = img_paths_all[:n_images]
        mask_paths = [p.replace(cfg['img_dir'], cfg['mask_dir']).replace(cfg['img_ext'], cfg['mask_ext'])
                      for p in img_paths]
    return img_paths, mask_paths


def mean_iou(logits, masks, n_classes, ignore_index=255):
    preds = logits.argmax(dim=-1).cpu().numpy()
    all_p, all_g = [], []
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid = gt_flat != ignore_index
        all_p.append(preds[b][valid])
        all_g.append(gt_flat[valid])
    p = np.concatenate(all_p).astype(np.int64)
    g = np.concatenate(all_g).astype(np.int64)
    idx = g * n_classes + p
    cm = np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    gt_present = cm.sum(1) > 0
    if not gt_present.any():
        return 0.0
    ious = inter[gt_present] / union[gt_present]
    return float(ious.mean()) * 100.0


def pixel_acc(logits, masks, ignore_index=255):
    preds = logits.argmax(dim=-1).cpu().numpy()
    correct, total = 0, 0
    for b, gt in enumerate(masks):
        gt_flat = gt.ravel()
        valid = gt_flat != ignore_index
        correct += int((preds[b][valid] == gt_flat[valid]).sum())
        total += int(valid.sum())
    return correct, total


LOGIT_SCALE = 40.0
