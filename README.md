# PathCLIP

Zero-shot semantic segmentation via unsupervised **path decomposition** of CLIP's Vision Transformer.  
PathCLIP decomposes the visual and text encoders into residual paths (conv, per-layer attention, per-layer FFN) and learns to weight them without any segmentation labels.

---

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `torch==1.13.1`, `mmcv==2.0.1`, `mmsegmentation==1.1.1`, `open_clip`.

---

## Datasets

We include the following dataset configurations in this repo:
1. **With background class**: PASCAL VOC, PASCAL Context, PASCAL Context 459 (PC459), Cityscapes, ADE20k, ADE847, and COCO-Stuff164k
2. **Without background class**: VOC20, Context59 (i.e., PASCAL VOC and PASCAL Context without the background category), and COCO-Object

For PASCAL Context 459 and ADE847, please follow the [CAT-Seg](https://github.com/KU-CVLAB/CAT-Seg/tree/main/datasets) to prepare the datasets.  
For the other datasets, please follow the [MMSeg data preparation document](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/user_guides/2_dataset_prepare.md) to download and pre-process the datasets.  
The COCO-Object dataset can be converted from COCO-Stuff164k by executing the following command:

```bash
python datasets/cvt_coco_object.py PATH_TO_COCO_STUFF164K -o PATH_TO_COCO164K
```

The directory structure should look like:

```
📂 [default data dir]/
├── 📁 ADEChallengeData2016/
│   ├── images
│   ├── annotations
│   └── ...
├── 📁 VOCdevkit/
│   └── 📁 VOC2010
│       ├── JPEGImages
│       ├── ImageSets
│       └── ...
├── 📁 VOC2012/
│   ├── JPEGImages
│   ├── ImageSets
│   └── ...
├── 📁 coco/
│   ├── annotations
│   └── val2017
├── 📁 coco_object/
│   ├── annotations
│   └── images
└── 📁 cityscapes/
    ├── gtFine
    └── leftImg8bit
```

By default, datasets are expected to be located in the `/TF_dataset` directory.  
**Update the `data_root` field in each `configs/cfg_*.py` to match your local path before running.**

---

## Usage

### 1. Visual Path Weight Search

Runs unsupervised greedy search to find optimal visual path weights on ImageNet-S, then evaluates on VOC21.

```bash
bash run_weight_search_unsup_visual.sh
```

Key hyperparameters (edit inside the script):

| Variable | Default | Description |
|---|---|---|
| `GPU` | `0` | GPU index |
| `MODEL` | `vitb16` | CLIP backbone |
| `N_IMAGES` | `150` | Images used for search |
| `N_ROUNDS` | `5` | Greedy search rounds |
| `ANNEAL_FLOORS` | `0.5,0.3,0.0,0.0,0.0` | Per-round annealing floors |

The search result is saved to `path_analysis_results/` and passed directly to `eval.py`.

---

### 2. Text Path Weight Search

Runs unsupervised cluster-MI search to find optimal text path weights, then evaluates on VOC21 and Cityscapes.

```bash
bash run_weight_search_unsup_text.sh
```

Key hyperparameters (edit inside the script):

| Variable | Default | Description |
|---|---|---|
| `GPU` | `0` | GPU index |
| `MODEL` | `vitb16` | CLIP backbone |
| `N_ROUNDS` | `5` | Greedy search rounds |
| `ANNEAL_FLOORS` | `0.7,0.5,0.0,0.0,0.0` | Per-round annealing floors |
| `CANDIDATES` | `0.5,0.6,...,1.0` | Weight candidates per round |

---

### 3. Evaluation Only

To evaluate with pre-computed weights directly:

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
    --config configs/cfg_voc21.py \
    --work-dir work_logs/voc21 \
    --weight-policy custom \
    --visual-custom-weights '{"conv":1.0,"Layer_0_attn":0.5,...}' \
    --text-custom-weights '{"embed":0.5,"Layer_0_attn":0.5,...}'
```

`--visual-custom-weights` and `--text-custom-weights` accept a JSON dict of path name → weight (missing keys default to `1.0`).

Available dataset configs under `configs/`:

| Config | Dataset |
|---|---|
| `cfg_voc21.py` | PASCAL VOC 2012 (21 classes) |
| `cfg_voc20.py` | PASCAL VOC 2012 (no background) |
| `cfg_context60.py` | PASCAL Context (60 classes) |
| `cfg_context59.py` | PASCAL Context (no background) |
| `cfg_city_scapes.py` | Cityscapes |
| `cfg_ade20k.py` | ADE20k |
| `cfg_ade847.py` | ADE847 |
| `cfg_coco_stuff164k.py` | COCO-Stuff164k |
| `cfg_coco_object.py` | COCO-Object |

---

### 4. Computational Cost Benchmark

Measures GPU memory and forward speed for Baseline / +Visual weight / +Text weight / Visual+Text across crop sizes (224, 336, 448) on ViT-B/16 and ViT-L/14.

```bash
bash run_computational_cost.sh
```

Results are printed per crop size and summarized in a cross-crop table.
