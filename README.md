<div align="center">

# PathCLIP: Decomposing and Aggregating Computational Paths<br>for Training-Free Open-Vocabulary Semantic Segmentation

**ByeongCheol Lee, Sangeek Hyun, Kangmin Seo, Jae-Pil Heo**<sup>†</sup><br>
Sungkyunkwan University

**AAAI 2027**

[![Project Page](https://img.shields.io/badge/Project-Page-4a77c9)](https://2btlfe.github.io/PathCLIP/)
![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)
![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-lightgrey)

<img src="https://raw.githubusercontent.com/2btlFe/PathCLIP/gh-pages/static/images/overview.png" width="100%" alt="PathCLIP overview">

</div>

This is the official PyTorch implementation of **PathCLIP**.

## Overview

Training-free open-vocabulary semantic segmentation (OVSS) methods add intermediate CLIP features from several layers to recover the locality that the final CLIP feature lacks. We show that this layer-level aggregation is a **constrained path ensemble**: the attention and FFN outputs of each layer always share one weight, and early paths get the largest weight because they appear in every deeper layer.

A path-level analysis of CLIP shows that the two path types do different things: intermediate **attention paths** keep spatial locality, while late **FFN paths** align with text. PathCLIP therefore

- splits the frozen CLIP **visual and text encoders** into the embedding path and each block's attention and FFN paths,
- gives every path its own weight, and
- finds the weights with a **label-free, locality-aware search** on 150 unlabeled ImageNet-S300 images (pseudo regions from early attention paths, a cluster information score, and a locality score).

The searched weights transfer without re-tuning to ClearCLIP, ProxyCLIP, SCLIP and GLA-CLIP, and to other CLIP backbones. No model parameter is trained.

## Results

Average mIoU over eight benchmarks (V21, C60, C-Obj, V20, C59, C-Stuff, City, ADE) with OpenAI CLIP ViT-B/16:

| Method | Baseline | + Multi-layer | + Visual Path | + Text Path | **+ Visual + Text** |
|---|---|---|---|---|---|
| ClearCLIP | 38.1 | 39.4 | 39.2 | 38.7 | **39.9 (+1.8)** |
| ProxyCLIP | 42.3 | 43.5 | 43.5 | 43.4 | **44.6 (+2.3)** |
| SCLIP | 39.1 | 39.6 | 40.0 | 39.1 | **40.2 (+1.1)** |
| GLA-CLIP | 44.0 | 44.7 | 44.8 | 44.0 | **44.9 (+0.9)** |

With ProxyCLIP, PathCLIP also improves MetaCLIP ViT-B/16 (44.0 → 45.2) using the ViT-B/16 weights as they are, and CLIP ViT-L/14 (42.9 → 46.4) after a new visual weight search. Per-dataset tables are on the [project page](https://2btlfe.github.io/PathCLIP/#results).

---

## Installation

```bash
git clone https://github.com/2btlFe/PathCLIP.git
cd PathCLIP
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

The path weights used in the paper (CLIP ViT-B/16, searched on ImageNet-S300) are included in `path_analysis_results/`:

| File | Encoder |
|---|---|
| `path_weight_search_unsup_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json` | Visual (conv + 11 × attn/FFN) |
| `path_weight_search_unsup_text_vitb16_k5_r5_anneal7-5-0-0-0_n150.json` | Text (embed + 12 × attn/FFN) |

To evaluate PathCLIP (Visual + Text) with these weights:

```bash
VIS=$(python -c "import json;print(json.dumps(json.load(open('path_analysis_results/path_weight_search_unsup_vitb16_k5_L34_r5_anneal5-3-0-0-0_n150.json'))['weights']))")
TXT=$(python -c "import json;print(json.dumps(json.load(open('path_analysis_results/path_weight_search_unsup_text_vitb16_k5_r5_anneal7-5-0-0-0_n150.json'))['weights']))")

CUDA_VISIBLE_DEVICES=0 python eval.py --config configs/cfg_voc21.py --work-dir work_logs/voc21 \
    --weight-policy custom --visual-custom-weights "$VIS" --text-custom-weights "$TXT"
```

Or pass weights inline:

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

---

## Citation

If you find PathCLIP useful, please cite:

```bibtex
@inproceedings{lee2027pathclip,
  title     = {PathCLIP: Decomposing and Aggregating Computational Paths for Training-Free Open-Vocabulary Semantic Segmentation},
  author    = {Lee, ByeongCheol and Hyun, Sangeek and Seo, Kangmin and Heo, Jae-Pil},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This code builds on [ProxyCLIP](https://github.com/mc-lan/ProxyCLIP), [ClearCLIP](https://github.com/mc-lan/ClearCLIP), [SCLIP](https://github.com/wangf3014/SCLIP), [OpenCLIP](https://github.com/mlfoundations/open_clip) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). We thank the authors for releasing their code.
