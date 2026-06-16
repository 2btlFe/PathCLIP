_base_ = './cfg_voc21.py'

model = dict(
    clip_type=None,
    model_type='hf-hub:timm/ViT-B-16-SigLIP2',
)
