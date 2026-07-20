_base_ = './cfg_ade20k.py'

model = dict(
    clip_type='metaclip_fullcc',
    model_type='ViT-B-16-quickgelu',
)
