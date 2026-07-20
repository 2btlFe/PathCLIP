_base_ = './cfg_voc21.py'

model = dict(
    clip_type='metaclip_fullcc',
    model_type='ViT-B-16-quickgelu',
)
