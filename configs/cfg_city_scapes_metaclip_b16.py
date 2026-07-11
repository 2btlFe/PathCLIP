_base_ = './cfg_city_scapes.py'

model = dict(
    clip_type='metaclip_fullcc',
    model_type='ViT-B-16-quickgelu',
)
