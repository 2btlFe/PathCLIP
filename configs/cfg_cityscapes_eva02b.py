_base_ = './cfg_city_scapes.py'

model = dict(
    clip_type='merged2b_s8b_b131k',
    model_type='EVA02-B-16',
    slide_crop=336,
    slide_stride=112,
)

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 672), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]
