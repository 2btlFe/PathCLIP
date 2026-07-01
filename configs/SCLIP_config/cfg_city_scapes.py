_base_ = './base_config.py'

# model settings
model = dict(

    # Default config
    clip_type='openai',

    name_path='./configs/cls_city_scapes.txt',
    slide_stride=112,
    slide_crop=224,
)

# dataset settings
dataset_type = 'CityscapesDataset'
data_root = '/workspace/hdd0/byeongcheol/TF_dataset/cityscapes'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 560), keep_ratio=True),    # 448
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='leftImg8bit/val', seg_map_path='gtFine/val'),
        pipeline=test_pipeline))



