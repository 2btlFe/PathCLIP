_base_ = './cfg_voc21.py'

model = dict(
    clip_type='merged2b_s8b_b131k',
    model_type='EVA02-B-16',
    prob_thd= 0.4,
    logit_scale=80
)
