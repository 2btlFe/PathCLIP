
# ProxyCLIP

# VOC21
dataset=voc21

exp_idx=01
weight_policy=cls_attn_routing
car_target=attn
work_dir=./outputs/${exp_idx}_${weight_policy}_${car_target}/${dataset}

# python eval.py --config configs/cfg_voc21.py \
#   --weight-policy cls_attn_routing \
#   --car-attn-layer 2 --car-target attn \
#   --car-late-start 8 --car-alpha 0.3 \
#   --car-wl-start 6 --car-wl-end 11 \
#   --work-dir  ${work_dir} 

# Cityscapes
python eval.py --config configs/cfg_city_scapes.py \
  --weight-policy cls_attn_routing \
  --car-attn-layer 2 --car-target ffn \
  --car-late-start 8 --car-alpha 0.3 \
  --car-wl-start 6 --car-wl-end 11 \
  --work-dir  ${work_dir} 

# # -------------------------------------------------------------

# # VOC21
# python eval.py --config configs/clearclip_config/cfg_voc21.py \
#   --weight-policy cls_attn_routing \
#   --car-attn-layer 2 --car-target ffn \
#   --car-late-start 8 --car-alpha 0.3 \
#   --car-wl-start 6 --car-wl-end 11

# # Cityscapes
# python eval.py --config configs/clearclip_config/cfg_city_scapes.py \
#   --weight-policy cls_attn_routing \
#   --car-attn-layer 2 --car-target ffn \
#   --car-late-start 8 --car-alpha 0.3 \
#   --car-wl-start 6 --car-wl-end 11