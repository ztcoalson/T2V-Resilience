#!/bin/bash

### Config ###

model_name="opensora"
dtype="bf16"

##############

save_dir="../results/vbench/${model_name}/${dtype}/videos"

python vbench_generate.py \
    --model_name $model_name \
    --save_dir $save_dir \
    --dtype $dtype \
    --num_gpus 1