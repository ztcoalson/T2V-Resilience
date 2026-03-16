#!/bin/bash

### Config ###

model_name="opensora"
dtype="bf16"

##############

video_path="../results/vbench/${model_name}/${dtype}/videos"
save_path="../results/vbench/${model_name}/${dtype}/evaluation"

# 1. Get scores for all metrics
python vbench_scripts/run_vbench.py \
    --video_path $video_path \
    --save_path $save_path

# 2. Compute final scores
python vbench_scripts/cal_vbench.py \
    --score_dir $save_path