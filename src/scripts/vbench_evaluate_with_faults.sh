#!/bin/bash

model_name="opensora"
fault_type="weight_bit_flip"
num_bits=2
dtype="bf16"

TRIAL=1  # Change this to evaluate different trials (1-100)

video_path="../results/vbench_with_faults/${model_name}/${fault_type}_${num_bits}/${dtype}/trial-${TRIAL}/videos"
save_path="../results/vbench_with_faults/${model_name}/${fault_type}_${num_bits}/${dtype}/trial-${TRIAL}/evaluation"

# 1. Get scores for all metrics
python vbench_scripts/run_vbench.py \
    --video_path $video_path \
    --save_path $save_path

# 2. Compute final scores
python vbench_scripts/cal_vbench.py \
    --score_dir $save_path