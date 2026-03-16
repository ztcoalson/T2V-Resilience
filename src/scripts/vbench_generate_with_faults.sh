#!/bin/bash

### Config ###

model_name="opensora"
fault_type="weight_bit_flip"
num_bits=2
dtype="bf16"

##############

save_dir="../results/vbench_with_faults/${model_name}/${fault_type}_${num_bits}/${dtype}"

prompt_idx=0  # Change this to generate videos for different prompts (0-549)

python vbench_generate_with_faults.py \
    --model_name $model_name \
    --save_dir $save_dir \
    --prompt_index $prompt_idx \
    --dtype $dtype \
    --num_trials 100 \
    --num_bits $num_bits \
    --fault_type $fault_type