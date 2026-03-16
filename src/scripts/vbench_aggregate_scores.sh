#!/bin/bash

model_name="opensora"
fault_type="weight_bit_flip"
num_bits=2
dtype="bf16"

python -m vbench_scripts.aggregate_vbench \
    --results_dir "../results/vbench_with_faults/${model_name}/${fault_type}_${num_bits}/${dtype}"