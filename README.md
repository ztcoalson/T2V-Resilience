# On the Resilience of Text-to-Video Diffusion Model Inference to Random Bitwise Faults

This repository contains code for evaluating the resilience of T2V diffusion models under memory and computational faults.

## Setup

Base environment (for video generation):

```bash
# Create environment
conda create -n t2v python=3.10
conda activate t2v

pip install -r requirements.txt
```

VBench environment (for evaluation):

```bash
# Create environment
conda create -n vbench python=3.10
conda activate vbench

pip install -r requirements_vbench.txt
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"  # Manually install Detectron2 for VBench
```

## Experiments

Supported models: [OpenSora](https://arxiv.org/abs/2412.20404) (`opensora`), [CogVideoX-2B](https://arxiv.org/abs/2408.06072) (`cogvideox`), and [Latte](https://arxiv.org/abs/2401.03048) (`latte`).

Unless instructed otherwise, use the `t2v` conda environment. For all experiments, navigate to the working directory:

```bash
cd src
```

## Generate and evaluate fault-free videos

Edit `vbench_generate.sh` to set `model_name` (`opensora`, `cogvideox`, `latte`) and `dtype` (`fp16`, `bf16`, `fp32`), then run (generates all 550 prompts in one pass):

```bash
./scripts/vbench_generate.sh
```

Results are saved to `../results/vbench/<model>/<dtype>/videos/`. To evaluate on VBench, switch to the `vbench` conda environment and run:

```bash
./scripts/vbench_evaluate.sh
```

Scores are saved to `../results/vbench/<model>/<dtype>/evaluation/`.

## Generate and evaluate videos under fault-injection

Two fault types are supported:

- **`weight_bit_flip`** — flips `num_bits` bits in a single randomly selected weight element of the diffusion transformer, sampled uniformly across all floating-point parameters weighted by layer size. The weight is restored after each trial.
- **`activation_bit_flip`** — registers a forward hook that flips `num_bits` bits in a single element of an intermediate activation at a randomly selected denoising step and module output.

Each experiment runs `num_trials` independent fault injections for a single VBench prompt. Fault metadata (layer name, bit positions, original/flipped values, etc.) is saved alongside each video for reproducibility.

**1. Generate videos with faults (one prompt at a time):**

Edit `vbench_generate_with_faults.sh` to set `model_name`, `fault_type`, `num_bits`, and `dtype`, then run for each prompt index (0–549):

```bash
./scripts/vbench_generate_with_faults.sh
```

Results are saved to `../results/vbench_with_faults/<model>/<fault_type>_<num_bits>/<dtype>/trial-<N>/`.

**2. Evaluate each trial on VBench (use the `vbench` conda environment):**

```bash
# Edit TRIAL and config variables to match generation settings
./scripts/vbench_evaluate_with_faults.sh
```

**3. Aggregate scores across all trials:**

```bash
# Edit config variables to match generation settings
./scripts/vbench_aggregate_scores.sh
```

Aggregated scores are written alongside the per-trial evaluation directories.