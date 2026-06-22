## On the Resilience of Text-to-Video Diffusion Models to Hardware Faults [[F2S@ICML 2026]](https://openreview.net/forum?id=Z6btrHmuZF)

This repository contains the code for reproducing the results of our workshop paper:

- [On the Resilience of Text-to-Video Diffusion Models to Hardware Faults](https://openreview.net/pdf?id=Z6btrHmuZF)
- **[Zachary Coalson](https://zachcoalson.com)**, A M Aahad, Stella Doehring, Zane Ma, [Sanghyun Hong](https://sanghyun-hong.com)

&nbsp;

----

### Abstract 

We present the first systematic study of the resilience of text-to-video (T2V) diffusion models under random hardware-level faults. While T2V models are widely used for automated video generation due to their ability to produce high-quality, temporally coherent, and realistic videos, their iterative denoising process and spatiotemporal dependencies introduce unique failure modes. We perform an extensive fault-injection study covering both computational and memory faults across three T2V models and a representative benchmark. Our results show that (1) a single fault can degrade overall performance by up to 3.7%, with semantic correctness more affected than perceptual quality; (2) memory faults are more damaging than computational faults, high-order exponent bits are particularly vulnerable, and the widely-used bfloat16 is more susceptible than alternative formats; and (3) 7–28% of faults cause visible artifacts, including semantic changes such as added objects, suggesting that single faults are sufficient to alter output semantics. Our findings reveal reliability risks in deployed T2V systems and motivate further research on improving fault resilience.

&nbsp;

----

### Setup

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

&nbsp;

----

### Experiments

Supported models: [OpenSora](https://arxiv.org/abs/2412.20404) (`opensora`), [CogVideoX-2B](https://arxiv.org/abs/2408.06072) (`cogvideox`), and [Latte](https://arxiv.org/abs/2401.03048) (`latte`).

Unless instructed otherwise, use the `t2v` conda environment. For all experiments, navigate to the working directory:

```bash
cd src
```

#### Generate and evaluate fault-free videos

Edit `vbench_generate.sh` to set `model_name` (`opensora`, `cogvideox`, `latte`) and `dtype` (`fp16`, `bf16`, `fp32`), then run (generates all 550 prompts in one pass):

```bash
./scripts/vbench_generate.sh
```

Results are saved to `../results/vbench/<model>/<dtype>/videos/`. To evaluate on VBench, switch to the `vbench` conda environment and run:

```bash
./scripts/vbench_evaluate.sh
```

Scores are saved to `../results/vbench/<model>/<dtype>/evaluation/`.

#### Generate and evaluate videos under fault-injection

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

&nbsp;

----

### Contributing

Contributions of new models and fault models are welcome. Both are designed to be added with minimal changes.

#### Adding a new T2V model

1. **Implement the pipeline** — add a pipeline (and transformer if needed) under `src/videosys/pipelines/<model_name>/`, following the pattern of existing pipelines such as `src/videosys/pipelines/cogvideox/`.

2. **Register the model** — add three entries in [`src/utils/configs.py`](src/utils/configs.py):
   - `MODEL_CONFIGS` — a lambda returning the model's `VideoSysConfig` object.
   - `NUM_INFERENCE_STEPS` — the number of denoising steps used during inference.
   - `get_vbench_generation_kwargs()` — a branch returning generation kwargs appropriate for VBench evaluation.

3. **Expose the model name** — add the new name to the `--model_name` `choices` list in both [`src/vbench_generate.py`](src/vbench_generate.py) and [`src/vbench_generate_with_faults.py`](src/vbench_generate_with_faults.py).

#### Adding a new fault model

1. **Implement the fault class** — create a new file in [`src/fault_injection/`](src/fault_injection/) that subclasses `FaultInjector` from [`src/fault_injection/base.py`](src/fault_injection/base.py) and implements four methods:
   - `inject()` — apply the fault to the model.
   - `restore()` — revert the model to its pre-fault state.
   - `get_metadata()` — return a dict (with a `fault_type` key) containing all information needed to reproduce the fault.
   - `from_metadata(engine, metadata)` — class method that reconstructs a fault injector from saved metadata.

2. **Register the fault** — add the new class to `FAULT_REGISTRY` in [`src/fault_injection/utils.py`](src/fault_injection/utils.py) and import it in [`src/fault_injection/__init__.py`](src/fault_injection/__init__.py).

3. **Expose the fault type** — add the new name to the `--fault_type` `choices` in [`src/vbench_generate_with_faults.py`](src/vbench_generate_with_faults.py) and handle instantiation in the `if/else` block around line 56.

&nbsp;

----

### Cite Our Work

Please cite our work if you find this source code helpful.

```
    @inproceedings{coalson2026on,
        title     = {On the Resilience of Text-to-Video Diffusion Models to Hardware Faults},
        author    = {Zachary Coalson and A M Aahad and Stella Doehring and Zane Ma and Sanghyun Hong},
        booktitle = {ICML Workshop on From Frames to Stories (F2S)},
        year      = {2026}
    }
```

&nbsp;

---

Please contact Zachary Coalson (coalsonz@oregonstate.edu) for any questions and recommendations.