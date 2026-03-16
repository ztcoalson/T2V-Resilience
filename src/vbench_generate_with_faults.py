import os
import json
import random
import argparse

from videosys import VideoSysEngine

from utils.helpers import str_to_dtype
from utils.configs import get_model_config, get_vbench_generation_kwargs, get_num_inference_steps
from fault_injection import WeightBitFlipFault, ActivationBitFlipFault


def parse_args():
    parser = argparse.ArgumentParser(description="Generate VBench videos with injected bit-flip faults")
    parser.add_argument("--model_name", type=str, default="opensora", choices=["opensora", "latte", "cogvideox"], help="Name of the model to use")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"], help="Data type for model weights")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for video generation")
    parser.add_argument("--save_dir", type=str, required=True, help="Root directory to save results")
    parser.add_argument("--prompts_path", type=str, default="../data/vbench/VBench_full_info_50.json", help="Path to the JSON file containing prompts")
    parser.add_argument("--prompt_index", type=int, required=True, help="Index of the VBench prompt to use")
    parser.add_argument("--num_trials", type=int, default=10, help="Number of fault injection trials")
    parser.add_argument("--num_bits", type=int, default=2, help="Number of bits to flip per fault")
    parser.add_argument("--fault_type", type=str, default="weight_bit_flip", choices=["weight_bit_flip", "activation_bit_flip"], help="Type of fault to inject")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)

    prompt_list = json.load(open(args.prompts_path, "r"))
    if args.prompt_index < 0 or args.prompt_index >= len(prompt_list):
        raise ValueError(f"prompt_index {args.prompt_index} out of range [0, {len(prompt_list) - 1}]")
    prompt = prompt_list[args.prompt_index]["prompt_en"]

    config = get_model_config(args.model_name, num_gpus=args.num_gpus, dtype=str_to_dtype(args.dtype))
    engine = VideoSysEngine(config)
    generation_kwargs = get_vbench_generation_kwargs(args.model_name)

    video_filename = f"{prompt[:180]}-0.mp4"
    metadata_filename = f"{prompt[:180]}-0.json"

    for trial in range(1, args.num_trials + 1):
        trial_dir = os.path.join(args.save_dir, f"trial-{trial}")
        save_path = os.path.join(trial_dir, "videos", video_filename)
        meta_path = os.path.join(trial_dir, "fault_metadata", metadata_filename)

        if os.path.exists(save_path) and os.path.exists(meta_path):
            print(f"Trial {trial} already exists. Skipping...")
            continue
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)

        if args.fault_type == "weight_bit_flip":
            fault = WeightBitFlipFault(engine=engine, num_bits=args.num_bits)
        else:
            fault = ActivationBitFlipFault(
                engine=engine,
                num_bits=args.num_bits,
                num_inference_steps=get_num_inference_steps(args.model_name),
            )

        with fault:
            video = engine.generate(
                prompt=prompt,
                **generation_kwargs,
                seed=args.seed,
            ).video[0]
        metadata = fault.get_metadata()  # Note: for activation faults, metadata will only be available after the context block

        engine.save_video(video, save_path)
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Trial {trial}/{args.num_trials} saved to {trial_dir}")
