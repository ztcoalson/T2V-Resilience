import os
import json
import argparse

from tqdm import tqdm
from videosys import VideoSysEngine

from utils.helpers import str_to_dtype
from utils.configs import get_model_config, get_vbench_generation_kwargs


def parse_args():
    parser = argparse.ArgumentParser(description="Generate videos for VBench")
    parser.add_argument("--model_name", type=str, default="opensora", choices=["opensora", "latte", "cogvideox"], help="Name of the model to use")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"], help="Data type for model weights")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use for testing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--save_dir", type=str, required=True, help="Path to save the generated videos")
    parser.add_argument("--prompts_path", type=str, default="../data/vbench/VBench_full_info_50.json", help="Path to the JSON file containing prompts")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    config = get_model_config(args.model_name, num_gpus=args.num_gpus, dtype=str_to_dtype(args.dtype))
    engine = VideoSysEngine(config)

    prompt_list = json.load(open(args.prompts_path, "r"))
    prompt_list = [prompt["prompt_en"] for prompt in prompt_list]
    generation_kwargs = get_vbench_generation_kwargs(args.model_name)

    for p in tqdm(prompt_list, desc="Generating videos", unit="video"):
        save_path = os.path.join(args.save_dir, f"{p[:180]}-0.mp4")
        if os.path.exists(save_path):
            print(f"Video for prompt '{p}' already exists. Skipping...")
            continue
        
        video = engine.generate(
            prompt=p,
            **generation_kwargs,
            seed=args.seed,
        ).video[0]
        engine.save_video(video, save_path)
        