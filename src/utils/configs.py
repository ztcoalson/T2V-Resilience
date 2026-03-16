from videosys import OpenSoraConfig, LatteConfig, CogVideoXConfig


NUM_INFERENCE_STEPS = {
    "opensora": 30,   # num_sampling_steps in OpenSoraConfig
    "latte": 50,
    "cogvideox": 50,
}


MODEL_CONFIGS = {
    "opensora": lambda **kwargs: OpenSoraConfig(
        num_sampling_steps=30,
        cfg_scale=7.0,
        **kwargs,
    ),
    "latte": lambda **kwargs: LatteConfig(
        "maxin-cn/Latte-1",
        **kwargs,
    ),
    "cogvideox": lambda **kwargs: CogVideoXConfig(
        "THUDM/CogVideoX-2b",
        **kwargs,
    ),
}


def get_model_config(model_name: str, **kwargs):
    """
    Get model configuration for the specified model.
    """
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model '{model_name}' is not supported. Available models: {list(MODEL_CONFIGS.keys())}")
    
    return MODEL_CONFIGS[model_name](**kwargs)


def get_num_inference_steps(model_name: str) -> int:
    """
    Get the number of denoising steps used during generation for the specified model.
    """
    if model_name not in NUM_INFERENCE_STEPS:
        raise ValueError(f"Model '{model_name}' is not supported. Available models: {list(NUM_INFERENCE_STEPS.keys())}")
    return NUM_INFERENCE_STEPS[model_name]


def get_vbench_generation_kwargs(model_name: str):
    """
    Get VBench generation kwargs for the specified model. 
    """
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model '{model_name}' is not supported. Available models: {list(MODEL_CONFIGS.keys())}")

    if model_name == "opensora":
        # num frames: 2s, 4s, 8s, 16s
        # resolution: 144p, 240p, 360p, 480p, 720p
        # aspect ratio: 9:16, 16:9, 3:4, 4:3, 1:1
        return {
            "resolution": "240p",
            "aspect_ratio": "9:16",
            "num_frames": "2s",
        }
    elif model_name == "cogvideox":
        # num frames should be <= 49. resolution is fixed to 720p.
        return {
            "guidance_scale": 6,
            "num_inference_steps": 50,
            "num_frames": 17,   # about 2s
        }
    elif model_name == "latte":
        # video size is fixed to 16 frames, 512x512.
        return {
            "guidance_scale": 7.5,
            "num_inference_steps": 50,
        }