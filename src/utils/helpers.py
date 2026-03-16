import torch


def str_to_dtype(dtype_str: str):
    """Convert a string representation of a data type to a torch.dtype."""
    dtype_str = dtype_str.lower()
    if dtype_str == "fp16":
        return torch.float16
    elif dtype_str == "bf16":
        return torch.bfloat16
    elif dtype_str == "fp32":
        return torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")