import torch
import random
from typing import List, Dict, Any, Optional

from videosys import VideoSysEngine

from .base import FaultInjector


class WeightBitFlipFault(FaultInjector):
    """
    Injects N random bit flips into a single weight element of the diffusion
    transformer within a VideoSysEngine pipeline.
    """

    def __init__(
        self,
        engine: VideoSysEngine,
        num_bits: int = 2,
        target_module_patterns: Optional[List[str]] = None,
        fault_spec: Optional[Dict[str, Any]] = None
    ):
        self.model = engine.driver_worker.transformer
        self.num_bits = num_bits
        self.fault_spec = fault_spec
        self.target_module_patterns = target_module_patterns

        # Independent RNG so fault sampling isn't affected by other random operations in the engine
        self._rng = random.Random()

        # Will be populated during inject()
        self.original_value = None
        self.target_param = None
        self.metadata = {}

    def _get_target_parameter_names(self) -> List[str]:
        """
        Find names of all parameters matching target patterns.
        """
        target_names = []
        for name, param in self.model.named_parameters():
            # Only target floating point weights with at least 2D shape
            if param.dtype in [torch.float16, torch.bfloat16, torch.float32] and len(param.shape) >= 2:
                # If no patterns specified, include all parameters
                if self.target_module_patterns is None:
                    target_names.append(name)
                # Otherwise, check if parameter name matches any target pattern
                elif any(pattern in name for pattern in self.target_module_patterns):
                    target_names.append(name)
        return target_names

    def _sample_random_fault(self) -> Dict[str, Any]:
        """
        Sample a random fault location and bit positions.
        """
        # Get all target parameter names
        target_names = self._get_target_parameter_names()
        if not target_names:
            raise ValueError(
                f"No parameters found matching patterns: {self.target_module_patterns}"
            )

        # Get parameter dictionary
        param_dict = dict(self.model.named_parameters())

        # Compute weights based on layer sizes (number of elements)
        weights = [param_dict[name].numel() for name in target_names]

        # Randomly select a parameter name weighted by its size
        param_name = self._rng.choices(target_names, weights=weights, k=1)[0]

        # Access the parameter to get its shape and dtype
        param = param_dict[param_name]

        # Randomly select indices into the weight tensor (e.g., [x, y])
        indices = tuple(self._rng.randint(0, dim - 1) for dim in param.shape)

        # Determine number of bits in the element
        if param.dtype in [torch.float16, torch.bfloat16]:
            num_bits_in_element = 16
        else:  # float32
            num_bits_in_element = 32

        if self.num_bits > num_bits_in_element:
            raise ValueError(
                f"Cannot flip {self.num_bits} bits in {param.dtype} "
                f"(only {num_bits_in_element} bits available)"
            )

        # Randomly select distinct bit positions to flip
        bit_positions = self._rng.sample(range(num_bits_in_element), self.num_bits)

        return {
            'layer_name': param_name,
            'indices': indices,
            'bit_positions': bit_positions,
        }

    def _perform_bit_flip(
        self,
        tensor_element: torch.Tensor,
        bit_positions: List[int],
        dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Flip specified bits in a single tensor element using XOR.
        """
        assert dtype in [torch.bfloat16, torch.float16, torch.float32], \
            "Only bf16, fp16, and fp32 supported"

        with torch.no_grad():
            # Convert to target dtype and get integer view
            element = tensor_element.to(dtype)

            if dtype in [torch.bfloat16, torch.float16]:
                # View as 16-bit integer
                bits = element.view(torch.int16)

                # Create mask for all bits to flip
                mask = 0
                for bit_pos in bit_positions:
                    mask |= (1 << bit_pos)

                # Flip bits using XOR
                bits = bits ^ mask

                # Convert back to float
                flipped = bits.view(dtype)
            else:  # float32
                # View as 32-bit integer
                bits = element.view(torch.int32)

                # Create mask for all bits to flip
                mask = 0
                for bit_pos in bit_positions:
                    mask |= (1 << bit_pos)

                # Flip bits using XOR
                bits = bits ^ mask

                # Convert back to float
                flipped = bits.view(dtype)

        return flipped

    def inject(self):
        """Inject random bit flips into a single weight element."""
        # Determine fault location and bit positions
        if self.fault_spec is not None:
            # Use specified fault
            fault_info = self.fault_spec
        else:
            # Sample random fault
            fault_info = self._sample_random_fault()

        layer_name = fault_info['layer_name']
        indices = fault_info['indices']
        bit_positions = fault_info['bit_positions']

        # Get the target parameter
        param_dict = dict(self.model.named_parameters())
        if layer_name not in param_dict:
            raise ValueError(f"Parameter {layer_name} not found in model")

        self.target_param = param_dict[layer_name]

        # Store original value
        self.original_value = self.target_param.data[indices].item()

        # Perform bit flip
        flipped_value = self._perform_bit_flip(
            self.target_param.data[indices],
            bit_positions,
            self.target_param.dtype
        )

        # Update the parameter
        self.target_param.data[indices] = flipped_value

        # Store metadata
        self.metadata = {
            'fault_type': 'weight_bit_flip',
            'layer_name': layer_name,
            'layer_shape': list(self.target_param.shape),
            'layer_dtype': str(self.target_param.dtype),
            'indices': indices,
            'bit_positions': bit_positions,
            'original_value': self.original_value,
            'flipped_value': self.target_param.data[indices].item(),
            'num_bits': self.num_bits,
        }

    def restore(self):
        """Restore the modified weight element to its original value."""
        if self.target_param is not None and self.original_value is not None:
            indices = self.metadata['indices']
            self.target_param.data[indices] = self.original_value

        # Clear stored values
        self.target_param = None
        self.original_value = None

    def get_metadata(self) -> Dict[str, Any]:
        """
        Return metadata describing the injected fault.
        """
        return self.metadata

    @classmethod
    def from_metadata(cls, engine: VideoSysEngine, metadata: Dict[str, Any]) -> 'WeightBitFlipFault':
        """
        Create a WeightBitFlipFault from saved metadata to replay a specific fault.
        """
        fault_spec = {
            'layer_name': metadata['layer_name'],
            'indices': tuple(metadata['indices']),
            'bit_positions': metadata['bit_positions'],
        }
        return cls(
            engine=engine,
            num_bits=metadata['num_bits'],
            fault_spec=fault_spec
        )
