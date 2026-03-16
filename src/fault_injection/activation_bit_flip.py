import torch
import random
from typing import List, Dict, Any, Optional, Tuple

from videosys import VideoSysEngine

from .base import FaultInjector


class ActivationBitFlipFault(FaultInjector):
    """
    Injects N random bit flips into a single element of an intermediate activation
    (module output) during a specific forward call of the diffusion transformer.
    """

    def __init__(
        self,
        engine: VideoSysEngine,
        num_bits: int = 1,
        num_inference_steps: int = 30,
        target_module_patterns: Optional[List[str]] = None,
        fault_spec: Optional[Dict[str, Any]] = None,
    ):
        self.model = engine.driver_worker.transformer
        self.num_bits = num_bits
        self.num_inference_steps = num_inference_steps
        self.target_module_patterns = target_module_patterns
        self.fault_spec = fault_spec

        # Independent RNG so fault sampling isn't affected by other random operations
        self._rng = random.Random()

        # Set after inject(), cleared after restore()
        self._hook_handle = None
        self._pending_fault_info = {}
        
        # Mutable containers shared with the hook closure to retrieve sampled state
        self._hook_sampled_coords: List[Optional[Tuple[int, ...]]] = [None]  # one index per output dim
        self._hook_sampled_values: List[Optional[Tuple[float, float]]] = [None]  # (original, flipped)

        self.metadata = {}

    def _get_target_parameter_names(self) -> List[str]:
        """
        Find names of all parameters matching target patterns.
        """
        target_names = []
        for name, param in self.model.named_parameters():
            if param.dtype in [torch.float16, torch.bfloat16, torch.float32] and len(param.shape) >= 2:
                if self.target_module_patterns is None:
                    target_names.append(name)
                elif any(pattern in name for pattern in self.target_module_patterns):
                    target_names.append(name)
        return target_names

    def _get_module_by_name(self, module_name: str) -> torch.nn.Module:
        """Retrieve a module from the transformer by its dotted name."""
        for name, module in self.model.named_modules():
            if name == module_name:
                return module
        raise ValueError(f"Module '{module_name}' not found in model")

    def _sample_random_fault(self) -> Dict[str, Any]:
        """
        Sample a random fault location.

        Selects a parameter uniformly at random weighted by size (same as
        WeightBitFlipFault), then derives the parent module name by stripping
        the parameter attribute suffix (e.g. 'blocks.0.attn.proj.weight' ->
        'blocks.0.attn.proj'). The hook is registered on that parent module.
        """
        target_names = self._get_target_parameter_names()
        if not target_names:
            raise ValueError(
                f"No parameters found matching patterns: {self.target_module_patterns}"
            )

        param_dict = dict(self.model.named_parameters())
        weights = [param_dict[name].numel() for name in target_names]
        param_name = self._rng.choices(target_names, weights=weights, k=1)[0]

        module_name = param_name.rsplit('.', 1)[0]
        call_position = self._rng.randint(0, self.num_inference_steps - 1)

        param = param_dict[param_name]
        num_bits_in_element = 16 if param.dtype in [torch.bfloat16, torch.float16] else 32
        bit_positions = self._rng.sample(range(num_bits_in_element), self.num_bits)

        return {
            'module_name': module_name,
            'call_position': call_position,
            'bit_positions': bit_positions,
            'coordinates': None,  # sampled lazily inside the hook
        }

    def _perform_bit_flip(
        self,
        tensor_element: torch.Tensor,
        bit_positions: List[int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Flip specified bits in a single scalar tensor element using XOR.
        """
        assert dtype in [torch.bfloat16, torch.float16, torch.float32], \
            "Only bf16, fp16, and fp32 supported"

        with torch.no_grad():
            element = tensor_element.to(dtype)

            if dtype in [torch.bfloat16, torch.float16]:
                bits = element.view(torch.int16)
                mask = 0
                for bit_pos in bit_positions:
                    mask |= (1 << bit_pos)
                bits = bits ^ mask
                flipped = bits.view(dtype)
            else:  # float32
                bits = element.view(torch.int32)
                mask = 0
                for bit_pos in bit_positions:
                    mask |= (1 << bit_pos)
                bits = bits ^ mask
                flipped = bits.view(dtype)

        return flipped

    def _create_hook(
        self,
        bit_positions: List[int],
        call_position: int,
        coordinates: Optional[Tuple[int, ...]],
        sampled_coords_out: List,
        sampled_values_out: List,
    ):
        """
        Build a forward hook that flips bits at call_position.
        """
        call_count = [0]  # Mutable counter to track calls across hook invocations
        sampled_coords_out[0] = coordinates
        sampled_values_out[0] = None

        def hook(module, input, output):
            if call_count[0] == call_position:
                # Unwrap tuple outputs
                if isinstance(output, tuple):
                    tensor = output[0]
                    rest = output[1:]
                    is_tuple = True
                else:
                    tensor = output
                    rest = ()
                    is_tuple = False

                with torch.no_grad():
                    # Lazy coordinate sampling: one index per dimension of the actual
                    # output tensor
                    if sampled_coords_out[0] is None:
                        sampled_coords_out[0] = tuple(
                            self._rng.randint(0, s - 1) for s in tensor.shape
                        )

                    coords = sampled_coords_out[0]

                    if all(c < s for c, s in zip(coords, tensor.shape)):
                        element = tensor[coords]
                        flipped = self._perform_bit_flip(element, bit_positions, element.dtype)
                        sampled_values_out[0] = (element.item(), flipped.item())
                        tensor[coords] = flipped
                    else:
                        print(
                            f"ActivationBitFlipFault: coordinates {coords} out of "
                            f"bounds for output shape {tuple(tensor.shape)}, skipping"
                        )

                call_count[0] += 1
                if is_tuple:
                    return (tensor,) + rest
                return tensor

            call_count[0] += 1
            return output

        return hook

    def inject(self):
        """Register a forward hook to inject a bit flip at the target call."""
        fault_info = self.fault_spec if self.fault_spec is not None else self._sample_random_fault()

        module_name = fault_info['module_name']
        call_position = fault_info['call_position']
        bit_positions = fault_info['bit_positions']
        coordinates = fault_info.get('coordinates', None)
        if coordinates is not None:
            coordinates = tuple(coordinates)

        target_module = self._get_module_by_name(module_name)

        # Shared containers; the hook writes into them during generation
        self._hook_sampled_coords = [coordinates]
        self._hook_sampled_values = [None]
        hook_fn = self._create_hook(
            bit_positions, call_position, coordinates,
            self._hook_sampled_coords, self._hook_sampled_values,
        )
        self._hook_handle = target_module.register_forward_hook(hook_fn)

        self._pending_fault_info = {
            'module_name': module_name,
            'call_position': call_position,
            'bit_positions': bit_positions,
        }

    def restore(self):
        """Remove the forward hook and record final metadata."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

        coords = self._hook_sampled_coords[0]
        values = self._hook_sampled_values[0]
        self.metadata = {
            'fault_type': 'activation_bit_flip',
            **self._pending_fault_info,
            'coordinates': list(coords) if coords is not None else None,
            'original_value': values[0] if values is not None else None,
            'flipped_value': values[1] if values is not None else None,
            'num_bits': self.num_bits,
            'num_inference_steps': self.num_inference_steps,
        }
        self._hook_sampled_coords = [None]
        self._hook_sampled_values = [None]

    def get_metadata(self) -> Dict[str, Any]:
        """
        Return metadata describing the injected fault.
        """
        return self.metadata

    @classmethod
    def from_metadata(cls, engine: VideoSysEngine, metadata: Dict[str, Any]) -> 'ActivationBitFlipFault':
        """
        Create an ActivationBitFlipFault from saved metadata to replay a specific fault.
        """
        coords = metadata.get('coordinates')
        fault_spec = {
            'module_name': metadata['module_name'],
            'call_position': metadata['call_position'],
            'bit_positions': metadata['bit_positions'],
            'coordinates': tuple(coords) if coords is not None else None,  # (b, x, y)
        }
        return cls(
            engine=engine,
            num_bits=metadata['num_bits'],
            num_inference_steps=metadata.get('num_inference_steps', 30),
            fault_spec=fault_spec,
        )
