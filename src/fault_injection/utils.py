from typing import Dict, Any, Type

from videosys import VideoSysEngine

from .base import FaultInjector
from .weight_bit_flip import WeightBitFlipFault
from .activation_bit_flip import ActivationBitFlipFault


# Registry mapping fault type names to their classes
FAULT_REGISTRY: Dict[str, Type[FaultInjector]] = {
    'weight_bit_flip': WeightBitFlipFault,
    'activation_bit_flip': ActivationBitFlipFault,
}


def register_fault(name: str, fault_class: Type[FaultInjector]):
    """
    Register a new fault type in the global registry.

    Args:
        name: String identifier for the fault type
        fault_class: The fault injector class to register
    """
    FAULT_REGISTRY[name] = fault_class


def create_fault_by_name(
    fault_type: str,
    engine: VideoSysEngine,
    **kwargs
) -> FaultInjector:
    """
    Factory function to create a fault injector by its type name.

    Args:
        fault_type: String identifier for the fault type (e.g., 'weight_bit_flip')
        engine: The VideoSysEngine containing the T2V pipeline
        **kwargs: Additional arguments to pass to the fault constructor

    Returns:
        An instance of the requested fault injector

    Raises:
        ValueError: If the fault_type is not registered
    """
    if fault_type not in FAULT_REGISTRY:
        available = ', '.join(sorted(FAULT_REGISTRY.keys()))
        raise ValueError(
            f"Unknown fault type: '{fault_type}'. "
            f"Available types: {available}"
        )

    fault_class = FAULT_REGISTRY[fault_type]
    return fault_class(engine=engine, **kwargs)


def create_fault_from_metadata(
    engine: VideoSysEngine,
    metadata: Dict[str, Any]
) -> FaultInjector:
    """
    Create a fault injector from saved metadata to replay a specific fault.

    This function uses the 'fault_type' field in the metadata to determine
    which fault class to instantiate, then delegates to that class's from_metadata()
    method. This works with any registered fault type.

    Args:
        engine: The VideoSysEngine containing the T2V pipeline
        metadata: Metadata dict from a previous fault (from get_metadata())

    Returns:
        A fault injector configured to inject the same fault

    Raises:
        ValueError: If metadata doesn't contain 'fault_type' or if it's not registered
    """
    if 'fault_type' not in metadata:
        raise ValueError("Metadata must contain 'fault_type' field")

    fault_type = metadata['fault_type']

    if fault_type not in FAULT_REGISTRY:
        available = ', '.join(sorted(FAULT_REGISTRY.keys()))
        raise ValueError(
            f"Unknown fault type in metadata: '{fault_type}'. "
            f"Available types: {available}"
        )

    fault_class = FAULT_REGISTRY[fault_type]
    return fault_class.from_metadata(engine, metadata)


def list_available_faults() -> list[str]:
    """
    List all registered fault types.

    Returns:
        Sorted list of available fault type names
    """
    return sorted(FAULT_REGISTRY.keys())
