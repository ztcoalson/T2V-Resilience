from abc import ABC, abstractmethod
from typing import Dict, Any

from videosys import VideoSysEngine


class FaultInjector(ABC):
    """
    Base class for fault injection into T2V diffusion transformer models.

    Accepts a VideoSysEngine and targets the diffusion transformer
    (engine.driver_worker.transformer) for fault injection.
    """

    @abstractmethod
    def inject(self):
        """Inject the fault into the model."""
        pass

    @abstractmethod
    def restore(self):
        """Restore the model to its original state."""
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """
        Return metadata describing the fault for logging and reproducibility.

        The metadata must include a 'fault_type' field that identifies the
        fault class for reconstruction.

        Returns:
            Dictionary containing all information needed to reproduce the fault.
        """
        pass

    @classmethod
    @abstractmethod
    def from_metadata(cls, engine: VideoSysEngine, metadata: Dict[str, Any]) -> 'FaultInjector':
        """
        Create a fault injector from saved metadata to replay a specific fault.

        Args:
            engine: The VideoSysEngine containing the pipeline
            metadata: Metadata dict from a previous fault (from get_metadata())

        Returns:
            A fault injector configured to inject the same fault
        """
        pass

    def __enter__(self):
        """Context manager entry: inject the fault."""
        self.inject()
        return self

    def __exit__(self, *args):
        """Context manager exit: restore original state."""
        self.restore()
