"""ExciView: BSE wavefunction analysis tools for FHI-aims."""

# Keep the package version in one place for both Python users and packaging tools.
__version__ = "0.2.0"

from .data import ExcitonState, KPoint
from .run import RunMetadata

__all__ = ["ExcitonState", "KPoint", "RunMetadata", "__version__"]
