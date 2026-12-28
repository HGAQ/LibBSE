"""Load analysis modules on demand so NumPy-only analyses stay lightweight."""

from importlib import import_module

__all__ = ["mulliken", "volumetric", "reciprocal", "spectrum", "conditional", "nto", "dto"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{name}", __name__)
    globals()[name] = module
    return module


def __dir__():
    return sorted(set(globals()) | set(__all__))
