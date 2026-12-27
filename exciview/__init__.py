"""ExciView: exciton and NTO analysis for FHI-aims, LibBSE, and ABACUS BSE/LR-TDDFT."""

from importlib import import_module

__version__ = "0.6.1"

_EXPORTS = {
    "ExcitonState": ("data", "ExcitonState"),
    "KPoint": ("data", "KPoint"),
    "RunMetadata": ("run", "RunMetadata"),
    "load": ("_load", "load_conditional_state"),
    "load_states": ("_load", "load_conditional_states"),
    "reciprocal": ("analysis.reciprocal", "exciton_statistics"),
    "conditional_density": ("analysis.conditional", "compute_conditional_density"),
    "nto": ("analysis.nto", "from_state"),
    "dto": ("analysis.dto", "analyze"),
}
__all__ = [*_EXPORTS, "__version__"]


def __getattr__(name):
    if name in {"data", "io", "run"}:
        return import_module(f".{name}", __name__)
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
