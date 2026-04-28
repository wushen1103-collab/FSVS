"""FSVS-Hybrid experiment utilities.

The package keeps top-level exports lazy so importing lightweight submodules
does not immediately require optional model or chemistry dependencies.
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "load_targets_metadata": ("data", "load_targets_metadata"),
    "compute_hybrid_scores": ("hybrid", "compute_hybrid_scores"),
    "compute_classification_metrics": ("metrics", "compute_classification_metrics"),
    "FiLMPairScorer": ("model", "FiLMPairScorer"),
    "build_query_novelty_mask": ("novelty", "build_query_novelty_mask"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(f".{module_name}", __name__), attr_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)

