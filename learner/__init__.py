"""Public learner package with lazy imports for lightweight artifact tools."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "HamiltonianNeuralNetwork": ("learner.hnn", "HamiltonianNeuralNetwork"),
    "SymplecticityPreservingAutoencoder": (
        "learner.spae",
        "SymplecticityPreservingAutoencoder",
    ),
    "WeaklySymplecticAutoencoder": (
        "learner.wsae",
        "WeaklySymplecticAutoencoder",
    ),
    "load_hnn": ("learner.hnn", "load_hnn"),
    "load_spae": ("learner.spae", "load_spae"),
    "load_wsae": ("learner.wsae", "load_wsae"),
    "rollout_hnn": ("learner.hnn", "rollout_hnn"),
    "train_hnn": ("learner.hnn", "train_hnn"),
    "train_spae": ("learner.spae", "train_spae"),
    "train_wsae": ("learner.wsae", "train_wsae"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
