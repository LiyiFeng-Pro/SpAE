"""按需导入网络和训练函数。单独核验论文矩阵时无需加载 PyTorch。"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_MODULES = ("data", "integrator", "nn")
_EXPORTS = {
    "HamiltonianNeuralNetwork": "nn",
    "SymplecticityPreservingAutoencoder": "nn",
    "WeaklySymplecticAutoencoder": "nn",
    "load_hnn": "hnn",
    "load_spae": "spae",
    "load_wsae": "wsae",
    "rollout_hnn": "hnn",
    "spae_loss": "spae",
    "train_hnn": "hnn",
    "train_spae": "spae",
    "train_wsae": "wsae",
}

__all__ = sorted([*_MODULES, *_EXPORTS])


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        return import_module(f".{name}", __name__)
    if name not in _EXPORTS:
        raise AttributeError(name)
    module = import_module(f".{_EXPORTS[name]}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
