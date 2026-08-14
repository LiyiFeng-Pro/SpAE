"""Public learner API for the SpAE Hamiltonian benchmarks."""

from .hnn import HamiltonianNeuralNetwork, load_hnn, rollout_hnn, train_hnn
from .spae import SymplecticityPreservingAutoencoder, load_spae, train_spae
from .wsae import WeaklySymplecticAutoencoder, load_wsae, train_wsae

__all__ = [
    "HamiltonianNeuralNetwork",
    "SymplecticityPreservingAutoencoder",
    "WeaklySymplecticAutoencoder",
    "load_hnn",
    "load_spae",
    "load_wsae",
    "rollout_hnn",
    "train_hnn",
    "train_spae",
    "train_wsae",
]
