"""One-dimensional 6-12 crystal-lattice experiment."""

from learner.experiment import run_cli

CONFIG = {
    "name": "lattice_paper",
    "system": "lattice",
    "seed": 123,
    "dtype": "float64",
    "device": "auto",
    "data": {
        "particles": 500,
        "frames": 1000,
        "dt": 0.01,
        "train_trajectories": 80,
        "validation_trajectories": 10,
        "target_trajectories": 1,
        "epsilon": 0.001,
        "base_displacement_range": 0.1,
        "base_momentum_range": 0.1,
        "mass": 1.0,
        "onsite_strength": 1.0,
        "pair_strength": 0.05,
        "sigma": 1.0,
        "integrator": "velocity_verlet",
    },
    "reduction": {
        "latent_dimension": 8,
        "methods": ["POD", "COT", "cSVD", "NLP", "SpAE", "WSAE"],
        "nlp": {"iterations": 80, "learning_rate": 0.8, "symplectic_weight": 1000.0},
    },
    "spae": {
        "layers": 8,
        "width": 192,
        "activation": "sigmoid",
        "iterations": 160000,
        "learning_rate": 0.0009,
        "batch_size": 8192,
        "validation_interval": 500,
        "patience": 80,
    },
    "wsae": {
        "hidden_layers": [512, 256, 128],
        "activation": "elu",
        "iterations": 85000,
        "learning_rate": 0.0003,
        "batch_size": 128,
        "symplectic_batch_size": 32,
        "alpha": 0.5,
        "validation_interval": 500,
        "patience": 80,
    },
    "hnn": {
        "layers": 6,
        "width": 128,
        "activation": "tanh",
        "iterations": 90000,
        "learning_rate": 0.0007,
        "batch_size": 2048,
        "validation_interval": 500,
        "patience": 80,
        "integrator": "gauss_legendre_2",
        "fixed_point_iterations": 5,
    },
    "hnn_method_overrides": {
        method: {"normalizer": "global_rms" if method == "WSAE" else "symplectic_pair", "seed": 123}
        for method in ("POD", "COT", "cSVD", "NLP", "SpAE", "WSAE")
    },
    "figures": {
        "phase_particles": [141, 330, 302],
        "phase_start": 0,
        "phase_stop": 1000,
        "error_log_scale": True,
        "error_metric": "absolute_l2",
    },
}


if __name__ == "__main__":
    run_cli(CONFIG)
