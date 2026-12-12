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
        "methods": ["POD", "COT", "cSVD", "NLP", "SpAE", "WSAE", "Henon-ROM"],
        "nlp": {"iterations": 80, "learning_rate": 0.8, "symplectic_weight": 1000.0},
    },
    "spae": {
        "loss": "reconstruction",  # 设为 "truncation" 使用论文中的截断损失。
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
    "henon_rom": {
        "reducer_layers": 2,
        "reducer_width": 300,
        "reflectors": 4,
        "flow_layers": 2,
        "flow_width": 30,
        "unroll_steps": 6,
        "batch_size": 1000,
        "iterations": 15000,
        "learning_rate": 0.001,
        "learning_rate_decay_steps": 39,
        "learning_rate_decay_rate": 0.99,
        "hamiltonian_weight": 0.01,
        "minimum_lattice_distance": 0.7,
        "hamiltonian_warmup_iterations": 500,
        "hamiltonian_ramp_iterations": 500,
        "input_noise_std": 0.001,
        "dtype": "float64",
        "validation_interval": 250,
        "patience": 40,
        "seed": 123,
        "evaluation_batch_size": 64,
    },
    "figures": {
        "trajectory_methods": ["SpAE", "WSAE", "Henon-ROM", "COT", "cSVD", "NLP", "POD"],
        "phase_particles": [141, 302, 330],
        "phase_start": 0,
        "phase_stop": 1000,
        "error_log_scale": True,
        "error_metric": "absolute_l2",
    },
}


if __name__ == "__main__":
    run_cli(CONFIG)
