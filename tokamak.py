"""Potential-Tokamak experiment."""

from learner.experiment import run_cli

CONFIG = {
    "name": "tokamak_paper",
    "system": "tokamak",
    "seed": 123,
    "dtype": "float64",
    "device": "auto",
    "data": {
        "particles": 500,
        "frames": 5000,
        "dt": 0.01,
        "train_trajectories": 52,
        "validation_trajectories": 3,
        "target_trajectories": 1,
        "epsilon": 0.01,
        "perturb_seed": 456,
        "position_x_range": [1.0, 1.5],
        "momentum_range": [-0.1, 0.1],
        "R_m": 1.0,
        "R_phi": 1.25,
        "k2": 0.05,
        "k4": 0.20,
        "kc": 0.05,
        "integrator": "implicit_midpoint",
        "midpoint_iterations": 10,
        "midpoint_tolerance": 1e-11,
    },
    "reduction": {
        "latent_dimension": 6,
        "methods": ["POD", "COT", "cSVD", "NLP", "SpAE", "WSAE"],
        "nlp": {"iterations": 80, "learning_rate": 0.8, "symplectic_weight": 1000.0},
    },
    "spae": {
        "loss": "reconstruction",  # 设为 "truncation" 使用论文中的截断损失。
        "layers": 6,
        "width": 256,
        "activation": "tanh",
        "iterations": 200000,
        "learning_rate": 0.0007,
        "batch_size": 8192,
        "validation_interval": 500,
        "patience": 80,
    },
    "wsae": {
        "hidden_layers": [512, 256, 128],
        "activation": "elu",
        "iterations": 100000,
        "learning_rate": 0.0003,
        "batch_size": 256,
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
        "learning_rate": 0.0003,
        "batch_size": 4096,
        "validation_interval": 500,
        "patience": 80,
        "integrator": "gauss_legendre_2",
        "fixed_point_iterations": 5,
    },
    "hnn_method_overrides": {
        "POD": {"normalizer": "symplectic_pair", "seed": 123},
        "COT": {"normalizer": "symplectic_pair", "seed": 123},
        "cSVD": {"normalizer": "symplectic_pair", "seed": 123},
        "NLP": {"normalizer": "symplectic_pair", "seed": 123},
        "SpAE": {"normalizer": "symplectic_pair", "seed": 2026},
        "WSAE": {"normalizer": "global_rms", "seed": 123},
    },
    "figures": {
        "trajectory_methods": ["SpAE"],
        "trajectory_particles": [153, 166, 188, 217, 334, 423],
        "trajectory_start": 0,
        "trajectory_stop": 5000,
        "error_log_scale": True,
        "error_metric": "absolute_l2",
    },
}


if __name__ == "__main__":
    run_cli(CONFIG)
