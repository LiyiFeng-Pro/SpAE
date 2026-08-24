"""End-to-end no-leakage experiment shared by the three short scripts."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from learner.henon_rom import evaluate_henon_rom, train_henon_rom
from learner.hnn import rollout_hnn, train_hnn
from learner.spae import SymplecticityPreservingAutoencoder, train_spae
from learner.wsae import WeaklySymplecticAutoencoder, train_wsae

from .common import atomic_json_dump, resolve_device, seed_everything
from .data import generate_dataset
from .plot import (
    plot_error_curves,
    plot_error_table,
    plot_lattice_phase_trajectories,
    plot_tokamak_trajectories,
    plot_two_stream_triangles,
)
from .reduction import LinearReducer, fit_linear_reducers
from .utils import save_results


def run_cli(config: dict[str, Any], argv: Optional[Sequence[str]] = None) -> Path:
    """Run an embedded experiment configuration from a short root script."""
    parser = argparse.ArgumentParser(description=f"Run the {config['system']} experiment.")
    parser.add_argument(
        "--workflow",
        choices=("spae_hnn", "paper_all"),
        default="spae_hnn",
        help="Train only SpAE+HNN (default) or reproduce every paper method.",
    )
    parser.add_argument("--mode", choices=("train", "smoke"), default="train")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    resolved = deepcopy(config)
    resolved["workflow"] = args.workflow
    resolved["reduction"]["methods"] = (
        ["SpAE"] if args.workflow == "spae_hnn" else list(config["reduction"]["methods"])
    )
    output = args.output or Path("outputs") / (f"{resolved['name']}_{args.workflow}_{args.mode}")
    print(f"System   : {resolved['system']}")
    print(f"Workflow : {args.workflow}")
    print(f"Methods  : {', '.join(resolved['reduction']['methods'])}")
    print(f"Output   : {output}")
    return run_experiment(
        resolved,
        output,
        mode=args.mode,
        device_override=args.device,
    )


def make_smoke_config(config: dict[str, Any]) -> dict[str, Any]:
    """Shrink a paper config for a deterministic end-to-end CI/smoke run."""
    smoke = deepcopy(config)
    smoke["name"] = f"{config['name']}_smoke"
    smoke["device"] = "cpu"
    data = smoke["data"]
    data.update(
        {
            "particles": min(int(data["particles"]), 8),
            "train_trajectories": 2,
            "validation_trajectories": 1,
            "target_trajectories": 1,
        }
    )
    if smoke["system"] == "two_stream":
        data.update({"advances": 8, "frames": 9, "ewald_modes": min(int(data["ewald_modes"]), 4)})
        smoke["figures"]["triangle_particles"] = [0, 1, 2, 3, 4, 5]
        smoke["figures"]["times"] = [0, 2, 4, 8]
    else:
        data["frames"] = 9
        if smoke["system"] == "lattice":
            smoke["figures"]["phase_particles"] = [0, 1, 2]
        else:
            smoke["figures"].update(
                {"trajectory_particles": [0, 1, 2], "trajectory_start": 0, "trajectory_stop": 9}
            )
    smoke["reduction"]["latent_dimension"] = 4
    smoke["reduction"]["nlp"].update(
        {"iterations": 2, "learning_rate": 0.05, "symplectic_weight": 10.0, "max_samples": 32}
    )
    smoke["spae"].update(
        {
            "layers": 2,
            "width": 16,
            "iterations": 3,
            "batch_size": 16,
            "validation_interval": 1,
            "patience": 3,
        }
    )
    smoke["wsae"].update(
        {
            "hidden_layers": [16, 8],
            "iterations": 3,
            "batch_size": 8,
            "symplectic_batch_size": 4,
            "validation_interval": 1,
            "patience": 3,
        }
    )
    smoke["hnn"].update(
        {
            "layers": 2,
            "width": 16,
            "iterations": 3,
            "batch_size": 8,
            "validation_interval": 1,
            "patience": 3,
            "fixed_point_iterations": 1,
        }
    )
    if "henon_rom" in smoke:
        smoke["henon_rom"].update(
            {
                "reducer_layers": 1,
                "reducer_width": 12,
                "reflectors": 1,
                "flow_layers": 1,
                "flow_width": 8,
                "unroll_steps": 2,
                "batch_size": 4,
                "iterations": 2,
                "validation_interval": 1,
                "patience": 2,
                "hamiltonian_warmup_iterations": 0,
                "hamiltonian_ramp_iterations": 0,
                "dtype": "float32",
            }
        )
    smoke.pop("hnn_method_overrides", None)
    return smoke


def run_experiment(
    config: dict[str, Any],
    output_dir: Union[str, Path],
    *,
    mode: str = "train",
    device_override: Optional[str] = None,
) -> Path:
    """Run a complete no-leakage benchmark and write publication artifacts.

    `mode='smoke'` reduces the workload only; it retains all methods and output
    types so it validates the same pipeline as the full experiment.
    """
    if mode not in {"train", "smoke"}:
        raise ValueError("mode must be 'train' or 'smoke'")
    config = make_smoke_config(config) if mode == "smoke" else deepcopy(config)
    if device_override is not None:
        config["device"] = device_override
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(config, output_dir / "resolved_config.json")
    seed_everything(int(config["seed"]))
    device = resolve_device(config.get("device"))

    data = generate_dataset(config, output_dir / "data")
    methods = list(config["reduction"]["methods"])
    reconstructions: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}
    method_metadata: dict[str, dict[str, Any]] = {}
    train_rows = data.train.reshape(-1, data.state_dimension)

    linear_methods = [method for method in methods if method in {"POD", "COT", "cSVD", "NLP"}]
    reducers: dict[str, LinearReducer] = {}
    if linear_methods:
        reducers = fit_linear_reducers(
            train_rows,
            latent_dimension=int(config["reduction"]["latent_dimension"]),
            nlp_config=config["reduction"]["nlp"],
            device=device,
        )
        for method in linear_methods:
            reducers[method].save(output_dir / "models" / method / "reducer")

    spae_model: Optional[SymplecticityPreservingAutoencoder] = None
    if "SpAE" in methods:
        spae_config = {
            **config["spae"],
            "latent_dimension": int(config["reduction"]["latent_dimension"]),
        }
        spae_result = train_spae(
            data.train,
            data.validation,
            spae_config,
            seed=int(config["seed"]),
            device=device,
            output_dir=output_dir / "models" / "SpAE" / "encoder",
        )
        spae_model = spae_result.model  # type: ignore[assignment]

    wsae_model: Optional[WeaklySymplecticAutoencoder] = None
    if "WSAE" in methods:
        wsae_result = train_wsae(
            data.train,
            data.validation,
            config["wsae"],
            latent_dimension=int(config["reduction"]["latent_dimension"]),
            seed=int(config["seed"]),
            device=device,
            output_dir=output_dir / "models" / "WSAE" / "encoder",
        )
        wsae_model = wsae_result.model  # type: ignore[assignment]

    if "Henon-ROM" in methods:
        if config["system"] != "lattice":
            raise ValueError("Henon-ROM is configured only for the lattice benchmark")
        henon_result = train_henon_rom(
            data.train,
            data.validation,
            config["henon_rom"],
            latent_dimension=int(config["reduction"]["latent_dimension"]),
            seed=int(config["henon_rom"].get("seed", config["seed"])),
            device=device,
            output_dir=output_dir / "models" / "Henon-ROM",
        )
        # The target remains untouched until the validation-best checkpoint is
        # loaded by train_henon_rom.
        reconstruction, prediction = evaluate_henon_rom(
            henon_result.model,
            data.target,
            device,
            batch_size=int(config["henon_rom"].get("evaluation_batch_size", 128)),
        )
        reconstructions["Henon-ROM"] = reconstruction
        predictions["Henon-ROM"] = prediction
        method_metadata["Henon-ROM"] = {
            "training_split": "train_only",
            "checkpoint_selection_split": "validation_only",
            "blind_target_used_before_inference": False,
            "seed": int(config["henon_rom"].get("seed", config["seed"])),
            "best_iteration": henon_result.best_iteration,
            "best_validation_loss": henon_result.best_validation_loss,
            "elapsed_seconds": henon_result.elapsed_seconds,
        }

    for method in methods:
        if method == "Henon-ROM":
            continue
        encoder, decoder = _method_maps(method, reducers, spae_model, wsae_model)
        train_latent = _apply_map_to_trajectories(data.train, encoder, device)
        validation_latent = _apply_map_to_trajectories(data.validation, encoder, device)

        hnn_config, normalizer_mode, hnn_seed = _hnn_settings(config, method)
        hnn_result = train_hnn(
            train_latent,
            validation_latent,
            hnn_config,
            dt=float(config["data"]["dt"]),
            seed=hnn_seed,
            device=device,
            output_dir=output_dir / "models" / method / "hnn",
            normalizer_mode=normalizer_mode,
        )

        # The blind target is first touched only after both the reducer and HNN
        # checkpoints have been selected from train/validation data.
        target_latent = _apply_map(data.target, encoder, device)
        reconstructions[method] = _apply_map(target_latent, decoder, device)
        predicted_latent = rollout_hnn(
            hnn_result.model,
            hnn_result.normalizer,
            target_latent[0],
            data.frames,
            dt=float(config["data"]["dt"]),
            hnn_config=hnn_config,
        )
        predictions[method] = _apply_map(predicted_latent, decoder, device)
        method_metadata[method] = {
            "encoder_fit_split": "train_only",
            "hnn_training_split": "train_only",
            "checkpoint_selection_split": "validation_only",
            "blind_target_used_before_inference": False,
            "hnn_seed": hnn_seed,
            "normalizer": normalizer_mode,
            "hnn_best_iteration": hnn_result.best_iteration,
            "hnn_best_validation_loss": hnn_result.best_validation_loss,
        }

    table = save_results(data.target, reconstructions, predictions, output_dir / "results")
    figures_dir = output_dir / "figures"
    plot_error_curves(
        data.target,
        reconstructions,
        predictions,
        figures_dir,
        _system_title(config["system"]),
        log_scale=bool(config["figures"].get("error_log_scale", True)),
        metric=str(config["figures"].get("error_metric", "absolute_l2")),
    )
    plot_error_table(table, figures_dir, _system_title(config["system"]))
    _plot_trajectory_figure(config, data.target, predictions, figures_dir)
    atomic_json_dump(
        {
            "status": "complete",
            "mode": mode,
            "workflow": config.get("workflow", "custom"),
            "device": str(device),
            "data_contract": data.metadata,
            "method_metadata": method_metadata,
            "result_files": {
                "summary": "results/error_summary.csv",
                "matrices": "results/matrices",
                "figures": "figures",
            },
        },
        output_dir / "output_manifest.json",
    )
    return output_dir


def _method_maps(
    method: str,
    reducers: dict[str, LinearReducer],
    spae: Optional[SymplecticityPreservingAutoencoder],
    wsae: Optional[WeaklySymplecticAutoencoder],
) -> Tuple[
    Union[Callable[[np.ndarray], np.ndarray], object],
    Union[Callable[[np.ndarray], np.ndarray], object],
]:
    if method in reducers:
        return reducers[method].encode, reducers[method].decode
    if method == "SpAE" and spae is not None:
        return (spae, "encode"), (spae, "decode")
    if method == "WSAE" and wsae is not None:
        return (wsae, "encode"), (wsae, "decode")
    raise ValueError(f"No encoder/decoder was fitted for {method}")


def _apply_map_to_trajectories(
    values: np.ndarray,
    mapping: Union[Callable[[np.ndarray], np.ndarray], object],
    device: torch.device,
) -> np.ndarray:
    rows = values.reshape(-1, values.shape[-1])
    mapped = _apply_map(rows, mapping, device)
    return mapped.reshape(*values.shape[:-1], mapped.shape[-1])


def _apply_map(
    values: np.ndarray,
    mapping: Union[Callable[[np.ndarray], np.ndarray], object],
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Apply a linear or neural map in bounded-memory batches."""
    if len(values) == 0:
        raise ValueError("cannot apply a map to an empty array")
    outputs: list[np.ndarray] = []
    if callable(mapping):
        for start in range(0, len(values), batch_size):
            batch = np.asarray(values[start : start + batch_size])
            outputs.append(np.asarray(mapping(batch), dtype=np.float64))
    else:
        model, operation = mapping  # type: ignore[misc]
        model.eval()
        with torch.no_grad():
            for start in range(0, len(values), batch_size):
                batch = torch.as_tensor(
                    values[start : start + batch_size], dtype=torch.float32, device=device
                )
                outputs.append(
                    getattr(model, operation)(batch).detach().cpu().numpy().astype(np.float64)
                )
    return np.concatenate(outputs, axis=0)


def _hnn_settings(config: dict[str, Any], method: str) -> tuple[dict[str, Any], str, int]:
    base = deepcopy(config["hnn"])
    overrides = deepcopy(config.get("hnn_method_overrides", {}).get(method, {}))
    normalizer = str(overrides.pop("normalizer", base.pop("normalizer", "symplectic_pair")))
    seed = int(overrides.pop("seed", config["seed"]))
    base.update(overrides)
    return base, normalizer, seed


def _plot_trajectory_figure(
    config: dict[str, Any],
    ground_truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    system = config["system"]
    selected = config["figures"].get("trajectory_methods")
    if selected is not None:
        predictions = {method: predictions[method] for method in selected if method in predictions}
    if system == "lattice":
        plot_lattice_phase_trajectories(
            ground_truth, predictions, config["figures"]["phase_particles"], output_dir
        )
    elif system == "tokamak":
        plot_tokamak_trajectories(
            ground_truth,
            predictions,
            config["figures"]["trajectory_particles"],
            output_dir,
            config["figures"]["trajectory_start"],
            config["figures"]["trajectory_stop"],
        )
    elif system == "two_stream":
        domain_length = 2.0 * np.pi / float(config["data"]["h_parameter"])
        plot_two_stream_triangles(
            ground_truth,
            predictions,
            config["figures"]["triangle_particles"],
            config["figures"]["times"],
            output_dir,
            domain_length=domain_length,
        )
    else:  # pragma: no cover
        raise ValueError(f"Unknown system {system}")


def _system_title(system: str) -> str:
    return {
        "lattice": "One-dimensional 6-12 crystal lattice",
        "tokamak": "Potential Tokamak",
        "two_stream": "Two-stream instability",
    }[system]
