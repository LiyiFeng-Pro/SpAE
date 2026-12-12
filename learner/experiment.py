"""三个实验共用的降维与低维动力学学习流程。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch

from .common import atomic_json_dump, resolve_device, seed_everything
from .data import TrajectoryData, generate_dataset
from .henon_rom import evaluate_henon_rom, train_henon_rom
from .hnn import rollout_hnn, train_hnn
from .nn import SymplecticityPreservingAutoencoder, WeaklySymplecticAutoencoder
from .plot import (
    plot_error_curves,
    plot_error_table,
    plot_lattice_phase_trajectories,
    plot_tokamak_trajectories,
    plot_two_stream_triangles,
)
from .reduction import LinearReducer, fit_linear_reducers
from .spae import SPAE_LOSSES, train_spae
from .utils import save_results
from .wsae import train_wsae

Reducer = Union[LinearReducer, SymplecticityPreservingAutoencoder, WeaklySymplecticAutoencoder]


def run_cli(config: dict[str, Any], argv: Optional[Sequence[str]] = None) -> Path:
    """从根目录脚本读取实验配置。命令行参数只对本次运行生效。"""
    parser = argparse.ArgumentParser(description=f"Run the {config['system']} experiment.")
    parser.add_argument(
        "--workflow",
        choices=("spae_hnn", "paper_all"),
        default="spae_hnn",
        help="Train only SpAE+HNN (default) or all methods in the paper.",
    )
    parser.add_argument(
        "--spae-loss",
        "--loss",
        choices=tuple(SPAE_LOSSES),
        default=config["spae"].get("loss", "reconstruction"),
        help="SpAE only: reconstruction MSE or truncation Frobenius norm (default: %(default)s).",
    )
    parser.add_argument("--mode", choices=("train", "smoke"), default="train")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    resolved = deepcopy(config)
    resolved["workflow"] = args.workflow
    resolved["spae"]["loss"] = args.spae_loss
    resolved["reduction"]["methods"] = (
        ["SpAE"] if args.workflow == "spae_hnn" else list(config["reduction"]["methods"])
    )
    # 旧命令沿用原输出路径。截断实验单独保存整套降维器、HNN 和结果。
    name = f"{resolved['name']}_{args.workflow}_{args.mode}"
    if args.spae_loss == "truncation":
        name += "_truncation"
    output = args.output or Path("outputs") / name
    print(f"System   : {resolved['system']}")
    print(f"Workflow : {args.workflow}")
    print(f"Methods  : {', '.join(resolved['reduction']['methods'])}")
    print(f"SpAE loss: {args.spae_loss}")
    print(f"Output   : {output}")
    return run_experiment(
        resolved,
        output,
        mode=args.mode,
        device_override=args.device,
    )


def run_experiment(
    config: dict[str, Any],
    output_dir: Union[str, Path],
    *,
    mode: str = "train",
    device_override: Optional[str] = None,
) -> Path:
    """按所选方法生成轨迹、训练降维器和动力学模型、评估盲测误差并绘图。"""
    if mode not in {"train", "smoke"}:
        raise ValueError("mode must be 'train' or 'smoke'")
    config = make_smoke_config(config) if mode == "smoke" else deepcopy(config)
    if device_override is not None:
        config["device"] = device_override
    if "SpAE" in config["reduction"]["methods"]:
        loss = config["spae"].setdefault("loss", "reconstruction")
        if loss not in SPAE_LOSSES:
            raise ValueError("SpAE loss must be 'reconstruction' or 'truncation'")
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
    models_dir = output_dir / "models"

    # 第一阶段只接收训练和验证轨迹。每个降维器都提供 encode 和 decode。
    reducers = _fit_reducers(config, data.train, data.validation, device, models_dir)

    # Hénon-ROM 自带低维演化网络。其他方法都用 HNN 学习降维后的轨迹。
    if "Henon-ROM" in methods:
        reconstruction, prediction, metadata = _run_henon(config, data, device, models_dir)
        reconstructions["Henon-ROM"] = reconstruction
        predictions["Henon-ROM"] = prediction
        method_metadata["Henon-ROM"] = metadata

    for method in methods:
        if method == "Henon-ROM":
            continue
        reconstruction, prediction, metadata = _run_hnn(
            method, reducers[method], config, data, device, models_dir
        )
        reconstructions[method] = reconstruction
        predictions[method] = prediction
        method_metadata[method] = metadata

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


def _fit_reducers(
    config: dict[str, Any],
    train: np.ndarray,
    validation: np.ndarray,
    device: torch.device,
    models_dir: Path,
) -> dict[str, Reducer]:
    methods = config["reduction"]["methods"]
    latent_dimension = int(config["reduction"]["latent_dimension"])
    reducers: dict[str, Reducer] = {}
    linear_methods = [method for method in methods if method in {"POD", "COT", "cSVD", "NLP"}]
    if linear_methods:
        linear = fit_linear_reducers(
            train.reshape(-1, train.shape[-1]),
            latent_dimension=latent_dimension,
            nlp_config=config["reduction"]["nlp"],
            device=device,
        )
        for method in linear_methods:
            linear[method].save(models_dir / method / "reducer")
            reducers[method] = linear[method]

    if "SpAE" in methods:
        spae_result = train_spae(
            train,
            validation,
            {**config["spae"], "latent_dimension": latent_dimension},
            seed=int(config["seed"]),
            device=device,
            output_dir=models_dir / "SpAE" / "encoder",
        )
        reducers["SpAE"] = spae_result.model

    if "WSAE" in methods:
        wsae_result = train_wsae(
            train,
            validation,
            config["wsae"],
            latent_dimension=latent_dimension,
            seed=int(config["seed"]),
            device=device,
            output_dir=models_dir / "WSAE" / "encoder",
        )
        reducers["WSAE"] = wsae_result.model
    return reducers


def _run_hnn(
    method: str,
    reducer: Reducer,
    config: dict[str, Any],
    data: TrajectoryData,
    device: torch.device,
    models_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """第二阶段在潜空间训练 HNN。最优模型确定后才读取盲测轨迹。"""
    train_latent = _map_states(reducer, data.train, device)
    validation_latent = _map_states(reducer, data.validation, device)

    hnn_config, normalizer_mode, hnn_seed = _hnn_settings(config, method)
    hnn_result = train_hnn(
        train_latent,
        validation_latent,
        hnn_config,
        dt=float(config["data"]["dt"]),
        seed=hnn_seed,
        device=device,
        output_dir=models_dir / method / "hnn",
        normalizer_mode=normalizer_mode,
    )

    # 重建逐帧使用真值。自主预测只从第一帧出发。
    target_latent = _map_states(reducer, data.target, device)
    reconstruction = _map_states(reducer, target_latent, device, decode=True)
    predicted_latent = rollout_hnn(
        hnn_result.model,
        hnn_result.normalizer,
        target_latent[0],
        data.frames,
        dt=float(config["data"]["dt"]),
        hnn_config=hnn_config,
    )
    prediction = _map_states(reducer, predicted_latent, device, decode=True)
    metadata = {
        "encoder_fit_split": "train_only",
        "hnn_training_split": "train_only",
        "checkpoint_selection_split": "validation_only",
        "blind_target_used_before_inference": False,
        "hnn_seed": hnn_seed,
        "normalizer": normalizer_mode,
        "hnn_best_iteration": hnn_result.best_iteration,
        "hnn_best_validation_loss": hnn_result.best_validation_loss,
    }
    if method == "SpAE":
        metadata["spae_loss"] = config["spae"]["loss"]
    return reconstruction, prediction, metadata


@torch.no_grad()
def _map_states(
    reducer: Reducer,
    values: np.ndarray,
    device: torch.device,
    *,
    decode: bool = False,
    batch_size: int = 4096,
) -> np.ndarray:
    """分批编码或解码。恢复轨迹边界以免 HNN 把不同轨迹的首尾当成相邻时刻。"""
    rows = values.reshape(-1, values.shape[-1])
    if len(rows) == 0:
        raise ValueError("cannot apply a map to an empty array")
    if not isinstance(reducer, LinearReducer):
        reducer.eval()
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        if isinstance(reducer, LinearReducer):
            array = np.asarray(batch)
            mapped = reducer.decode(array) if decode else reducer.encode(array)
        else:
            tensor = torch.as_tensor(batch, dtype=torch.float32, device=device)
            result = reducer.decode(tensor) if decode else reducer.encode(tensor)
            mapped = result.cpu().numpy()
        outputs.append(np.asarray(mapped, dtype=np.float64))
    return np.concatenate(outputs, axis=0).reshape(*values.shape[:-1], -1)


def _hnn_settings(config: dict[str, Any], method: str) -> tuple[dict[str, Any], str, int]:
    base = deepcopy(config["hnn"])
    overrides = deepcopy(config.get("hnn_method_overrides", {}).get(method, {}))
    normalizer = str(overrides.pop("normalizer", base.pop("normalizer", "symplectic_pair")))
    seed = int(overrides.pop("seed", config["seed"]))
    base.update(overrides)
    return base, normalizer, seed


def _run_henon(
    config: dict[str, Any],
    data: TrajectoryData,
    device: torch.device,
    models_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if config["system"] != "lattice":
        raise ValueError("Henon-ROM is configured only for the lattice benchmark")
    henon_result = train_henon_rom(
        data.train,
        data.validation,
        config["henon_rom"],
        latent_dimension=int(config["reduction"]["latent_dimension"]),
        seed=int(config["henon_rom"].get("seed", config["seed"])),
        device=device,
        output_dir=models_dir / "Henon-ROM",
    )
    # train_henon_rom 已恢复验证集最优权重。此时才使用盲测轨迹。
    reconstruction, prediction = evaluate_henon_rom(
        henon_result.model,
        data.target,
        device,
        batch_size=int(config["henon_rom"].get("evaluation_batch_size", 128)),
    )
    metadata = {
        "training_split": "train_only",
        "checkpoint_selection_split": "validation_only",
        "blind_target_used_before_inference": False,
        "seed": int(config["henon_rom"].get("seed", config["seed"])),
        "best_iteration": henon_result.best_iteration,
        "best_validation_loss": henon_result.best_validation_loss,
        "elapsed_seconds": henon_result.elapsed_seconds,
    }
    return reconstruction, prediction, metadata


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
