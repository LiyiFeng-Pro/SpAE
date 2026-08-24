"""English-only publication-style plots for reconstruction and prediction results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .utils import per_snapshot_l2, per_snapshot_relative_l2

METHOD_STYLE = {
    "POD": {"color": "#17becf", "linestyle": ":", "linewidth": 2.8},
    "COT": {"color": "#ff7f0e", "linestyle": "--", "linewidth": 2.8},
    "cSVD": {"color": "#8c564b", "linestyle": "--", "linewidth": 2.8},
    "NLP": {"color": "#9467bd", "linestyle": "-.", "linewidth": 2.8},
    "SpAE": {"color": "#2ca02c", "linestyle": "-", "linewidth": 3.4},
    "WSAE": {"color": "#1f77b4", "linestyle": "-", "linewidth": 3.2},
    "Henon-ROM": {"color": "#e53935", "linestyle": "-", "linewidth": 2.8},
    "Ground Truth": {"color": "#111111", "linestyle": "-", "linewidth": 2.5},
}
METHOD_ORDER = ("SpAE", "WSAE", "Henon-ROM", "COT", "cSVD", "NLP", "POD")
METHOD_DISPLAY = {"Henon-ROM": "Hénon-ROM"}


def _style(name: str) -> dict:
    return METHOD_STYLE.get(name, {"color": "#444444", "linestyle": "-", "linewidth": 2.5})


def _display(name: str) -> str:
    return METHOD_DISPLAY.get(name, name)


def _ordered_methods(methods: Mapping[str, np.ndarray]) -> list[str]:
    """Use the manuscript method order, while preserving unexpected extras."""
    known = [method for method in METHOD_ORDER if method in methods]
    extras = [method for method in methods if method not in METHOD_ORDER]
    return known + extras


def plot_error_curves(
    ground_truth: np.ndarray,
    reconstructions: Mapping[str, np.ndarray],
    predictions: Mapping[str, np.ndarray],
    output_dir: Union[str, Path],
    system_title: str,
    *,
    log_scale: bool = True,
    metric: str = "absolute_l2",
) -> pd.DataFrame:
    """Draw matching reconstruction/prediction panels and export curve data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True)
    rows: list[dict[str, Union[float, int, str]]] = []
    time = np.arange(len(ground_truth))
    metric_functions = {
        "absolute_l2": (per_snapshot_l2, "Per-snapshot L2 error"),
        "relative_l2": (per_snapshot_relative_l2, "Per-snapshot relative L2 error"),
    }
    if metric not in metric_functions:
        raise ValueError("metric must be 'absolute_l2' or 'relative_l2'")
    metric_function, y_label = metric_functions[metric]
    for method in _ordered_methods(reconstructions):
        reconstruction_curve = metric_function(ground_truth, reconstructions[method])
        prediction_curve = metric_function(ground_truth, predictions[method])
        style = _style(method)
        axes[0].plot(time, reconstruction_curve, label=_display(method), **style)
        axes[1].plot(time, prediction_curve, label=_display(method), **style)
        rows.extend(
            {
                "Snapshot": int(index),
                "Method": method,
                "Quantity": f"Reconstruction {metric}",
                "Value": float(value),
            }
            for index, value in enumerate(reconstruction_curve)
        )
        rows.extend(
            {
                "Snapshot": int(index),
                "Method": method,
                "Quantity": f"Prediction {metric}",
                "Value": float(value),
            }
            for index, value in enumerate(prediction_curve)
        )
    for axis, title in zip(axes, ("(a) Reconstruction", "(b) Prediction")):
        axis.set_title(title, fontsize=20, fontweight="bold")
        axis.set_xlabel("Snapshot index", fontsize=18)
        axis.set_ylabel(y_label, fontsize=18)
        axis.tick_params(labelsize=14)
        axis.grid(True, which="both", linestyle="--", alpha=0.35)
        if log_scale:
            axis.set_yscale("log")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(7, len(labels)),
        fontsize=15,
        frameon=True,
    )
    figure.suptitle(
        f"{system_title}: reconstruction and prediction errors", fontsize=22, fontweight="bold"
    )
    figure.tight_layout(rect=(0, 0.11, 1, 0.92))
    figure.savefig(
        output_dir / "reconstruction_prediction_l2_errors.png", dpi=240, bbox_inches="tight"
    )
    figure.savefig(output_dir / "reconstruction_prediction_l2_errors.pdf", bbox_inches="tight")
    plt.close(figure)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "reconstruction_prediction_l2_errors.csv", index=False)
    return frame


def plot_error_table(table: pd.DataFrame, output_dir: Union[str, Path], system_title: str) -> None:
    """Render the global reconstruction/prediction error summary as a PNG/PDF table."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shown = table.copy()
    for column in shown.columns:
        if "error" in column.lower():
            shown[column] = shown[column].map(lambda value: f"{value:.3e}")
    figure, axis = plt.subplots(figsize=(18, max(3.0, 0.7 * (len(shown) + 2))))
    axis.axis("off")
    rendered = axis.table(
        cellText=shown.values, colLabels=shown.columns, cellLoc="center", loc="center"
    )
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(13)
    rendered.scale(1.1, 1.9)
    for (row, _column), cell in rendered.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1f2937")
            cell.set_text_props(color="white", weight="bold")
        elif row == 1:
            cell.set_text_props(color="#16843a", weight="bold")
        cell.set_edgecolor("#cbd5e1")
    axis.set_title(
        f"{system_title}: global reconstruction and prediction errors",
        fontsize=20,
        fontweight="bold",
        pad=20,
    )
    figure.tight_layout()
    figure.savefig(output_dir / "error_summary_table.png", dpi=240, bbox_inches="tight")
    figure.savefig(output_dir / "error_summary_table.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_lattice_phase_trajectories(
    ground_truth: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    particles: Sequence[int],
    output_dir: Union[str, Path],
) -> None:
    """Plot q-p trajectories for selected lattice particles across all methods."""
    _plot_phase_grid(
        ground_truth,
        predictions,
        particles,
        output_dir,
        title="Crystal lattice: predicted phase trajectories",
    )


def _plot_phase_grid(
    ground_truth: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    particles: Sequence[int],
    output_dir: Union[str, Path],
    title: str,
) -> None:
    output_dir = Path(output_dir)
    methods = ["Ground Truth", *_ordered_methods(predictions)]
    states = {"Ground Truth": ground_truth, **predictions}
    n = ground_truth.shape[1] // 2
    figure, axes = plt.subplots(
        len(particles),
        len(methods),
        figsize=(3.2 * len(methods), 3.0 * len(particles)),
        squeeze=False,
    )
    for row, particle in enumerate(particles):
        for column, method in enumerate(methods):
            axis = axes[row, column]
            values = states[method]
            axis.plot(values[:, n + particle], values[:, particle], **_style(method))
            axis.scatter(
                values[0, n + particle],
                values[0, particle],
                color="red",
                edgecolor="black",
                s=35,
                zorder=3,
            )
            axis.scatter(
                values[-1, n + particle],
                values[-1, particle],
                color="black",
                marker="x",
                s=48,
                linewidths=1.7,
                zorder=3,
            )
            if row == 0:
                axis.set_title(_display(method), fontsize=16, fontweight="bold")
            if column == 0:
                axis.set_ylabel(
                    f"Particle {particle + 1}\nMomentum p", fontsize=13, fontweight="bold"
                )
            if row == len(particles) - 1:
                axis.set_xlabel("Position q", fontsize=13)
            axis.tick_params(labelsize=10)
            axis.grid(True, linestyle="--", alpha=0.3)
    figure.suptitle(title, fontsize=20, fontweight="bold")
    figure.text(
        0.5, 0.01, "Red dot: initial state     Black cross: final state", ha="center", fontsize=14
    )
    figure.tight_layout(rect=(0.03, 0.06, 1, 0.94))
    figure.savefig(output_dir / "predicted_phase_trajectories.png", dpi=240, bbox_inches="tight")
    figure.savefig(output_dir / "predicted_phase_trajectories.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_tokamak_trajectories(
    ground_truth: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    particles: Sequence[int],
    output_dir: Union[str, Path],
    start: int,
    stop: int,
) -> None:
    """Plot selected three-dimensional Tokamak position trajectories."""
    output_dir = Path(output_dir)
    methods = ["Ground Truth", *_ordered_methods(predictions)]
    states = {"Ground Truth": ground_truth, **predictions}
    n = ground_truth.shape[1] // 6
    start, stop = max(0, int(start)), min(int(stop), len(ground_truth))
    figure = plt.figure(figsize=(3.7 * len(particles), 3.9 * len(methods)))
    for column, particle in enumerate(particles):
        gt = _tokamak_position(ground_truth[start:stop], n, particle)
        limits = [(gt[:, dimension].min(), gt[:, dimension].max()) for dimension in range(3)]
        for row, method in enumerate(methods):
            axis = figure.add_subplot(
                len(methods),
                len(particles),
                row * len(particles) + column + 1,
                projection="3d",
            )
            position = _tokamak_position(states[method][start:stop], n, particle)
            axis.plot(position[:, 0], position[:, 1], position[:, 2], **_style(method))
            axis.scatter(*position[0], color="red", edgecolor="black", s=30, zorder=3)
            axis.scatter(*position[-1], color="black", marker="x", s=48, linewidths=1.8, zorder=3)
            for setter, (lower, upper) in zip(
                (axis.set_xlim, axis.set_ylim, axis.set_zlim), limits
            ):
                margin = max((upper - lower) * 0.05, 1e-8)
                setter(lower - margin, upper + margin)
            if row == 0:
                axis.set_title(f"Particle {particle + 1}", fontsize=15, fontweight="bold")
            if column == 0:
                axis.text2D(
                    -0.22,
                    0.5,
                    _display(method),
                    transform=axis.transAxes,
                    rotation=90,
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                )
            axis.set_xlabel("X", fontsize=10)
            axis.set_ylabel("Y", fontsize=10)
            axis.set_zlabel("Z", fontsize=10)
            axis.tick_params(labelsize=8)
            axis.view_init(elev=27, azim=-57)
    figure.suptitle(
        f"Potential Tokamak: predicted 3D trajectories (snapshots {start}-{stop - 1})",
        fontsize=20,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.015,
        f"Red dot: initial state (snapshot {start})     "
        f"Black cross: final state (snapshot {stop - 1})",
        ha="center",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.04, 0.06, 1, 0.93))
    figure.savefig(output_dir / "predicted_3d_trajectories.png", dpi=240, bbox_inches="tight")
    figure.savefig(output_dir / "predicted_3d_trajectories.pdf", bbox_inches="tight")
    plt.close(figure)


def _tokamak_position(states: np.ndarray, n: int, particle: int) -> np.ndarray:
    positions = states[:, 3 * n :].reshape(len(states), n, 3)
    return positions[:, particle, :]


def plot_two_stream_triangles(
    ground_truth: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    particles: Sequence[int],
    times: Sequence[int],
    output_dir: Union[str, Path],
    *,
    domain_length: float = 8.0 * np.pi,
) -> None:
    """Show two rotating p-q triangles at several times for every method.

    The spatial coordinate is periodic, so positions are wrapped to the
    physical interval before drawing. This prevents a long unwrapped drift
    from making the tracked triangles visually disappear.
    """
    if len(particles) != 6:
        raise ValueError("two-stream figure requires exactly six selected particles")
    output_dir = Path(output_dir)
    methods = ["Ground Truth", *_ordered_methods(predictions)]
    states = {"Ground Truth": ground_truth, **predictions}
    n = ground_truth.shape[1] // 2
    figure, axes = plt.subplots(
        len(methods), len(times), figsize=(4.0 * len(times), 2.65 * len(methods)), squeeze=False
    )
    all_p = ground_truth[:, :n]
    positive_stream = ground_truth[0, :n] >= 0.0
    negative_stream = ~positive_stream
    q_limits = (0.0, float(domain_length))
    p_limits = (float(all_p.min()), float(all_p.max()))
    left, right = np.asarray(particles[:3]), np.asarray(particles[3:])
    for row, method in enumerate(methods):
        for column, time in enumerate(times):
            axis = axes[row, column]
            values = states[method][time]
            q, p = np.mod(values[n:], domain_length), values[:n]
            axis.scatter(
                q[positive_stream],
                p[positive_stream],
                s=4.0,
                color="#377eb8",
                alpha=0.75,
                rasterized=True,
            )
            axis.scatter(
                q[negative_stream],
                p[negative_stream],
                s=4.0,
                color="#ff7f00",
                alpha=0.75,
                rasterized=True,
            )
            _plot_periodic_triangle(
                axis,
                q[left],
                p[left],
                domain_length,
                color="#e41a1c",
                linestyle="-",
            )
            _plot_periodic_triangle(
                axis,
                q[right],
                p[right],
                domain_length,
                color="#2ca02c",
                linestyle="--",
            )
            axis.set_xlim(*q_limits)
            axis.set_ylim(*p_limits)
            axis.grid(True, linestyle="--", alpha=0.25)
            axis.tick_params(labelsize=9)
            if row == 0:
                axis.set_title(f"t = {time * 0.01:.2f} s", fontsize=15, fontweight="bold")
            if column == 0:
                axis.set_ylabel(_display(method) + "\np", fontsize=13, fontweight="bold")
            if row == len(methods) - 1:
                axis.set_xlabel("q", fontsize=13, fontweight="bold")
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", color="#377eb8", label=r"Stream with $p(0)\geq 0$"
        ),
        Line2D([], [], marker="o", linestyle="", color="#ff7f00", label=r"Stream with $p(0)<0$"),
        Line2D([], [], color="#e41a1c", linewidth=2.5, label="Left triangle"),
        Line2D([], [], color="#2ca02c", linestyle="--", linewidth=2.5, label="Right triangle"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=13, frameon=False)
    figure.tight_layout(rect=(0.03, 0.06, 1, 0.99))
    figure.savefig(output_dir / "predicted_rotating_triangles.png", dpi=240, bbox_inches="tight")
    figure.savefig(output_dir / "predicted_rotating_triangles.pdf", bbox_inches="tight")
    plt.close(figure)


def _plot_periodic_triangle(
    axis: plt.Axes,
    q: np.ndarray,
    p: np.ndarray,
    domain_length: float,
    *,
    color: str,
    linestyle: str,
) -> None:
    """Draw a triangle with minimum-image links on a periodic spatial axis."""
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    center = (
        np.angle(np.mean(np.exp(2j * np.pi * q / domain_length))) * domain_length / (2.0 * np.pi)
    )
    if center < 0.0:
        center += domain_length
    local_q = center + ((q - center + 0.5 * domain_length) % domain_length - 0.5 * domain_length)
    wrapped_q = np.mod(local_q, domain_length)
    ordered_q = np.concatenate((wrapped_q, wrapped_q[:1]))
    ordered_p = np.concatenate((p, p[:1]))
    # Break links that cross the periodic plot boundary; the companion segment
    # is still visible on the opposite edge instead of spanning the whole panel.
    jumps = np.abs(np.diff(ordered_q)) > 0.5 * domain_length
    if np.any(jumps):
        ordered_q = ordered_q.astype(float)
        ordered_p = ordered_p.astype(float)
        ordered_q[1:][jumps] = np.nan
        ordered_p[1:][jumps] = np.nan
    axis.plot(
        ordered_q,
        ordered_p,
        color=color,
        linestyle=linestyle,
        linewidth=3.0,
        zorder=3,
    )
