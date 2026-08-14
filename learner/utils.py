"""Metrics and standardized result serialization for all benchmark systems."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MethodMetrics:
    """Target-trajectory reconstruction and rollout errors for one method."""

    method: str
    reconstruction_absolute_error: float
    reconstruction_relative_error: float
    prediction_absolute_error: float
    prediction_relative_error: float


def global_errors(reference: np.ndarray, estimate: np.ndarray) -> tuple[float, float]:
    """Return Frobenius absolute and relative error over a complete trajectory."""
    reference = np.asarray(reference)
    estimate = np.asarray(estimate)
    if reference.shape != estimate.shape:
        raise ValueError(f"shape mismatch: reference={reference.shape}, estimate={estimate.shape}")
    absolute = float(np.linalg.norm(estimate - reference))
    relative = absolute / max(float(np.linalg.norm(reference)), np.finfo(float).tiny)
    return absolute, relative


def per_snapshot_l2(reference: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Return ||estimate_t - reference_t||_2 for every stored snapshot."""
    reference = np.asarray(reference)
    estimate = np.asarray(estimate)
    if reference.shape != estimate.shape:
        raise ValueError(f"shape mismatch: reference={reference.shape}, estimate={estimate.shape}")
    return np.linalg.norm(estimate - reference, axis=1)


def per_snapshot_relative_l2(reference: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Return ||estimate_t-reference_t||_2 / ||reference_t||_2 per snapshot."""
    absolute = per_snapshot_l2(reference, estimate)
    denominator = np.linalg.norm(np.asarray(reference), axis=1)
    return absolute / np.maximum(denominator, np.finfo(float).tiny)


def evaluate_methods(
    ground_truth: np.ndarray,
    reconstructions: Mapping[str, np.ndarray],
    predictions: Mapping[str, np.ndarray],
) -> list[MethodMetrics]:
    """Evaluate exactly the same target data against every supplied method."""
    if set(reconstructions) != set(predictions):
        raise ValueError("reconstructions and predictions must contain identical method names")
    metrics: list[MethodMetrics] = []
    for method in reconstructions:
        reconstruction_absolute, reconstruction_relative = global_errors(
            ground_truth, reconstructions[method]
        )
        prediction_absolute, prediction_relative = global_errors(ground_truth, predictions[method])
        metrics.append(
            MethodMetrics(
                method=method,
                reconstruction_absolute_error=reconstruction_absolute,
                reconstruction_relative_error=reconstruction_relative,
                prediction_absolute_error=prediction_absolute,
                prediction_relative_error=prediction_relative,
            )
        )
    return sorted(metrics, key=lambda item: item.prediction_relative_error)


def metrics_frame(metrics: list[MethodMetrics]) -> pd.DataFrame:
    """Return a manuscript-friendly ranking table."""
    rows = [
        {
            "Rank": index,
            "Method": item.method,
            "Reconstruction absolute error": item.reconstruction_absolute_error,
            "Reconstruction relative error": item.reconstruction_relative_error,
            "Prediction absolute error": item.prediction_absolute_error,
            "Prediction relative error": item.prediction_relative_error,
        }
        for index, item in enumerate(metrics, start=1)
    ]
    return pd.DataFrame(rows)


def save_results(
    ground_truth: np.ndarray,
    reconstructions: Mapping[str, np.ndarray],
    predictions: Mapping[str, np.ndarray],
    output_dir: Union[str, Path],
) -> pd.DataFrame:
    """Save target matrices and the global-error table with a stable layout."""
    output_dir = Path(output_dir)
    matrices_dir = output_dir / "matrices"
    matrices_dir.mkdir(parents=True, exist_ok=True)
    np.save(matrices_dir / "ground_truth.npy", np.asarray(ground_truth))
    for method in reconstructions:
        method_dir = matrices_dir / method
        method_dir.mkdir(exist_ok=True)
        np.save(method_dir / "reconstruction.npy", np.asarray(reconstructions[method]))
        np.save(method_dir / "prediction.npy", np.asarray(predictions[method]))
    frame = metrics_frame(evaluate_methods(ground_truth, reconstructions, predictions))
    frame.to_csv(output_dir / "error_summary.csv", index=False)
    return frame
