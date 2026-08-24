"""Verify a released artifact bundle and regenerate manuscript Tables 2-4 and Figures 2-7."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from learner.plot import (
    plot_error_curves,
    plot_error_table,
    plot_lattice_phase_trajectories,
    plot_tokamak_trajectories,
    plot_two_stream_triangles,
)
from learner.utils import evaluate_methods, global_errors, metrics_frame

ROOT = Path(__file__).resolve().parent
SYSTEMS = ("lattice", "tokamak", "two_stream")
SYSTEM_TITLES = {
    "lattice": "One-dimensional 6-12 crystal lattice",
    "tokamak": "Potential Tokamak",
    "two_stream": "Two-stream instability",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="Directory containing lattice/, tokamak/, and two_stream/ artifact folders.",
    )
    parser.add_argument("--system", choices=(*SYSTEMS, "all"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_reproduction")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_expected_results(system: str) -> dict[str, dict[str, float]]:
    expected: dict[str, dict[str, float]] = {}
    with (ROOT / "paper_results.csv").open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["System"] != system:
                continue
            expected[row["Method"]] = {
                key: float(row[key])
                for key in (
                    "Reconstruction absolute error",
                    "Reconstruction relative error",
                    "Prediction absolute error",
                    "Prediction relative error",
                )
            }
    return expected


def verify_files(source: Path, metadata: dict[str, Any]) -> list[str]:
    verified: list[str] = []
    for relative, record in metadata["files"].items():
        path = source / Path(relative.replace("\\", "/"))
        if not path.is_file():
            raise FileNotFoundError(f"Registered artifact is missing: {path}")
        if path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"File-size mismatch: {path}")
        if sha256(path) != str(record["sha256"]):
            raise ValueError(f"SHA-256 mismatch: {path}")
        verified.append(relative)
    return verified


def load_matrices(
    source: Path, methods: list[str]
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    ground_truth = np.load(source / "ground_truth.npy", mmap_mode="r")

    def load_method_matrix(path: Path) -> np.ndarray:
        values = np.load(path, mmap_mode="r")
        # Some retained trainers keep the explicit one-target trajectory axis.
        if values.ndim == ground_truth.ndim + 1 and values.shape[0] == 1:
            values = values[0]
        return values

    reconstructions = {
        method: load_method_matrix(source / "methods" / method / "reconstruction.npy")
        for method in methods
    }
    predictions = {
        method: load_method_matrix(source / "methods" / method / "prediction.npy")
        for method in methods
    }
    for method in methods:
        if reconstructions[method].shape != ground_truth.shape:
            raise ValueError(f"{method} reconstruction shape does not match ground truth")
        if predictions[method].shape != ground_truth.shape:
            raise ValueError(f"{method} prediction shape does not match ground truth")
    return ground_truth, reconstructions, predictions


def verify_metrics(
    system: str,
    ground_truth: np.ndarray,
    reconstructions: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    expected = load_expected_results(system)
    if set(expected) != set(reconstructions):
        raise ValueError(
            f"Method mismatch for {system}: expected {sorted(expected)}, "
            f"found {sorted(reconstructions)}"
        )
    actual: dict[str, dict[str, float]] = {}
    for method in expected:
        reconstruction_absolute, reconstruction_relative = global_errors(
            ground_truth, reconstructions[method]
        )
        prediction_absolute, prediction_relative = global_errors(ground_truth, predictions[method])
        actual[method] = {
            "Reconstruction absolute error": reconstruction_absolute,
            "Reconstruction relative error": reconstruction_relative,
            "Prediction absolute error": prediction_absolute,
            "Prediction relative error": prediction_relative,
        }
        for metric, value in actual[method].items():
            if not np.isclose(value, expected[method][metric], rtol=6.0e-5, atol=5.0e-8):
                raise ValueError(
                    f"{system}/{method}/{metric}={value:.12e} does not reproduce "
                    f"the manuscript value {expected[method][metric]:.12e}"
                )
    return actual


def draw_figures(
    system: str,
    output: Path,
    ground_truth: np.ndarray,
    reconstructions: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
) -> None:
    results_dir = output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    table = metrics_frame(evaluate_methods(ground_truth, reconstructions, predictions))
    table.to_csv(results_dir / "error_summary.csv", index=False)
    plot_error_curves(
        ground_truth,
        reconstructions,
        predictions,
        output / "figures",
        SYSTEM_TITLES[system],
        log_scale=True,
        metric="absolute_l2",
    )
    plot_error_table(table, output / "figures", SYSTEM_TITLES[system])
    if system == "lattice":
        plot_lattice_phase_trajectories(
            ground_truth, predictions, [141, 302, 330], output / "figures"
        )
    elif system == "tokamak":
        plot_tokamak_trajectories(
            ground_truth,
            {"SpAE": predictions["SpAE"]},
            [153, 166, 188, 217, 334, 423],
            output / "figures",
            0,
            5000,
        )
    else:
        plot_two_stream_triangles(
            ground_truth,
            {"SpAE": predictions["SpAE"]},
            [48, 195, 935, 221, 306, 588],
            [0, 200, 400, 600, 800, 1000],
            output / "figures",
            domain_length=8.0 * np.pi,
        )


def reproduce(system: str, assets: Path, output: Path, verify_only: bool) -> dict[str, Any]:
    source = assets / system
    metadata_path = source / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing artifact metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("system") != system:
        raise ValueError(f"Artifact system mismatch in {metadata_path}")
    verified_files = verify_files(source, metadata)
    methods = list(metadata["methods"])
    ground_truth, reconstructions, predictions = load_matrices(source, methods)
    metrics = verify_metrics(system, ground_truth, reconstructions, predictions)
    destination = output / system
    destination.mkdir(parents=True, exist_ok=True)
    if not verify_only:
        draw_figures(system, destination, ground_truth, reconstructions, predictions)
    report = {
        "status": "PASS",
        "system": system,
        "matrix_shape": list(ground_truth.shape),
        "verified_file_count": len(verified_files),
        "methods": methods,
        "metrics": metrics,
        "figures_generated": not verify_only,
    }
    (destination / "verification_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def main() -> None:
    args = parse_args()
    systems = SYSTEMS if args.system == "all" else (args.system,)
    reports = [reproduce(system, args.assets, args.output, args.verify_only) for system in systems]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
