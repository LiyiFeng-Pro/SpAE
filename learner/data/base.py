"""三个系统共用的轨迹划分、快照写入和数据集元信息。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np

from ..common import atomic_json_dump


@dataclass
class TrajectoryData:
    """按动量在前、位置在后的顺序保存训练集、验证集和盲测轨迹。"""

    train: np.ndarray
    validation: np.ndarray
    target: np.ndarray
    metadata: dict[str, Any]

    @property
    def frames(self) -> int:
        return int(self.target.shape[0])

    @property
    def state_dimension(self) -> int:
        return int(self.target.shape[1])

    def assert_no_leakage(self) -> None:
        """检查三组轨迹是否具有相同的帧数和状态维数且互不共享存储空间。"""
        if self.train.ndim != 3 or self.validation.ndim != 3 or self.target.ndim != 2:
            raise ValueError(
                "expected train/validation=[trajectories, frames, state] and target=[frames, state]"
            )
        if (
            self.train.shape[1:] != self.target.shape
            or self.validation.shape[1:] != self.target.shape
        ):
            raise ValueError("all splits must have identical [frames, state] dimensions")
        if self.train.shape[0] < 1 or self.validation.shape[0] < 1:
            raise ValueError(
                "train and validation splits must both contain at least one trajectory"
            )
        if (
            np.shares_memory(self.train, self.validation)
            or np.shares_memory(self.train, self.target)
            or np.shares_memory(self.validation, self.target)
        ):
            raise ValueError("train, validation, and blind target arrays must use disjoint storage")

    def save_manifest(self, destination: Union[str, Path]) -> None:
        """记录各组轨迹的形状及盲测数据的使用限制。"""
        payload = dict(self.metadata)
        payload["shapes"] = {
            "train": list(self.train.shape),
            "validation": list(self.validation.shape),
            "target": list(self.target.shape),
        }
        payload["no_leakage"] = {
            "blind_target_used_for_reducer_fit": False,
            "blind_target_used_for_normalizer_fit": False,
            "blind_target_used_for_hnn_training": False,
            "blind_target_used_for_checkpoint_selection": False,
        }
        atomic_json_dump(payload, Path(destination) / "data_manifest.json")


class _HistoryWriter:
    """逐帧将各组轨迹写入内存或 .npy 内存映射文件。"""

    def __init__(
        self,
        split_counts: tuple[int, int, int],
        frames: int,
        state_dimension: int,
        output_dir: Optional[Union[str, Path]],
        dtype: np.dtype,
    ) -> None:
        self.train_count, self.validation_count, self.target_count = split_counts
        shapes = (
            (self.train_count, frames, state_dimension),
            (self.validation_count, frames, state_dimension),
            (self.target_count, frames, state_dimension),
        )
        if output_dir is None:
            self.train, self.validation, self.target = (
                np.empty(shape, dtype=dtype) for shape in shapes
            )
        else:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            self.train = np.lib.format.open_memmap(
                destination / "train.npy", mode="w+", dtype=dtype, shape=shapes[0]
            )
            self.validation = np.lib.format.open_memmap(
                destination / "validation.npy", mode="w+", dtype=dtype, shape=shapes[1]
            )
            self.target = np.lib.format.open_memmap(
                destination / "target.npy", mode="w+", dtype=dtype, shape=shapes[2]
            )

    def write(self, snapshot: int, state: np.ndarray) -> None:
        first = self.train_count
        second = first + self.validation_count
        self.train[:, snapshot] = state[:first]
        self.validation[:, snapshot] = state[first:second]
        self.target[:, snapshot] = state[second:]

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for array in (self.train, self.validation, self.target):
            if isinstance(array, np.memmap):
                array.flush()
        return self.train, self.validation, self.target


def _split_counts(data: dict[str, Any]) -> Tuple[int, int, int]:
    return (
        int(data["train_trajectories"]),
        int(data["validation_trajectories"]),
        int(data["target_trajectories"]),
    )


def _base_metadata(
    config: dict[str, Any], stored_frames: int, integration_advances: int, state_order: str
) -> dict[str, Any]:
    data = config["data"]
    return {
        "system": config["system"],
        "experiment_name": config["name"],
        "seed": int(config["seed"]),
        "state_order": state_order,
        "stored_frames": int(stored_frames),
        "integration_advances": int(integration_advances),
        "time_step": float(data["dt"]),
        "train_trajectories": int(data["train_trajectories"]),
        "validation_trajectories": int(data["validation_trajectories"]),
        "blind_target_trajectories": int(data["target_trajectories"]),
        "epsilon": float(data["epsilon"]),
    }
