"""三个系统的轨迹生成入口和数值积分接口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from .base import TrajectoryData
from .lattice import _generate_lattice, lattice_velocity_verlet_step
from .tokamak import _generate_tokamak, tokamak_implicit_midpoint_step, tokamak_rhs
from .two_stream import (
    _generate_two_stream,
    two_stream_base_initial_condition,
    two_stream_velocity_verlet_step,
)

__all__ = [
    "TrajectoryData",
    "generate_dataset",
    "lattice_velocity_verlet_step",
    "tokamak_implicit_midpoint_step",
    "tokamak_rhs",
    "two_stream_base_initial_condition",
    "two_stream_velocity_verlet_step",
]


def generate_dataset(
    config: dict[str, Any], output_dir: Optional[Union[str, Path]] = None
) -> TrajectoryData:
    """生成并检查三组轨迹。双流系统推进 1000 步后连同初值共保存 1001 帧。"""
    system = config["system"]
    if system == "lattice":
        data = _generate_lattice(config, output_dir)
    elif system == "tokamak":
        data = _generate_tokamak(config, output_dir)
    elif system == "two_stream":
        data = _generate_two_stream(config, output_dir)
    else:  # pragma: no cover - guarded by config validation
        raise ValueError(f"Unknown system {system!r}")
    data.assert_no_leakage()
    if output_dir is not None:
        data.save_manifest(output_dir)
    return data
