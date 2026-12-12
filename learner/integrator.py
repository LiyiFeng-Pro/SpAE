"""潜空间动力学的隐式中点法与两级四阶 Gauss-Legendre 法。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch


def symplectic_step(
    vector_field: Callable[..., torch.Tensor],
    states: torch.Tensor,
    dt: float,
    method: str,
    fixed_point_iterations: int,
    create_graph: bool,
) -> torch.Tensor:
    """固定迭代次数求解隐式方程。训练时通过计算图将梯度传回 HNN。"""
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a positive finite number")
    if fixed_point_iterations < 1:
        raise ValueError("fixed_point_iterations must be positive")
    if method == "implicit_midpoint":
        next_state = states + float(dt) * vector_field(states, create_graph=create_graph)
        for _ in range(int(fixed_point_iterations)):
            midpoint = 0.5 * (states + next_state)
            next_state = states + float(dt) * vector_field(midpoint, create_graph=create_graph)
        return next_state
    if method != "gauss_legendre_2":
        raise ValueError("method must be 'implicit_midpoint' or 'gauss_legendre_2'")

    # 两个阶段共用同一轮的旧斜率。算完两个阶段的位置后再更新斜率。
    root_three = float(np.sqrt(3.0))
    a11 = a22 = 0.25
    a12 = 0.25 - root_three / 6.0
    a21 = 0.25 + root_three / 6.0
    field = vector_field(states, create_graph=create_graph)
    first, second = field, field
    for _ in range(int(fixed_point_iterations)):
        stage_one = states + float(dt) * (a11 * first + a12 * second)
        stage_two = states + float(dt) * (a21 * first + a22 * second)
        first = vector_field(stage_one, create_graph=create_graph)
        second = vector_field(stage_two, create_graph=create_graph)
    return states + 0.5 * float(dt) * (first + second)
