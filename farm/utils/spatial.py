"""Spatial utility functions for AgentFarm.

This module provides mathematical and spatial computation utilities including
bilinear interpolation, distance calculations, and other spatial operations.
"""

import math
from typing import Tuple, Union

import numpy as np
import torch


def observation_resource_query_radius(observation_radius: int, use_bilinear: bool) -> float:
    """Return a Euclidean radius that covers the square observation window.

    The RESOURCES crop is Chebyshev radius ``observation_radius`` around the
    agent's discretized cell, while the spatial query is centered on the
    continuous agent position. A resource can sit anywhere inside a window
    cell, and the agent can sit anywhere inside its own cell, so the farthest
    in-window sample is almost ``R+1`` cells away on each axis. Bilinear
    deposits can also take mass from one cell beyond the window edge.
    """
    extent = observation_radius + 1
    if use_bilinear:
        extent += 1
    return math.hypot(extent, extent)


def bilinear_distribute_value(
    position: Tuple[float, float],
    value: float,
    grid: Union[torch.Tensor, np.ndarray],
    grid_size: Tuple[int, int],
    clamp: bool = True,
) -> None:
    """
    Distribute a value across grid cells using bilinear interpolation.

    This preserves continuous position information by distributing values
    across the four nearest grid cells based on the fractional position components.

    ``grid`` is mutated in place via 2D indexed addition, which is supported
    identically by ``torch.Tensor`` and ``numpy.ndarray``. Keep this function
    restricted to that shared subset of operations so both backends stay valid;
    the perception hot path relies on the NumPy form.

    Args:
        position: (x, y) continuous coordinates
        value: Value to distribute
        grid: Target grid (torch tensor or NumPy array) of shape (H, W)
        grid_size: (width, height) of the grid
        clamp: If True, fold out-of-bounds samples onto the nearest edge cell.
            If False, drop any bilinear contribution that lands outside the grid.
    """
    x, y = position
    width, height = grid_size

    # Get the four nearest grid cells
    x_floor = int(math.floor(x))
    y_floor = int(math.floor(y))

    # Calculate fractional parts before any clamping
    x_frac = x - x_floor
    y_frac = y - y_floor

    if clamp:
        # Ensure we don't go out of bounds
        x_floor = max(0, min(x_floor, width - 1))
        y_floor = max(0, min(y_floor, height - 1))

        # Calculate ceil positions after clamping floor
        x_ceil = min(x_floor + 1, width - 1)
        y_ceil = min(y_floor + 1, height - 1)

        # Bilinear interpolation weights
        w00 = (1 - x_frac) * (1 - y_frac)  # bottom-left
        w01 = (1 - x_frac) * y_frac  # top-left
        w10 = x_frac * (1 - y_frac)  # bottom-right
        w11 = x_frac * y_frac  # top-right

        # Distribute the value
        grid[y_floor, x_floor] += value * w00
        grid[y_ceil, x_floor] += value * w01
        grid[y_floor, x_ceil] += value * w10
        grid[y_ceil, x_ceil] += value * w11
        return

    x_ceil = x_floor + 1
    y_ceil = y_floor + 1
    weights = (
        (y_floor, x_floor, (1 - x_frac) * (1 - y_frac)),
        (y_ceil, x_floor, (1 - x_frac) * y_frac),
        (y_floor, x_ceil, x_frac * (1 - y_frac)),
        (y_ceil, x_ceil, x_frac * y_frac),
    )
    for yy, xx, weight in weights:
        if 0 <= yy < height and 0 <= xx < width and weight != 0.0:
            grid[yy, xx] += value * weight
