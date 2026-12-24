"""Which layers to steer, and how strongly relative to one another."""

import math
from typing import List

import numpy as np


def select_workspace_layers(num_layers: int) -> List[int]:
    """
    Select likely workspace-like intervention layers.

    Workspace-inspired steering emphasizes intermediate layers where model-native
    representations are expected to be more reusable for downstream computation,
    while avoiding very early parsing layers and late token-output layers.
    """
    if num_layers <= 0:
        return []
    start = math.floor(num_layers * 0.40)
    end = math.ceil(num_layers * 0.70)
    return list(range(max(0, start), min(num_layers, max(start + 1, end))))


def select_target_layers(
    num_layers: int,
    distribution: str,
    focus_layer: float = 0.5,
) -> List[int]:
    """Select default target layers for a steering distribution."""
    if num_layers <= 0:
        return []
    if distribution == "focused":
        center = int(round(focus_layer * (num_layers - 1)))
        return list(range(max(0, center - 2), min(num_layers, center + 3)))
    if distribution == "bell":
        start = num_layers // 3
        end = 2 * num_layers // 3
        return list(range(start, max(start + 1, end)))
    if distribution == "workspace":
        return select_workspace_layers(num_layers)
    return list(range(num_layers))


def layer_distribution_scale(layer_idx: int, num_layers: int, distribution: str) -> float:
    """Return the layer-specific steering scale for a distribution mode."""
    if num_layers <= 0:
        return 1.0
    if distribution == "bell":
        center = num_layers / 2
        return float(np.exp(-0.5 * ((layer_idx - center) / (num_layers / 4)) ** 2))
    if distribution == "workspace":
        center = num_layers * 0.55
        width = max(num_layers * 0.15, 1.0)
        return float(np.exp(-0.5 * ((layer_idx - center) / width) ** 2))
    return 1.0
