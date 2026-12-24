"""Compute-device selection shared by the model wrappers."""

from typing import Optional

import torch


def resolve_device(device: Optional[str] = None) -> str:
    """Return the requested device, or the best available one: cuda, mps, cpu."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
