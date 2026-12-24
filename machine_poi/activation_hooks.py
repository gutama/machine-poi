"""Forward hooks that steer, measure or capture a decoder layer's output."""

import math
from contextlib import contextmanager
from typing import Callable, Iterable, Optional, Tuple, Union

import torch
import torch.nn as nn

from .workspace_diagnostics import SteeringStats


@contextmanager
def forward_hooks(hooks: Iterable[Tuple[nn.Module, Callable]]):
    """Register (module, hook) pairs for the block and always remove them."""
    handles = []
    try:
        for module, hook in hooks:
            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


class ActivationHook:
    """Hook that steers a layer's output and keeps running statistics.

    ``stats`` accumulates per-token steering statistics while the hook is
    enabled. ``capture=True`` additionally keeps a copy of the latest
    hidden states in ``captured_activation`` (off by default: it clones the
    full tensor on every forward pass).
    """

    def __init__(
        self,
        layer_idx: int,
        steering_vector: Optional[torch.Tensor] = None,
        coefficient: float = 1.0,
        injection_mode: str = "add",  # "add", "replace", "blend", "clamp"
        capture: bool = False,
        rotor_artifact=None,
        rotor_max_angle: float = 0.0,
    ):
        if injection_mode not in {"add", "blend", "replace", "clamp", "rotor"}:
            raise ValueError("Unknown injection mode")
        if not math.isfinite(coefficient):
            raise ValueError("Steering coefficient must be finite")
        if injection_mode == "blend" and not 0 <= coefficient <= 1:
            raise ValueError("Blend coefficient must be in [0, 1]")
        if steering_vector is not None:
            if steering_vector.ndim != 1 or not torch.isfinite(steering_vector).all():
                raise ValueError("Steering vector must be a finite 1D tensor")
        self.rotor_artifact = None
        self.rotor_max_angle = rotor_max_angle
        if injection_mode == "rotor":
            from .rotor import RotorArtifact, RotorStats
            if not isinstance(rotor_artifact, RotorArtifact):
                raise ValueError("Rotor hook requires a validated frozen artifact")
            if steering_vector is not None or coefficient != 1.0:
                raise ValueError("Rotor angles are separate from additive vectors/coefficients")
            if not math.isfinite(rotor_max_angle) or not 0 <= rotor_max_angle <= math.pi:
                raise ValueError("Invalid rotor angle")
            self.rotor_artifact = rotor_artifact.copy()
            self.rotor_stats = RotorStats()
        self.layer_idx = layer_idx
        self.steering_vector = steering_vector
        self.coefficient = coefficient
        self.injection_mode = injection_mode
        self.capture = capture
        self.captured_activation = None
        self.stats = SteeringStats()
        self.enabled = True

    def __call__(
        self,
        module: nn.Module,
        input: Tuple[torch.Tensor, ...],
        output: Union[torch.Tensor, Tuple],
    ) -> Union[torch.Tensor, Tuple]:
        """Forward hook that captures and modifies activations."""
        # Handle tuple outputs (common in HuggingFace models)
        if isinstance(output, tuple):
            hidden_states = output[0]
            rest = output[1:]
        else:
            hidden_states = output
            rest = None

        if self.capture:
            self.captured_activation = hidden_states.detach().clone()

        if self.enabled and self.rotor_artifact is not None:
            from .rotor import rotate_hidden
            modified, diagnostics = rotate_hidden(hidden_states, self.rotor_artifact, self.rotor_max_angle)
            self.rotor_stats.update(diagnostics)
            return (modified,) + rest if rest is not None else modified
        if not self.enabled or self.steering_vector is None:
            return output

        if hidden_states.shape[-1] != self.steering_vector.shape[0]:
            raise ValueError("Steering vector does not match hidden dimension")
        modified = self._steer(hidden_states)
        self.stats.update(hidden_states, self.steering_vector, self.coefficient,
                          self.injection_mode, modified=modified)
        # Return in same format as input
        if rest is not None:
            return (modified,) + rest
        return modified

    def _steer(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the steering vector to every token, [batch, seq_len, hidden_dim]."""
        steering = self.steering_vector.to(hidden_states.device, hidden_states.dtype)
        if self.injection_mode == "add":
            return hidden_states + steering * self.coefficient
        if self.injection_mode == "replace":
            return steering.unsqueeze(0).unsqueeze(0).expand_as(hidden_states)
        if self.injection_mode == "blend":
            alpha = self.coefficient
            return (1 - alpha) * hidden_states + alpha * steering.unsqueeze(0).unsqueeze(0).expand_as(hidden_states)
        if self.injection_mode == "clamp":
            # Remove each token's projection on the direction, then add back a
            # controlled amount: more stable than addition when steering is strong.
            v = steering / (steering.norm() + 1e-8)
            projection = torch.einsum("bsh,h->bs", hidden_states, v).unsqueeze(-1) * v
            return hidden_states - projection + (self.coefficient * v)
        return hidden_states

    def set_steering_vector(self, vector: torch.Tensor, coefficient: float = 1.0):
        """Update the steering vector."""
        validated = ActivationHook(self.layer_idx, vector, coefficient, self.injection_mode)
        self.steering_vector = validated.steering_vector
        self.coefficient = validated.coefficient

    def disable(self):
        """Disable steering (passthrough)."""
        self.enabled = False

    def enable(self):
        """Enable steering."""
        self.enabled = True
