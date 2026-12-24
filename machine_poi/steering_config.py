"""Steering settings and the errors raised for unusable ones.

Free of model dependencies, so configurations can be built and validated before
anything is loaded.
"""

import math
from dataclasses import dataclass
from typing import List, Literal, Optional


class SteeringError(Exception):
    """Base exception for steering-related errors."""
    pass


class ModelNotLoadedError(SteeringError):
    """Raised when models are not loaded but required."""
    pass


class InvalidLayerError(SteeringError):
    """Raised when an invalid layer index is specified."""
    pass


class InvalidConfigError(SteeringError):
    """Raised when configuration is invalid."""
    pass


@dataclass
class SteeringConfig:
    """Configuration for steering behavior."""

    # Dose as a target relative perturbation: at each steered layer the update
    # norm is this fraction of the layer's median token norm, measured on a
    # calibration set (QuranSteerer.calibrate_dose), times the layer
    # distribution scale. Negative values steer away. Add mode only. Set it to
    # None to use the raw coefficient below instead.
    dose_ratio: Optional[float] = 0.05

    # Raw coefficient, used only when dose_ratio is None. Its effect depends on
    # the model's activation scale, so it does not transfer between models.
    coefficient: float = 0.5

    # Which layers to steer (None = auto-select middle layers)
    target_layers: Optional[List[int]] = None

    # Injection mode: "add", "blend", "replace", "clamp"
    injection_mode: str = "add"  # Use "clamp" for higher coefficients

    # How to distribute steering across layers
    layer_distribution: Literal["uniform", "bell", "focused", "workspace"] = "bell"

    # For "focused" distribution, which relative layer (0-1)
    focus_layer: float = 0.5

    def validate(self) -> None:
        """Validate configuration values."""
        if self.dose_ratio is not None:
            if not math.isfinite(self.dose_ratio) or abs(self.dose_ratio) > 1:
                raise InvalidConfigError(
                    f"Dose ratio must be finite and in [-1, 1], got {self.dose_ratio}"
                )
            if self.injection_mode != "add":
                raise InvalidConfigError(
                    "Dose ratios apply to add mode; set dose_ratio=None and use "
                    f"coefficient for {self.injection_mode!r} mode"
                )

        if not 0.0 <= self.coefficient <= 2.0:
            raise InvalidConfigError(f"Coefficient must be between 0.0 and 2.0, got {self.coefficient}")
        
        if self.injection_mode == "blend" and self.coefficient > 1:
            raise InvalidConfigError("Blend coefficient must be in [0, 1]")

        if self.injection_mode not in ("add", "blend", "replace", "clamp"):
            raise InvalidConfigError(f"Invalid injection mode: {self.injection_mode}")
        
        if self.layer_distribution not in ("uniform", "bell", "focused", "workspace"):
            raise InvalidConfigError(f"Invalid layer distribution: {self.layer_distribution}")
        
        if not 0.0 <= self.focus_layer <= 1.0:
            raise InvalidConfigError(f"Focus layer must be between 0.0 and 1.0, got {self.focus_layer}")
