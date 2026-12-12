from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class AccumConfig:
    """Hyperparameters for rule-locked micro-batch gradient accumulation."""

    dim: int = 6
    ridge_alpha: float = 0.05
    learning_rate: float = 0.15
    max_grad_norm: float = 4.0
    accum_steps: int = 4


@dataclass(frozen=True)
class CalibrationWeights:
    """Linear crystallinity calibration weights with Ridge regularization."""

    rule_version: str
    intercept: float
    coefficients: tuple[float, ...]
    ridge_alpha: float
    step_count: int
    moments_digest: str

    def predict(self, norm_features: Sequence[float]) -> float:
        total = self.intercept
        for coef, val in zip(self.coefficients, norm_features):
            total += coef * val
        return total

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "intercept": self.intercept,
            "coefficients": list(self.coefficients),
            "ridge_alpha": self.ridge_alpha,
            "step_count": self.step_count,
            "moments_digest": self.moments_digest,
        }


@dataclass(frozen=True)
class GradientAccumState:
    """Rule-version-locked micro-batch gradient accumulator buffer."""

    rule_version: str
    pending_steps: int
    pending_weight_dec: str
    grad_intercept_dec: str
    grad_coeffs_dec: tuple[str, ...]
    version_reset_count: int
    last_clipped_norm: float

    def has_pending(self) -> bool:
        return self.pending_steps > 0

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "pending_steps": self.pending_steps,
            "pending_weight_dec": self.pending_weight_dec,
            "version_reset_count": self.version_reset_count,
            "last_clipped_norm": self.last_clipped_norm,
        }


@dataclass(frozen=True)
class AccumStepReceipt:
    """Outcome of feeding one micro-batch into the gradient accumulator."""

    rule_version: str
    version_reset_triggered: bool
    previous_rule_version: str | None
    applied_update: bool
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    was_clipped: bool
    weights: CalibrationWeights
    state: GradientAccumState

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "version_reset_triggered": self.version_reset_triggered,
            "previous_rule_version": self.previous_rule_version,
            "applied_update": self.applied_update,
            "grad_norm_before_clip": self.grad_norm_before_clip,
            "grad_norm_after_clip": self.grad_norm_after_clip,
            "was_clipped": self.was_clipped,
            "weights": self.weights.to_dict(),
            "state": self.state.to_dict(),
        }
