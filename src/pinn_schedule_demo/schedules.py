"""Loss-weight schedules used by the PINN demo."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


class Schedule:
    """Minimal callable protocol for scalar coefficient schedules."""

    def __call__(self, step: int) -> float:
        raise NotImplementedError


@dataclass(frozen=True)
class ConstantSchedule(Schedule):
    value: float

    def __call__(self, step: int) -> float:
        return float(self.value)


@dataclass(frozen=True)
class LinearRampSchedule(Schedule):
    max_value: float
    start_step: int
    end_step: int

    def __post_init__(self) -> None:
        _validate_ramp(self.start_step, self.end_step)

    def __call__(self, step: int) -> float:
        if step < self.start_step:
            return 0.0
        if step >= self.end_step:
            return float(self.max_value)
        progress = (step - self.start_step) / (self.end_step - self.start_step)
        return float(self.max_value * progress)


@dataclass(frozen=True)
class CosineRampSchedule(Schedule):
    max_value: float
    start_step: int
    end_step: int

    def __post_init__(self) -> None:
        _validate_ramp(self.start_step, self.end_step)

    def __call__(self, step: int) -> float:
        if step < self.start_step:
            return 0.0
        if step >= self.end_step:
            return float(self.max_value)
        progress = (step - self.start_step) / (self.end_step - self.start_step)
        return float(self.max_value * 0.5 * (1.0 - math.cos(math.pi * progress)))


@dataclass(frozen=True)
class SigmoidRampSchedule(Schedule):
    max_value: float
    midpoint: float
    tau: float

    def __post_init__(self) -> None:
        if self.tau <= 0:
            raise ValueError("tau must be positive")

    def __call__(self, step: int) -> float:
        exponent = -(step - self.midpoint) / self.tau
        if exponent > 60:
            return 0.0
        if exponent < -60:
            return float(self.max_value)
        return float(self.max_value / (1.0 + math.exp(exponent)))


def build_schedule(config: Mapping[str, Any] | float | int) -> Schedule:
    """Build a schedule from a YAML-friendly configuration."""

    if isinstance(config, (float, int)):
        return ConstantSchedule(float(config))

    schedule_type = str(config.get("type", "constant")).lower()
    if schedule_type == "constant":
        value = config.get("value", config.get("max_value", 0.0))
        return ConstantSchedule(float(value))
    if schedule_type in {"linear", "linear_ramp"}:
        return LinearRampSchedule(
            max_value=float(config["max_value"]),
            start_step=int(config["start_step"]),
            end_step=int(config["end_step"]),
        )
    if schedule_type in {"cosine", "cosine_ramp"}:
        return CosineRampSchedule(
            max_value=float(config["max_value"]),
            start_step=int(config["start_step"]),
            end_step=int(config["end_step"]),
        )
    if schedule_type in {"sigmoid", "sigmoid_ramp"}:
        if "midpoint" in config:
            midpoint = float(config["midpoint"])
        else:
            midpoint = 0.5 * (float(config["start_step"]) + float(config["end_step"]))
        if "tau" in config:
            tau = float(config["tau"])
        else:
            tau = max((float(config["end_step"]) - float(config["start_step"])) / 8.0, 1.0)
        return SigmoidRampSchedule(max_value=float(config["max_value"]), midpoint=midpoint, tau=tau)

    raise ValueError(f"Unknown schedule type: {schedule_type}")


def _validate_ramp(start_step: int, end_step: int) -> None:
    if start_step < 0:
        raise ValueError("start_step must be non-negative")
    if end_step <= start_step:
        raise ValueError("end_step must be greater than start_step")
