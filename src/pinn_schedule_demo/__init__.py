"""PINN loss-weight scheduling demo package."""

from pinn_schedule_demo.data import HeatDataset, HeatProblem, exact_solution_np, exact_solution_torch
from pinn_schedule_demo.model import MLP, build_model
from pinn_schedule_demo.schedules import (
    ConstantSchedule,
    CosineRampSchedule,
    LinearRampSchedule,
    SigmoidRampSchedule,
    build_schedule,
)

__all__ = [
    "ConstantSchedule",
    "CosineRampSchedule",
    "HeatDataset",
    "HeatProblem",
    "LinearRampSchedule",
    "MLP",
    "SigmoidRampSchedule",
    "build_model",
    "build_schedule",
    "exact_solution_np",
    "exact_solution_torch",
]
