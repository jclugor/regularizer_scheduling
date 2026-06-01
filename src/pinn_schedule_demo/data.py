"""Data generation for the manufactured 1D heat-equation example."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch


@dataclass(frozen=True)
class HeatProblem:
    kappa: float = 0.1
    x_min: float = 0.0
    x_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0


@dataclass
class HeatDataset:
    data_xt: torch.Tensor
    data_y: torch.Tensor
    ic_xt: torch.Tensor
    ic_y: torch.Tensor
    bc_xt: torch.Tensor
    bc_y: torch.Tensor
    f_xt: torch.Tensor
    eval_xt: torch.Tensor
    eval_u: torch.Tensor
    x_grid: np.ndarray
    t_grid: np.ndarray


def exact_solution_np(x: np.ndarray, t: np.ndarray, kappa: float = 0.1) -> np.ndarray:
    """Manufactured solution u(x,t)=exp(-kappa*pi^2*t) sin(pi*x)."""

    return np.exp(-kappa * math.pi**2 * t) * np.sin(math.pi * x)


def exact_solution_torch(x: torch.Tensor, t: torch.Tensor, kappa: float = 0.1) -> torch.Tensor:
    """Torch version of the exact heat-equation solution."""

    return torch.exp(-kappa * math.pi**2 * t) * torch.sin(math.pi * x)


def build_problem(config: Mapping[str, Any] | None = None) -> HeatProblem:
    config = config or {}
    return HeatProblem(
        kappa=float(config.get("kappa", 0.1)),
        x_min=float(config.get("x_min", 0.0)),
        x_max=float(config.get("x_max", 1.0)),
        t_min=float(config.get("t_min", 0.0)),
        t_max=float(config.get("t_max", 1.0)),
    )


def make_heat_dataset(
    problem: HeatProblem,
    config: Mapping[str, Any] | None = None,
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> HeatDataset:
    """Generate sparse observations, constraint points, and a dense evaluation grid."""

    config = config or {}
    rng = np.random.default_rng(seed)

    n_data = int(config.get("n_data", 48))
    n_ic = int(config.get("n_ic", 32))
    n_bc = int(config.get("n_bc", 32))
    n_f = int(config.get("n_f", 1000))
    noise_std = float(config.get("noise_std", 0.02))
    n_eval_x = int(config.get("n_eval_x", 160))
    n_eval_t = int(config.get("n_eval_t", 160))

    x_data = rng.uniform(problem.x_min, problem.x_max, size=(n_data, 1))
    t_data = rng.uniform(problem.t_min, problem.t_max, size=(n_data, 1))
    y_data = exact_solution_np(x_data, t_data, problem.kappa)
    if noise_std > 0:
        y_data = y_data + rng.normal(0.0, noise_std, size=y_data.shape)

    x_ic = rng.uniform(problem.x_min, problem.x_max, size=(n_ic, 1))
    t_ic = np.full((n_ic, 1), problem.t_min)
    y_ic = exact_solution_np(x_ic, t_ic, problem.kappa)

    t_bc = rng.uniform(problem.t_min, problem.t_max, size=(n_bc, 1))
    x_bc_left = np.full((n_bc, 1), problem.x_min)
    x_bc_right = np.full((n_bc, 1), problem.x_max)
    bc_xt = np.vstack([np.hstack([x_bc_left, t_bc]), np.hstack([x_bc_right, t_bc])])
    y_bc = np.zeros((2 * n_bc, 1), dtype=np.float32)

    x_f = rng.uniform(problem.x_min, problem.x_max, size=(n_f, 1))
    t_f = rng.uniform(problem.t_min, problem.t_max, size=(n_f, 1))

    x_grid = np.linspace(problem.x_min, problem.x_max, n_eval_x)
    t_grid = np.linspace(problem.t_min, problem.t_max, n_eval_t)
    tt, xx = np.meshgrid(t_grid, x_grid, indexing="ij")
    eval_u = exact_solution_np(xx, tt, problem.kappa).reshape(-1, 1)

    return HeatDataset(
        data_xt=_tensor(np.hstack([x_data, t_data]), device),
        data_y=_tensor(y_data, device),
        ic_xt=_tensor(np.hstack([x_ic, t_ic]), device),
        ic_y=_tensor(y_ic, device),
        bc_xt=_tensor(bc_xt, device),
        bc_y=_tensor(y_bc, device),
        f_xt=_tensor(np.hstack([x_f, t_f]), device),
        eval_xt=_tensor(np.column_stack([xx.reshape(-1), tt.reshape(-1)]), device),
        eval_u=_tensor(eval_u, device),
        x_grid=x_grid,
        t_grid=t_grid,
    )


def _tensor(array: np.ndarray, device: str | torch.device) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float32, device=device)
