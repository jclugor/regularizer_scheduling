"""Evaluation metrics for the heat-equation PINN."""

from __future__ import annotations

import math

import torch
from torch import nn

from pinn_schedule_demo.data import HeatDataset
from pinn_schedule_demo.losses import heat_residual


@torch.no_grad()
def predict(model: nn.Module, xt: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(xt)


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(pred - target)
    denominator = torch.linalg.vector_norm(target).clamp_min(1e-12)
    return float((numerator / denominator).detach().cpu())


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).detach().cpu())


def compute_metrics(model: nn.Module, batch: HeatDataset, kappa: float) -> dict[str, float]:
    """Compute final dense-grid, data, IC, BC, and PDE metrics."""

    was_training = model.training
    model.eval()
    with torch.no_grad():
        eval_pred = model(batch.eval_xt)
        data_pred = model(batch.data_xt)
        ic_pred = model(batch.ic_xt)
        bc_pred = model(batch.bc_xt)
    residual = heat_residual(model, batch.f_xt, kappa)
    metrics = {
        "relative_l2": relative_l2(eval_pred, batch.eval_u),
        "data_rmse": rmse(data_pred, batch.data_y),
        "ic_rmse": rmse(ic_pred, batch.ic_y),
        "bc_rmse": rmse(bc_pred, batch.bc_y),
        "pde_rmse": math.sqrt(float(torch.mean(residual.detach() ** 2).cpu())),
    }
    model.train(was_training)
    return metrics
