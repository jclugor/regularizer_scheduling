"""PINN losses and gradient diagnostics."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from pinn_schedule_demo.data import HeatDataset


def gradients(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return dy/dx with graph retention for higher derivatives."""

    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def heat_residual(model: nn.Module, xt_f: torch.Tensor, kappa: float) -> torch.Tensor:
    """Compute u_t - kappa u_xx at collocation points."""

    xt_f = xt_f.clone().detach().requires_grad_(True)
    u = model(xt_f)
    grad_u = gradients(u, xt_f)
    u_x = grad_u[:, 0:1]
    u_t = grad_u[:, 1:2]
    grad_u_x = gradients(u_x, xt_f)
    u_xx = grad_u_x[:, 0:1]
    return u_t - kappa * u_xx


def compute_losses(model: nn.Module, batch: HeatDataset, kappa: float) -> dict[str, torch.Tensor]:
    """Compute raw unweighted PINN loss components."""

    data_pred = model(batch.data_xt)
    ic_pred = model(batch.ic_xt)
    bc_pred = model(batch.bc_xt)
    residual = heat_residual(model, batch.f_xt, kappa)
    return {
        "data": torch.mean((data_pred - batch.data_y) ** 2),
        "ic": torch.mean((ic_pred - batch.ic_y) ** 2),
        "bc": torch.mean((bc_pred - batch.bc_y) ** 2),
        "pde": torch.mean(residual**2),
    }


def total_weighted_loss(
    losses: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
) -> torch.Tensor:
    total = losses["data"] * float(weights.get("data", 1.0))
    total = total + losses["ic"] * float(weights.get("ic", 1.0))
    total = total + losses["bc"] * float(weights.get("bc", 1.0))
    total = total + losses["pde"] * float(weights.get("pde", 1.0))
    return total


def grad_norm(loss: torch.Tensor, model: nn.Module) -> float:
    """L2 norm of parameter gradients for one scalar loss."""

    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().pow(2).sum().cpu())
    return total**0.5


def gradient_contributions(
    losses: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    model: nn.Module,
) -> dict[str, float]:
    """Return raw and weighted gradient norms for each component."""

    diagnostics: dict[str, float] = {}
    for name in ("data", "ic", "bc", "pde"):
        raw_norm = grad_norm(losses[name], model)
        weight = float(weights.get(name, 1.0))
        diagnostics[f"grad_norm_{name}"] = raw_norm
        diagnostics[f"weighted_grad_norm_{name}"] = weight * raw_norm
    return diagnostics
