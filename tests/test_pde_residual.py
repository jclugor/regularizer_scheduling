import torch

from pinn_schedule_demo.data import exact_solution_torch
from pinn_schedule_demo.losses import heat_residual


class ExactHeatModel(torch.nn.Module):
    def __init__(self, kappa: float = 0.1) -> None:
        super().__init__()
        self.kappa = kappa

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return exact_solution_torch(xt[:, 0:1], xt[:, 1:2], self.kappa)


def test_exact_solution_has_near_zero_pde_residual() -> None:
    x = torch.linspace(0.1, 0.9, 5).reshape(-1, 1)
    t = torch.linspace(0.1, 0.9, 5).reshape(-1, 1)
    xt = torch.cat([x, t], dim=1)
    residual = heat_residual(ExactHeatModel(), xt, kappa=0.1)
    assert float(torch.max(torch.abs(residual)).detach()) < 1e-5
