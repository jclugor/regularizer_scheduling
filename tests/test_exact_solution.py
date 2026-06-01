import math

import numpy as np
import torch

from pinn_schedule_demo.data import exact_solution_np, exact_solution_torch


def test_exact_solution_matches_initial_condition() -> None:
    x = np.linspace(0.0, 1.0, 7).reshape(-1, 1)
    t = np.zeros_like(x)
    np.testing.assert_allclose(exact_solution_np(x, t), np.sin(math.pi * x), atol=1e-12)


def test_exact_solution_matches_boundary_conditions() -> None:
    t = np.linspace(0.0, 1.0, 7).reshape(-1, 1)
    left = np.zeros_like(t)
    right = np.ones_like(t)
    np.testing.assert_allclose(exact_solution_np(left, t), 0.0, atol=1e-12)
    np.testing.assert_allclose(exact_solution_np(right, t), 0.0, atol=1e-12)


def test_torch_solution_shape() -> None:
    x = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
    t = torch.zeros_like(x)
    y = exact_solution_torch(x, t)
    assert y.shape == x.shape
