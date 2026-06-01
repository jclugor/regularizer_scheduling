from __future__ import annotations

from typing import Any


def tiny_training_config() -> dict[str, Any]:
    return {
        "experiment": "tiny_validation",
        "problem": {"name": "heat_1d", "kappa": 0.1, "x_min": 0.0, "x_max": 1.0, "t_min": 0.0, "t_max": 1.0},
        "data": {"n_data": 8, "n_ic": 8, "n_bc": 4, "n_f": 12, "noise_std": 0.0, "n_eval_x": 12, "n_eval_t": 12},
        "model": {"layers": [2, 8, 8, 1], "activation": "tanh"},
        "training": {"optimizer": "adam", "lr": 0.001, "steps": 3, "log_every": 1, "seeds": [0]},
        "weights": {
            "data": 1.0,
            "ic": {"type": "constant", "value": 1.0},
            "bc": {"type": "cosine_ramp", "max_value": 10.0, "start_step": 1, "end_step": 2},
            "pde": {"type": "cosine_ramp", "max_value": 10.0, "start_step": 1, "end_step": 2},
        },
    }
