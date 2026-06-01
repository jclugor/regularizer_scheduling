"""Training and artifact-writing utilities."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import yaml

from pinn_schedule_demo.data import build_problem, make_heat_dataset
from pinn_schedule_demo.losses import compute_losses, gradient_contributions, total_weighted_loss
from pinn_schedule_demo.metrics import compute_metrics
from pinn_schedule_demo.model import build_model
from pinn_schedule_demo.schedules import Schedule, build_schedule


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_weight_schedules(config: Mapping[str, Any]) -> dict[str, Schedule]:
    weights = config.get("weights", {})
    return {
        "data": build_schedule(weights.get("data", 1.0)),
        "ic": build_schedule(weights.get("ic", {"type": "constant", "value": 1.0})),
        "bc": build_schedule(weights.get("bc", {"type": "constant", "value": 1.0})),
        "pde": build_schedule(weights.get("pde", {"type": "constant", "value": 1.0})),
    }


def weights_at_step(schedules: Mapping[str, Schedule], step: int) -> dict[str, float]:
    return {name: float(schedule(step)) for name, schedule in schedules.items()}


def run_single_seed(
    config: Mapping[str, Any],
    *,
    seed: int,
    output_root: str | Path = "runs",
    device: str | None = None,
) -> dict[str, Any]:
    """Train one experiment/seed and write config, history, metrics, and model files."""

    run_config = deepcopy(dict(config))
    experiment = str(run_config.get("experiment", run_config.get("name", "experiment")))
    device_name = _resolve_device(device or run_config.get("device", "cpu"))
    set_seed(seed)

    problem = build_problem(run_config.get("problem", {}))
    batch = make_heat_dataset(problem, run_config.get("data", {}), seed=seed, device=device_name)
    model = build_model(run_config.get("model", {})).to(device_name)

    training = run_config.get("training", {})
    steps = int(training.get("steps", 4000))
    log_every = max(int(training.get("log_every", 50)), 1)
    lr = float(training.get("lr", 1e-3))
    optimizer_name = str(training.get("optimizer", "adam")).lower()
    if optimizer_name != "adam":
        raise ValueError("Only Adam is supported in v1")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedules = build_weight_schedules(run_config)

    run_dir = Path(output_root) / f"{experiment}_seed_{seed:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config["seed"] = seed
    save_config(run_config, run_dir / "config.yaml")

    rows: list[dict[str, float | int | str]] = []
    model.train()
    for step in range(steps):
        weights = weights_at_step(schedules, step)
        losses = compute_losses(model, batch, problem.kappa)
        total = total_weighted_loss(losses, weights)

        should_log = step % log_every == 0 or step == steps - 1
        diagnostics: dict[str, float] = {}
        if should_log:
            diagnostics = gradient_contributions(losses, weights, model)

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()

        if should_log:
            row: dict[str, float | int | str] = {
                "experiment": experiment,
                "seed": seed,
                "step": step,
                "total_loss": float(total.detach().cpu()),
            }
            for name, value in losses.items():
                row[f"loss_{name}"] = float(value.detach().cpu())
                row[f"weight_{name}"] = float(weights[name])
            row.update(diagnostics)
            rows.append(row)

    history = pd.DataFrame(rows)
    history.to_csv(run_dir / "history.csv", index=False)

    metrics = compute_metrics(model, batch, problem.kappa)
    metrics.update({"experiment": experiment, "seed": seed, "steps": steps})
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    torch.save(model.state_dict(), run_dir / "model.pt")

    return {"run_dir": str(run_dir), "metrics": metrics, "history": history}


def run_experiment(
    config_path: str | Path,
    *,
    output_root: str | Path = "runs",
    device: str | None = None,
) -> pd.DataFrame:
    """Run all seeds for one YAML experiment config."""

    config = load_config(config_path)
    seeds = config.get("training", {}).get("seeds", [0])
    results = [
        run_single_seed(config, seed=int(seed), output_root=output_root, device=device)["metrics"]
        for seed in seeds
    ]
    return pd.DataFrame(results)


def run_many(
    config_paths: list[str | Path],
    *,
    output_root: str | Path = "runs",
    device: str | None = None,
) -> pd.DataFrame:
    frames = [run_experiment(path, output_root=output_root, device=device) for path in config_paths]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _resolve_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device
