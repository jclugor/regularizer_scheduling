"""Plotting helpers for experiment artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pinn_schedule_demo.data import build_problem, make_heat_dataset
from pinn_schedule_demo.metrics import predict
from pinn_schedule_demo.model import build_model
from pinn_schedule_demo.schedules import build_schedule
from pinn_schedule_demo.train import load_config


RAW_LOSS_COLUMNS = ["loss_data", "loss_ic", "loss_bc", "loss_pde", "total_loss"]
GRAD_COLUMNS = [
    "weighted_grad_norm_data",
    "weighted_grad_norm_ic",
    "weighted_grad_norm_bc",
    "weighted_grad_norm_pde",
]


def load_histories(runs_root: str | Path = "runs") -> pd.DataFrame:
    files = sorted(Path(runs_root).glob("*_seed_*/history.csv"))
    frames = [pd.read_csv(path) for path in files]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_metrics(runs_root: str | Path = "runs") -> pd.DataFrame:
    rows = []
    for path in sorted(Path(runs_root).glob("*_seed_*/metrics.json")):
        with path.open("r", encoding="utf-8") as handle:
            rows.append(json.load(handle))
    return pd.DataFrame(rows)


def plot_composite_loss_schematic(*, figures_dir: str | Path = "figures") -> Path:
    output_dir = _ensure_dir(figures_dir)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    ax.text(
        0.5,
        0.76,
        r"$\mathcal{J}(\theta;k)=\mathcal{L}_{data}+\lambda_{ic}(k)\mathcal{L}_{ic}"
        r"+\lambda_{bc}(k)\mathcal{L}_{bc}+\lambda_{pde}(k)\mathcal{L}_{pde}$",
        ha="center",
        va="center",
        fontsize=16,
    )
    boxes = [
        (0.18, "data fit", "main signal"),
        (0.42, "IC/BC", "soft constraints"),
        (0.67, "PDE residual", "physics"),
        (0.88, "schedule", r"$\lambda_j(k)$"),
    ]
    for x, title, subtitle in boxes:
        ax.text(
            x,
            0.28,
            f"{title}\n{subtitle}",
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#444444"},
        )
    ax.annotate("", xy=(0.75, 0.28), xytext=(0.82, 0.28), arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.text(0.5, 0.04, "Schedule small or zero early; ramp penalties after representation learning.", ha="center", fontsize=10)
    path = output_dir / "composite_loss_schematic.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_schedule_curves(
    config_paths: Iterable[str | Path],
    *,
    figures_dir: str | Path = "figures",
    steps: int | None = None,
) -> Path:
    output_dir = _ensure_dir(figures_dir)
    configs = [load_config(config_path) for config_path in config_paths]
    max_steps = steps or max(int(config.get("training", {}).get("steps", 4000)) for config in configs)
    xs = np.linspace(0, max_steps - 1, min(max_steps, 600), dtype=int)

    strong_target = max(_schedule_final_value(config.get("weights", {}).get("pde", 0.0), int(max_steps)) for config in configs)
    strong_threshold = 0.1 * strong_target if strong_target > 0 else 0.0
    ramp_start, ramp_end = _schedule_phase_bounds(configs, int(max_steps), strong_threshold)

    fig, ax = plt.subplots(figsize=(9, 5))
    if ramp_start > 0:
        ax.axvspan(0, ramp_start, color="#f2f2f2", alpha=0.9, label="_nolegend_", zorder=0)
    ax.axvspan(ramp_start, ramp_end, color="#e8f4ff", alpha=0.55, label="_nolegend_", zorder=0)
    ax.axvline(ramp_start, color="#777777", lw=1.0, linestyle=":")
    ax.axvline(ramp_end, color="#777777", lw=1.0, linestyle=":")
    ax.text(0.5 * ramp_start, 0.08, "warm-up", ha="center", va="bottom", fontsize=9)
    ax.text(0.5 * (ramp_start + ramp_end), 0.08, "ramp", ha="center", va="bottom", fontsize=9)
    ax.text(0.5 * (ramp_end + max_steps), 0.08, "full target", ha="center", va="bottom", fontsize=9)

    plotted = set()
    for config in configs:
        experiment = str(config.get("experiment", "experiment"))
        schedule_config = config.get("weights", {}).get("pde", {"type": "constant", "value": 0.0})
        final_value = _schedule_final_value(schedule_config, int(max_steps))
        if final_value < strong_threshold:
            continue
        label = _schedule_summary_label(experiment)
        if label in plotted:
            continue
        schedule = build_schedule(schedule_config)
        values = [schedule(int(step)) / final_value if final_value > 0 else 0.0 for step in xs]
        ax.plot(xs, values, lw=2.4, label=label)
        plotted.add(label)

    ax.text(
        0.98,
        0.18,
        "Final strong targets:\nBC = 100\nPDE = 1000",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )
    ax.set_title("Strong-penalty schedule summary")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Fraction of final strong target")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    path = output_dir / "schedule_curves.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_loss_curves(histories: pd.DataFrame, *, figures_dir: str | Path = "figures") -> Path:
    output_dir = _ensure_dir(figures_dir)
    histories = _first_seed_per_experiment(histories)
    fig, axes_flat = _experiment_axes(histories, panel_width=5.6, panel_height=3.8)
    for ax, (experiment, group) in zip(axes_flat, histories.groupby("experiment", sort=True)):
        for column in RAW_LOSS_COLUMNS:
            if column in group:
                ax.plot(group["step"], group[column].clip(lower=1e-12), label=column.replace("loss_", ""))
        ax.set_title(experiment)
        ax.set_yscale("log")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes_flat[histories["experiment"].nunique() :]:
        ax.axis("off")
    path = output_dir / "loss_curves.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_gradient_contributions(histories: pd.DataFrame, *, figures_dir: str | Path = "figures") -> Path:
    output_dir = _ensure_dir(figures_dir)
    histories = _first_seed_per_experiment(histories)
    fig, axes_flat = _experiment_axes(histories, panel_width=5.6, panel_height=3.8)
    for ax, (experiment, group) in zip(axes_flat, histories.groupby("experiment", sort=True)):
        for column in GRAD_COLUMNS:
            if column in group:
                ax.plot(group["step"], group[column].clip(lower=1e-12), label=column.replace("weighted_grad_norm_", ""))
        ax.set_title(experiment)
        ax.set_yscale("log")
        ax.set_xlabel("Step")
        ax.set_ylabel("Weighted gradient norm")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes_flat[histories["experiment"].nunique() :]:
        ax.axis("off")
    path = output_dir / "gradient_contributions.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_pareto_trajectories(histories: pd.DataFrame, *, figures_dir: str | Path = "figures") -> Path:
    output_dir = _ensure_dir(figures_dir)
    histories = _first_seed_per_experiment(histories).sort_values(["experiment", "step"])
    fig, ax = plt.subplots(figsize=(7, 6))
    for index, (experiment, group) in enumerate(histories.groupby("experiment", sort=True)):
        group = group.sort_values("step")
        x = group["loss_data"].clip(lower=1e-12).to_numpy(dtype=float)
        y = group["loss_pde"].clip(lower=1e-12).to_numpy(dtype=float)
        line_color = f"C{index % 10}"
        ax.plot(x, y, color=line_color, lw=1.4, alpha=0.55, label=experiment)
        ax.scatter(x, y, color=line_color, s=16, alpha=0.75, zorder=3)
        ax.scatter(
            [x[0]],
            [y[0]],
            marker="o",
            s=70,
            facecolors="white",
            edgecolors=line_color,
            linewidths=1.7,
            zorder=4,
        )
        ax.scatter(
            [x[-1]],
            [y[-1]],
            marker="X",
            s=90,
            color=line_color,
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
        )
        ax.annotate(
            experiment,
            xy=(x[-1], y[-1]),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=8,
            color=line_color,
        )
        _add_direction_arrows(ax, x, y, color=line_color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Data loss")
    ax.set_ylabel("PDE residual loss")
    ax.set_title("Training trajectories: data loss vs PDE loss\narrows show increasing step; open circle=start, X=end")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    path = output_dir / "pareto_trajectory.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_summary_table(metrics: pd.DataFrame, *, figures_dir: str | Path = "figures") -> tuple[Path, Path]:
    output_dir = _ensure_dir(figures_dir)
    metric_columns = ["relative_l2", "data_rmse", "pde_rmse", "ic_rmse", "bc_rmse"]
    summary = metrics.groupby("experiment")[metric_columns].agg(["mean", "std"])
    csv_path = output_dir / "summary_table.csv"
    summary.to_csv(csv_path)

    means = metrics.groupby("experiment")[metric_columns].mean()
    errors = metrics.groupby("experiment")[metric_columns].std().fillna(0.0)
    fig, ax = plt.subplots(figsize=(11, 5))
    means.plot(kind="bar", yerr=errors, ax=ax, capsize=3)
    ax.set_yscale("log")
    ax.set_ylabel("Metric value")
    seed_counts = metrics.groupby("experiment")["seed"].nunique() if "seed" in metrics else pd.Series(dtype=int)
    title = "Summary metrics (single seed)" if not seed_counts.empty and int(seed_counts.max()) == 1 else "Summary metrics across seeds"
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=3)
    png_path = output_dir / "summary_table.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    return csv_path, png_path


def plot_solution_heatmaps(
    *,
    runs_root: str | Path = "runs",
    figures_dir: str | Path = "figures",
    experiments: tuple[str, ...] = ("data_ic_only", "fixed_low", "fixed_strong", "scheduled_cosine", "scheduled_sigmoid"),
    device: str = "cpu",
) -> Path | None:
    output_dir = _ensure_dir(figures_dir)
    loaded = [_load_run_for_experiment(runs_root, experiment, device=device) for experiment in experiments]
    loaded = [item for item in loaded if item is not None]
    if not loaded:
        return None

    first = loaded[0]
    exact = first["batch"].eval_u.detach().cpu().numpy().reshape(len(first["batch"].t_grid), len(first["batch"].x_grid))
    panels = [("exact", exact)]
    for item in loaded:
        pred = predict(item["model"], item["batch"].eval_xt).detach().cpu().numpy()
        panels.append((item["experiment"], pred.reshape(len(item["batch"].t_grid), len(item["batch"].x_grid))))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 3.8), sharex=True, sharey=True)
    if len(panels) == 1:
        axes = [axes]
    vmin = min(float(np.min(values)) for _, values in panels)
    vmax = max(float(np.max(values)) for _, values in panels)
    image = None
    for ax, (title, values) in zip(axes, panels):
        image = ax.imshow(values, origin="lower", aspect="auto", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax)
        ax.set_title(_display_name(title))
        ax.set_xlabel("x")
        ax.set_ylabel("t")
    fig.suptitle("Prediction heatmaps: learned solution by scenario", y=1.02)
    fig.colorbar(image, ax=axes, shrink=0.82)
    path = output_dir / "solution_heatmaps.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_error_heatmaps(
    *,
    runs_root: str | Path = "runs",
    figures_dir: str | Path = "figures",
    experiments: tuple[str, ...] = ("data_ic_only", "fixed_low", "fixed_strong", "scheduled_cosine", "scheduled_sigmoid"),
    device: str = "cpu",
) -> Path | None:
    output_dir = _ensure_dir(figures_dir)
    loaded = [_load_run_for_experiment(runs_root, experiment, device=device) for experiment in experiments]
    loaded = [item for item in loaded if item is not None]
    if not loaded:
        return None

    panels = []
    for item in loaded:
        pred = predict(item["model"], item["batch"].eval_xt)
        error = torch.abs(pred - item["batch"].eval_u).detach().cpu().numpy()
        panels.append((item["experiment"], error.reshape(len(item["batch"].t_grid), len(item["batch"].x_grid))))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 3.8), sharex=True, sharey=True)
    if len(panels) == 1:
        axes = [axes]
    vmax = max(float(np.max(values)) for _, values in panels)
    image = None
    for ax, (title, values) in zip(axes, panels):
        image = ax.imshow(values, origin="lower", aspect="auto", extent=[0, 1, 0, 1], vmin=0.0, vmax=vmax)
        ax.set_title(_display_name(title))
        ax.set_xlabel("x")
        ax.set_ylabel("t")
    fig.suptitle("Absolute error heatmaps: deviation from the exact solution", y=1.02)
    fig.colorbar(image, ax=axes, shrink=0.82)
    path = output_dir / "error_heatmaps.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def make_all_figures(
    config_paths: Iterable[str | Path],
    *,
    runs_root: str | Path = "runs",
    figures_dir: str | Path = "figures",
    device: str = "cpu",
) -> list[Path]:
    config_paths = list(config_paths)
    experiments = _experiments_from_config_paths(config_paths)
    paths: list[Path] = [
        plot_composite_loss_schematic(figures_dir=figures_dir),
        plot_schedule_curves(config_paths, figures_dir=figures_dir),
    ]
    histories = load_histories(runs_root)
    if not histories.empty:
        paths.append(plot_loss_curves(histories, figures_dir=figures_dir))
        paths.append(plot_gradient_contributions(histories, figures_dir=figures_dir))
        paths.append(plot_pareto_trajectories(histories, figures_dir=figures_dir))
    metrics = load_metrics(runs_root)
    if not metrics.empty:
        paths.extend(plot_summary_table(metrics, figures_dir=figures_dir))
    for maybe_path in (
        plot_solution_heatmaps(runs_root=runs_root, figures_dir=figures_dir, experiments=experiments, device=device),
        plot_error_heatmaps(runs_root=runs_root, figures_dir=figures_dir, experiments=experiments, device=device),
    ):
        if maybe_path is not None:
            paths.append(maybe_path)
    return paths


def _ensure_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _experiment_axes(
    histories: pd.DataFrame,
    *,
    panel_width: float,
    panel_height: float,
) -> tuple[plt.Figure, np.ndarray]:
    n_experiments = max(int(histories["experiment"].nunique()), 1)
    ncols = min(3, n_experiments)
    nrows = int(np.ceil(n_experiments / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_width * ncols, panel_height * nrows), sharex=False)
    return fig, np.atleast_1d(axes).ravel()


def _experiments_from_config_paths(config_paths: Iterable[str | Path]) -> tuple[str, ...]:
    experiments: list[str] = []
    for config_path in config_paths:
        config = load_config(config_path)
        experiment = str(config.get("experiment", Path(config_path).stem))
        if experiment not in experiments:
            experiments.append(experiment)
    return tuple(experiments)


def _schedule_final_value(schedule_config: object, max_steps: int) -> float:
    if isinstance(schedule_config, (float, int)):
        return float(schedule_config)
    if isinstance(schedule_config, dict):
        if "max_value" in schedule_config:
            return float(schedule_config["max_value"])
        if "value" in schedule_config:
            return float(schedule_config["value"])
    return float(build_schedule(schedule_config)(max_steps))


def _schedule_phase_bounds(configs: list[dict], max_steps: int, strong_threshold: float) -> tuple[int, int]:
    starts: list[int] = []
    ends: list[int] = []
    for config in configs:
        schedule_config = config.get("weights", {}).get("pde", {"type": "constant", "value": 0.0})
        if _schedule_final_value(schedule_config, max_steps) < strong_threshold:
            continue
        if isinstance(schedule_config, dict) and "start_step" in schedule_config and "end_step" in schedule_config:
            starts.append(int(schedule_config["start_step"]))
            ends.append(int(schedule_config["end_step"]))
    if starts and ends:
        return min(starts), max(ends)
    return int(0.1 * max_steps), int(0.55 * max_steps)


def _schedule_summary_label(experiment: str) -> str:
    labels = {
        "fixed_strong": "fixed strong: 100% from step 0",
        "scheduled_cosine": "cosine schedule",
        "scheduled_sigmoid": "sigmoid schedule",
    }
    return labels.get(experiment, _display_name(experiment))


def _display_name(name: str) -> str:
    if name == "exact":
        return "Exact solution"
    return name.replace("_", " ").title()


def _add_direction_arrows(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, color: str) -> None:
    if len(x) < 2:
        return
    arrow_count = min(5, len(x) - 1)
    indices = np.unique(np.linspace(0, len(x) - 2, arrow_count, dtype=int))
    for index in indices:
        if x[index] == x[index + 1] and y[index] == y[index + 1]:
            continue
        ax.annotate(
            "",
            xy=(x[index + 1], y[index + 1]),
            xytext=(x[index], y[index]),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2, "alpha": 0.9, "mutation_scale": 11},
            zorder=6,
        )


def _first_seed_per_experiment(histories: pd.DataFrame) -> pd.DataFrame:
    if histories.empty:
        return histories
    first_seeds = histories.groupby("experiment")["seed"].min().reset_index()
    return histories.merge(first_seeds, on=["experiment", "seed"])


def _load_run_for_experiment(runs_root: str | Path, experiment: str, *, device: str = "cpu") -> dict | None:
    candidates = sorted(Path(runs_root).glob(f"{experiment}_seed_*/"))
    if not candidates:
        return None
    run_dir = candidates[0]
    config = load_config(run_dir / "config.yaml")
    seed = int(config.get("seed", 0))
    problem = build_problem(config.get("problem", {}))
    batch = make_heat_dataset(problem, config.get("data", {}), seed=seed, device=device)
    model = build_model(config.get("model", {})).to(device)
    state = torch.load(run_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return {"experiment": experiment, "batch": batch, "model": model}
