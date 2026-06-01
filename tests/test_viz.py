from pathlib import Path

from conftest import tiny_training_config
from pinn_schedule_demo.train import run_single_seed
from pinn_schedule_demo.viz import load_histories, load_metrics, make_all_figures


def test_plotting_writes_expected_files(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    figures_dir = tmp_path / "figures"
    first_config = tiny_training_config()
    second_config = tiny_training_config()
    second_config["experiment"] = "tiny_validation_alt"
    run_single_seed(first_config, seed=0, output_root=runs_root)
    run_single_seed(second_config, seed=0, output_root=runs_root)

    config_path = runs_root / "tiny_validation_seed_000" / "config.yaml"
    alt_config_path = runs_root / "tiny_validation_alt_seed_000" / "config.yaml"
    paths = make_all_figures([config_path, alt_config_path], runs_root=runs_root, figures_dir=figures_dir)
    names = {path.name for path in paths}

    assert "composite_loss_schematic.png" in names
    assert "schedule_curves.png" in names
    assert "loss_curves.png" in names
    assert "gradient_contributions.png" in names
    assert "pareto_trajectory.png" in names
    assert "solution_heatmaps.png" in names
    assert "error_heatmaps.png" in names
    assert "summary_table.csv" in names
    assert not load_histories(runs_root).empty
    assert not load_metrics(runs_root).empty
