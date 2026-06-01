from pathlib import Path

import pandas as pd

from conftest import tiny_training_config
from pinn_schedule_demo.train import run_single_seed


def test_training_writes_artifacts(tmp_path: Path) -> None:
    result = run_single_seed(tiny_training_config(), seed=0, output_root=tmp_path)
    run_dir = Path(result["run_dir"])
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "model.pt").exists()
    history = pd.read_csv(run_dir / "history.csv")
    assert {"loss_data", "loss_pde", "weighted_grad_norm_pde"}.issubset(history.columns)
