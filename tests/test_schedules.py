import math

import pytest

from pinn_schedule_demo.schedules import (
    ConstantSchedule,
    CosineRampSchedule,
    LinearRampSchedule,
    SigmoidRampSchedule,
    build_schedule,
)


def test_constant_schedule() -> None:
    schedule = ConstantSchedule(3.5)
    assert schedule(0) == 3.5
    assert schedule(100) == 3.5


def test_linear_ramp_schedule() -> None:
    schedule = LinearRampSchedule(max_value=10.0, start_step=2, end_step=6)
    assert schedule(1) == 0.0
    assert schedule(2) == 0.0
    assert schedule(4) == pytest.approx(5.0)
    assert schedule(6) == 10.0


def test_cosine_ramp_schedule() -> None:
    schedule = CosineRampSchedule(max_value=10.0, start_step=0, end_step=10)
    assert schedule(0) == pytest.approx(0.0)
    assert schedule(5) == pytest.approx(5.0)
    assert schedule(10) == pytest.approx(10.0)


def test_sigmoid_ramp_schedule() -> None:
    schedule = SigmoidRampSchedule(max_value=10.0, midpoint=5.0, tau=1.0)
    assert schedule(5) == pytest.approx(5.0)
    assert schedule(-100) == pytest.approx(0.0)
    assert schedule(100) == pytest.approx(10.0)


def test_build_schedule_from_config() -> None:
    schedule = build_schedule({"type": "cosine_ramp", "max_value": 2.0, "start_step": 1, "end_step": 3})
    assert schedule(2) == pytest.approx(1.0)


def test_ramp_validation() -> None:
    with pytest.raises(ValueError):
        LinearRampSchedule(max_value=1.0, start_step=2, end_step=2)
