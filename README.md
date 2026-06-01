# PINN loss-weight scheduling demo

This repository demonstrates why fixed high weights on regularization or physics-informed loss terms can hurt neural-network training, and how a simple schedule can improve optimization.

The example is a 1D heat-equation PINN with four loss components:

- sparse data-fitting loss;
- initial-condition loss;
- boundary-condition loss;
- PDE residual loss.

The main comparison is:

1. sparse data plus initial-condition training;
2. moderate fixed physics weights;
3. strong fixed physics and boundary weights;
4. warm-up plus cosine ramp to the same strong weights;
5. warm-up plus sigmoid ramp as a sensitivity check.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Quick Validation

```bash
pytest tests
```

## Run The Fast Experiments

The defaults use one seed per method and 4,000 Adam steps so the full comparison stays quick while iterating.

```bash
pinn-demo run \
  configs/heat_data_ic_only.yaml \
  configs/heat_fixed_low.yaml \
  configs/heat_fixed_strong.yaml \
  configs/heat_scheduled.yaml \
  configs/heat_scheduled_sigmoid.yaml
```

## Generate Figures

```bash
pinn-demo plot \
  configs/heat_data_ic_only.yaml \
  configs/heat_fixed_low.yaml \
  configs/heat_fixed_strong.yaml \
  configs/heat_scheduled.yaml \
  configs/heat_scheduled_sigmoid.yaml
```

The figures and summary metrics are written to `figures/`. Per-seed run artifacts are written to `runs/<experiment>_seed_<seed>/`.

## Notebook And Report

Open the narrative notebook:

```bash
jupyter lab notebooks/01_scheduled_pinn_loss_weights.ipynb
```

Read the partner-facing report in `docs/report.md`.

## Main Takeaway

Strong fixed coefficients can make the optimizer prioritize constraint satisfaction before the network has learned the main data structure. The scheduling comparison uses the same final strong coefficients, but introduces them gradually so the model can first learn the solution shape.
