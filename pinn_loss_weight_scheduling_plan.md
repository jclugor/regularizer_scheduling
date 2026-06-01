# Project plan: illustrating scheduled regularization / loss-weight schedules in PINNs

**Goal.** Build a small, reproducible repository that demonstrates why fixed loss-component weights can be harmful during neural-network training, and how scheduling those weights can improve optimization. The project will use a physics-informed neural network (PINN) example, because PINNs naturally combine a main data-fitting objective with soft physics, boundary, and initial-condition constraints.

The repository should produce a single notebook-driven experiment plus a polished explanatory report. The narrative should be understandable to applied ML partners while still being mathematically grounded enough for people thinking in terms of constrained optimization, Lagrange multipliers, and penalty methods.

---

## 1. Core message to communicate

A neural network is often trained with a composite objective

\[
\mathcal{J}(\theta;k)
= \mathcal{L}_{\text{main}}(\theta)
+ \sum_{j=1}^{m} \lambda_j(k)\,\mathcal{R}_j(\theta),
\]

where:

- \(\theta\) are the trainable parameters.
- \(\mathcal{L}_{\text{main}}\) is the loss we ultimately care about first, such as fitting sensor data.
- \(\mathcal{R}_j\) are regularizers or soft constraints, such as PDE residuals, boundary-condition errors, or smoothness penalties.
- \(\lambda_j(k)\) are coefficients at training step or epoch \(k\).

The central idea is that **a large fixed \(\lambda_j\) can dominate the gradient early in training**, so the optimizer mostly follows the regularizer instead of learning a useful representation for the main task. A schedule avoids this by starting some coefficients at zero or small values and gradually increasing them:

\[
\lambda_j(k)
= \lambda_{j,\max}\,s_j(k),
\qquad s_j(k)\in[0,1].
\]

This is easy to explain visually: early training is a **representation-learning / data-fitting phase**; later training is a **constraint-enforcement / physics-consistency phase**.

---

## 2. Research grounding

### 2.1 PINNs as composite losses

Raissi, Perdikaris, and Karniadakis introduced PINNs as neural networks trained to solve supervised learning tasks while respecting physical laws expressed as PDEs. In the usual PINN formulation, the network output is penalized at collocation points when it violates the PDE, and boundary/initial data are penalized with additional loss terms. This makes PINNs a clean setting for demonstrating loss weighting because the objective naturally has several competing components.

A useful generic PINN loss is

\[
\mathcal{J}_{\text{PINN}}(\theta)
= \lambda_{\text{data}}\mathcal{L}_{\text{data}}
+ \lambda_{\text{ic}}\mathcal{L}_{\text{ic}}
+ \lambda_{\text{bc}}\mathcal{L}_{\text{bc}}
+ \lambda_{\text{pde}}\mathcal{L}_{\text{pde}}.
\]

For this project, keep \(\lambda_{\text{data}}=1\) and schedule the other coefficients, especially \(\lambda_{\text{pde}}\).

### 2.2 Why fixed weights can fail

The optimization issue is not merely that the scalar losses have different numerical magnitudes. The optimizer sees gradients:

\[
\nabla_\theta \mathcal{J}
= \nabla_\theta \mathcal{L}_{\text{main}}
+ \sum_j \lambda_j\nabla_\theta\mathcal{R}_j.
\]

Even if \(\mathcal{R}_j\) is numerically small, its weighted gradient can dominate. This gives a concrete diagnostic:

\[
G_j(k) = \lambda_j(k)\left\|\nabla_\theta \mathcal{R}_j(\theta_k)\right\|_2.
\]

The report should show plots of these effective gradient contributions. The audience should see that a high fixed \(\lambda_{\text{pde}}\) can produce a large \(G_{\text{pde}}\), causing data-fitting gradients to be ignored.

The PINN literature repeatedly observes this problem under different names: gradient pathologies, numerical stiffness, multi-objective imbalance, loss-landscape ill-conditioning, or competing loss terms. The project should not claim that scheduling is the only solution; it should position scheduling as a simple, interpretable member of a broader family of loss-balancing methods.

### 2.3 Optimization interpretation: constraints, penalties, and Lagrangians

The mathematically grounded view is:

\[
\min_\theta \; \mathcal{L}_{\text{data}}(\theta)
\quad\text{subject to}\quad
c_j(\theta)=0,\; j=1,\dots,m,
\]

where \(c_j(\theta)\) might represent PDE residuals, initial-condition residuals, boundary residuals, or other known physical restrictions.

The classical Lagrangian is

\[
\mathscr{L}(\theta,\mu)
= \mathcal{L}_{\text{data}}(\theta)
+ \sum_{j=1}^{m}\mu_j c_j(\theta).
\]

PINN training usually uses squared soft penalties rather than the exact classical Lagrangian:

\[
\Phi(\theta;\rho)
= \mathcal{L}_{\text{data}}(\theta)
+ \frac{1}{2}\sum_{j=1}^{m}\rho_j\left\|c_j(\theta)\right\|_2^2.
\]

So, in this repo, describe the PINN coefficients \(\lambda_j\) as **penalty coefficients**, not exactly Lagrange multipliers. They are related to constrained optimization because they control the trade-off between objective minimization and constraint satisfaction. A scheduled coefficient

\[
\rho_j(k)\uparrow \rho_{j,\max}
\]

can be interpreted as a continuation or homotopy strategy: solve an easier, weakly constrained problem first, then gradually transform it into a strongly constrained problem.

Important nuance for the report:

> In a strict constrained-optimization method, Lagrange multipliers are variables updated according to constraint violations. In many PINN implementations, the weights are user-chosen penalty coefficients. Scheduling them is therefore not “solving the KKT system,” but it is a practical penalty-continuation strategy inspired by constrained optimization.

---

## 3. Recommended artifact format

Use **Quarto Markdown** for the final explanatory document:

```text
docs/report.qmd      # source document with math, code snippets, figures, citations
docs/report.html     # rendered interactive/static HTML report
```

Why Quarto is the best fit:

- It supports LaTeX math naturally.
- It can include executable or non-executable code blocks.
- It can embed notebook-generated figures.
- It can render to HTML for easy sharing with partners.
- It can also render to PDF later if needed.

If the team wants to avoid Quarto, use plain Markdown:

```text
docs/report.md
```

and export the notebook itself to HTML:

```bash
jupyter nbconvert --to html notebooks/01_scheduled_pinn_loss_weights.ipynb
```

---

## 4. Proposed repository structure

```text
pinn-loss-weight-scheduling/
├── README.md
├── pyproject.toml
├── requirements.txt
├── environment.yml                 # optional conda environment
├── notebooks/
│   └── 01_scheduled_pinn_loss_weights.ipynb
├── src/
│   └── pinn_schedule_demo/
│       ├── __init__.py
│       ├── data.py                 # exact solution, sensors, collocation points
│       ├── model.py                # MLP / PINN definition
│       ├── losses.py               # data, IC, BC, PDE residual losses
│       ├── schedules.py            # constant, linear, cosine, sigmoid schedules
│       ├── train.py                # training loop and logging
│       ├── metrics.py              # relative L2, RMSE, constraint errors
│       └── viz.py                  # plotting utilities
├── configs/
│   ├── heat_data_only.yaml
│   ├── heat_fixed_low.yaml
│   ├── heat_fixed_high.yaml
│   └── heat_scheduled.yaml
├── figures/
│   ├── schedule_curves.png
│   ├── loss_curves.png
│   ├── gradient_contributions.png
│   ├── solution_heatmaps.png
│   ├── error_heatmaps.png
│   └── summary_table.csv
├── docs/
│   ├── report.qmd
│   ├── report.html
│   └── references.bib
└── tests/
    ├── test_schedules.py
    ├── test_exact_solution.py
    └── test_pde_residual.py
```

The notebook should be the main user-facing experiment. The `src/` package keeps the code readable and reusable, while the notebook tells the story.

---

## 5. Physics example: 1D heat/diffusion PINN

Use a manufactured-solution version of the 1D heat equation because it is easy to verify and quick to run:

\[
\frac{\partial u}{\partial t} - \kappa\frac{\partial^2u}{\partial x^2}=0,
\qquad x\in[0,1],\; t\in[0,1].
\]

Boundary conditions:

\[
u(0,t)=0,\qquad u(1,t)=0.
\]

Initial condition:

\[
u(x,0)=\sin(\pi x).
\]

Exact solution:

\[
u^*(x,t)=e^{-\kappa\pi^2t}\sin(\pi x).
\]

Use \(\kappa=0.1\) by default.

### Why this example is suitable

- It has an exact solution, so the repo can produce objective error metrics.
- It uses a real PDE constraint but avoids expensive simulations.
- The zero function satisfies the PDE and boundary conditions, which creates a useful failure case: if the PDE and boundary losses are overweighted too early, the model can move toward a low-physics-residual but low-amplitude solution that underfits the actual data or initial condition.
- It runs quickly on CPU, so partners can reproduce the experiment without specialized hardware.

### Data configuration to make the scheduling effect visible

Use sparse, slightly noisy interior observations:

\[
y_i = u^*(x_i,t_i) + \epsilon_i,\qquad \epsilon_i\sim\mathcal{N}(0,\sigma^2).
\]

Recommended default:

```text
n_data = 64 or 128 sparse interior observations
n_ic = 64 initial-condition points
n_bc = 64 boundary points per boundary
n_f = 2,000 collocation points for PDE residual
noise_std = 0.01 to 0.03
kappa = 0.1
network = MLP([2, 64, 64, 64, 1], activation=tanh)
optimizer = Adam, optional L-BFGS polishing phase
```

Suggested deliberately imbalanced baseline:

```text
fixed_high:
  lambda_data = 1
  lambda_ic   = 1
  lambda_bc   = 1e3
  lambda_pde  = 1e4
```

Scheduled version:

```text
scheduled:
  lambda_data = 1
  lambda_ic   = 1
  lambda_bc   = warmup_then_cosine_ramp(0 -> 1e3)
  lambda_pde  = warmup_then_cosine_ramp(0 -> 1e4)
```

The fixed-high setting is intentionally extreme. Its role is educational: it should show what happens when one component of a composite objective is allowed to dominate too early.

---

## 6. Loss definitions for the notebook

Let the neural network be \(u_\theta(x,t)\).

Data loss:

\[
\mathcal{L}_{\text{data}}(\theta)
= \frac{1}{N_d}\sum_{i=1}^{N_d}
\left|u_\theta(x_i,t_i)-y_i\right|^2.
\]

Initial-condition loss:

\[
\mathcal{L}_{\text{ic}}(\theta)
= \frac{1}{N_{ic}}\sum_{i=1}^{N_{ic}}
\left|u_\theta(x_i,0)-\sin(\pi x_i)\right|^2.
\]

Boundary-condition loss:

\[
\mathcal{L}_{\text{bc}}(\theta)
= \frac{1}{N_{bc}}\sum_{i=1}^{N_{bc}}
\left(
|u_\theta(0,t_i)|^2 + |u_\theta(1,t_i)|^2
\right).
\]

PDE residual:

\[
r_\theta(x,t)
= \frac{\partial u_\theta}{\partial t}(x,t)
-\kappa\frac{\partial^2u_\theta}{\partial x^2}(x,t).
\]

PDE residual loss:

\[
\mathcal{L}_{\text{pde}}(\theta)
= \frac{1}{N_f}\sum_{i=1}^{N_f}|r_\theta(x_i,t_i)|^2.
\]

Composite loss:

\[
\mathcal{J}(\theta;k)
= \mathcal{L}_{\text{data}}
+ \lambda_{ic}(k)\mathcal{L}_{\text{ic}}
+ \lambda_{bc}(k)\mathcal{L}_{\text{bc}}
+ \lambda_{pde}(k)\mathcal{L}_{\text{pde}}.
\]

---

## 7. Scheduling strategies to implement

Implement the schedule API as a small callable class:

```python
class Schedule:
    def __call__(self, step: int) -> float:
        ...
```

### 7.1 Constant schedule

\[
\lambda(k)=\lambda_{\max}.
\]

Used for fixed baselines.

### 7.2 Warm-up plus linear ramp

\[
\lambda(k)=
\begin{cases}
0, & k < k_0,\\
\lambda_{\max}\frac{k-k_0}{k_1-k_0}, & k_0\le k < k_1,\\
\lambda_{\max}, & k\ge k_1.
\end{cases}
\]

### 7.3 Warm-up plus cosine ramp

\[
\lambda(k)=
\begin{cases}
0, & k < k_0,\\
\lambda_{\max}\cdot\frac{1-\cos\left(\pi\frac{k-k_0}{k_1-k_0}\right)}{2}, & k_0\le k < k_1,\\
\lambda_{\max}, & k\ge k_1.
\end{cases}
\]

This is the recommended default because it avoids sudden jumps in gradient scale.

### 7.4 Sigmoid ramp

\[
\lambda(k)=\lambda_{\max}
\left(1+\exp\left[-\frac{k-k_{mid}}{\tau}\right]\right)^{-1}.
\]

This is useful for an even smoother transition.

### 7.5 Optional adaptive baseline

Add one optional adaptive method only after the scheduled-vs-fixed story is clear. Good choices:

- gradient-statistics-based learning-rate/loss annealing;
- GradNorm-style balancing;
- SoftAdapt;
- ReLoBRaLo;
- trainable self-adaptive PINN weights.

Do not make adaptive weighting the main story, because it can distract from the simple concept of coefficient schedules.

---

## 8. Experiments to run

Run every experiment for at least 3 seeds, preferably 5 seeds, to avoid relying on a lucky initialization.

| Experiment | Purpose | Coefficients |
|---|---|---|
| `data_only` | Shows what happens without physics regularization | \(\lambda_{pde}=0\), optional \(\lambda_{bc}=0\) |
| `fixed_low` | Shows weak physics constraint | \(\lambda_{pde}=1\), \(\lambda_{bc}=1\) |
| `fixed_high` | Shows dominance/failure from high fixed penalties | \(\lambda_{pde}=10^4\), \(\lambda_{bc}=10^3\) |
| `scheduled_cosine` | Main proposed method | start at 0, ramp to fixed-high targets |
| `scheduled_sigmoid` | Smooth-ramp sensitivity check | sigmoid to same targets |
| `adaptive_optional` | Optional comparison with literature | gradient/adaptive weighting method |

Suggested training budget:

```text
Adam steps: 10,000 to 20,000
warmup end k0: 2,000
ramp end k1: 8,000
learning rate: 1e-3 initially, optional decay to 1e-4
batching: full batch for simplicity, mini-batch optional
```

Expected qualitative results:

| Method | Expected behavior |
|---|---|
| Data only | Good fit near sensors, poorer extrapolation, high PDE residual |
| Fixed low | Better physical consistency, still may not fully satisfy PDE |
| Fixed high | Low PDE/BC residual but poor data fit or under-amplitude solution |
| Scheduled | First learns amplitude/shape from data, then reduces PDE/BC errors |

---

## 9. Metrics to report

Compute metrics on a dense grid, for example \(200\times200\) points.

Relative \(L^2\) error:

\[
\text{rel-}L^2
= \frac{\|u_\theta-u^*\|_2}{\|u^*\|_2}.
\]

Data RMSE:

\[
\text{RMSE}_{data}
= \sqrt{\frac{1}{N_d}\sum_i |u_\theta(x_i,t_i)-y_i|^2}.
\]

Mean PDE residual:

\[
\text{PDE-RMSE}
= \sqrt{\frac{1}{N_f}\sum_i |r_\theta(x_i,t_i)|^2}.
\]

Boundary and initial condition errors:

\[
\text{BC-RMSE},\qquad \text{IC-RMSE}.
\]

Effective gradient contribution per component:

\[
G_j(k)=\lambda_j(k)\left\|\nabla_\theta\mathcal{L}_j(\theta_k)\right\|_2.
\]

Also save:

- final loss components;
- final weights;
- wall-clock time;
- best validation step;
- seed-level results.

---

## 10. Figures to generate

The notebook should generate these figures in `figures/`.

### Figure 1: Composite loss schematic

A simple conceptual figure:

```text
main objective + weighted regularizers/constraints
L_data + lambda_ic L_ic + lambda_bc L_bc + lambda_pde L_pde
```

Use arrows to show that \(\lambda_j(k)\) changes during training.

### Figure 2: Schedule curves

Plot \(\lambda_{bc}(k)\) and \(\lambda_{pde}(k)\) for constant, linear, cosine, and sigmoid schedules.

### Figure 3: Loss curves

Plot raw components separately:

- \(\mathcal{L}_{data}\)
- \(\mathcal{L}_{ic}\)
- \(\mathcal{L}_{bc}\)
- \(\mathcal{L}_{pde}\)
- total weighted loss

Use log scale for losses.

### Figure 4: Effective gradient contributions

Plot \(G_{data}\), \(G_{ic}\), \(G_{bc}\), and \(G_{pde}\). This figure is the best direct evidence for “one component dominates training.”

### Figure 5: Exact solution vs predictions

Create heatmaps for:

- exact solution \(u^*(x,t)\);
- data-only prediction;
- fixed-high prediction;
- scheduled prediction.

### Figure 6: Error heatmaps

Plot \(|u_\theta-u^*|\) for fixed-high and scheduled. This should make it visually clear where the schedule helps.

### Figure 7: Pareto-style training trajectory

Plot \(\mathcal{L}_{data}\) vs \(\mathcal{L}_{pde}\) over training steps. The fixed-high run should move quickly toward low PDE loss, possibly at the cost of data loss. The scheduled run should first reduce data loss, then move toward low PDE loss.

### Figure 8: Summary table or bar chart

Show mean ± standard deviation over seeds for:

- relative \(L^2\) error;
- data RMSE;
- PDE RMSE;
- IC RMSE;
- BC RMSE.

---

## 11. Notebook storyboard

`notebooks/01_scheduled_pinn_loss_weights.ipynb` should follow this structure.

### 0. Title and takeaway

Start with one paragraph:

> We demonstrate that fixed high weights on PINN regularizers can suppress the main learning signal early in training. A simple warm-up/ramp schedule lets the network first learn the data shape and then gradually enforce the physics constraints.

### 1. Problem setup

Introduce the heat equation, domain, exact solution, and sensor data.

### 2. Composite loss intuition

Show the general loss formula and explain the role of coefficients.

### 3. Constrained optimization view

Briefly connect the PINN loss to penalty methods and Lagrangian thinking.

### 4. Build the dataset

Generate:

- interior sparse data;
- initial-condition points;
- boundary-condition points;
- PDE collocation points;
- dense evaluation grid.

### 5. Define the MLP/PINN

Use a small `tanh` MLP:

```python
class MLP(nn.Module):
    def __init__(self, layers):
        super().__init__()
        modules = []
        for in_dim, out_dim in zip(layers[:-2], layers[1:-1]):
            modules += [nn.Linear(in_dim, out_dim), nn.Tanh()]
        modules += [nn.Linear(layers[-2], layers[-1])]
        self.net = nn.Sequential(*modules)

    def forward(self, xt):
        return self.net(xt)
```

### 6. Define residuals using autograd

Compute \(u_t\) and \(u_{xx}\) with automatic differentiation.

### 7. Define schedules

Implement constant, linear, cosine, and sigmoid schedules.

### 8. Training loop

The loop should log raw losses, weighted losses, coefficients, metrics, and gradient contributions.

Pseudo-code:

```python
for step in range(num_steps):
    weights = {
        "ic": schedule_ic(step),
        "bc": schedule_bc(step),
        "pde": schedule_pde(step),
    }

    losses = compute_losses(model, batch)
    total = (
        losses["data"]
        + weights["ic"] * losses["ic"]
        + weights["bc"] * losses["bc"]
        + weights["pde"] * losses["pde"]
    )

    optimizer.zero_grad()
    total.backward()
    optimizer.step()

    if step % log_every == 0:
        log_losses_weights_metrics_and_gradients(...)
```

### 9. Run baselines

Run `data_only`, `fixed_low`, `fixed_high`, and `scheduled_cosine`.

### 10. Plot results

Generate all figures and save them to `figures/`.

### 11. Interpretation

Interpret results in plain language:

- What happened with fixed-high weighting?
- Did the PDE loss look good while data fit stayed poor?
- Did scheduling reduce data loss before enforcing physics?
- Did the gradient contribution plot support the explanation?

### 12. Limitations

State clearly:

- A schedule is not universally better.
- If the data term is noisy or misleading, delaying physics too long can overfit noise.
- If physics constraints are essential from the beginning, a hard-constraint architecture may be preferable.
- Schedules introduce extra hyperparameters: warm-up length, ramp length, and target weight.
- PINN optimization is nonconvex, so multiple seeds are required.

---

## 12. Implementation details

### 12.1 Recommended environment

Use Python with PyTorch:

```text
python >= 3.10
pytorch
numpy
scipy
matplotlib
pandas
jupyter
notebook or jupyterlab
pyyaml
tqdm
```

Optional:

```text
plotly          # interactive figures
seaborn         # only if the team wants it; matplotlib is enough
quarto          # report rendering
black, ruff     # formatting/linting
pytest          # basic tests
```

### 12.2 Reproducibility

Set random seeds for:

- Python `random`;
- NumPy;
- PyTorch CPU;
- PyTorch CUDA, if used.

Save every run as:

```text
runs/
└── heat_scheduled_seed_000/
    ├── config.yaml
    ├── history.csv
    ├── metrics.json
    └── model.pt
```

### 12.3 Configuration pattern

Each experiment config should define:

```yaml
problem:
  name: heat_1d
  kappa: 0.1
  x_min: 0.0
  x_max: 1.0
  t_min: 0.0
  t_max: 1.0

data:
  n_data: 128
  n_ic: 64
  n_bc: 64
  n_f: 2000
  noise_std: 0.02

model:
  layers: [2, 64, 64, 64, 1]
  activation: tanh

training:
  optimizer: adam
  lr: 0.001
  steps: 15000
  log_every: 100
  seeds: [0, 1, 2, 3, 4]

weights:
  data: 1.0
  ic:
    type: constant
    value: 1.0
  bc:
    type: cosine_ramp
    max_value: 1000.0
    start_step: 2000
    end_step: 8000
  pde:
    type: cosine_ramp
    max_value: 10000.0
    start_step: 2000
    end_step: 8000
```

---

## 13. Suggested minimal code design

### `schedules.py`

```python
from dataclasses import dataclass
import math

@dataclass
class ConstantSchedule:
    value: float

    def __call__(self, step: int) -> float:
        return float(self.value)

@dataclass
class CosineRampSchedule:
    max_value: float
    start_step: int
    end_step: int

    def __call__(self, step: int) -> float:
        if step < self.start_step:
            return 0.0
        if step >= self.end_step:
            return float(self.max_value)
        progress = (step - self.start_step) / (self.end_step - self.start_step)
        return float(self.max_value * 0.5 * (1.0 - math.cos(math.pi * progress)))
```

### `losses.py`

```python
import torch


def gradients(y, x):
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def heat_residual(model, xt_f, kappa):
    xt_f = xt_f.clone().detach().requires_grad_(True)
    u = model(xt_f)
    grad_u = gradients(u, xt_f)
    u_x = grad_u[:, 0:1]
    u_t = grad_u[:, 1:2]
    grad_u_x = gradients(u_x, xt_f)
    u_xx = grad_u_x[:, 0:1]
    return u_t - kappa * u_xx
```

### Gradient contribution logging

```python
def grad_norm(loss, model):
    grads = torch.autograd.grad(
        loss,
        [p for p in model.parameters() if p.requires_grad],
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    total = 0.0
    for g in grads:
        if g is not None:
            total += g.detach().pow(2).sum().item()
    return total ** 0.5
```

Log both raw \(\|\nabla\mathcal{L}_j\|\) and weighted \(\lambda_j\|\nabla\mathcal{L}_j\|\).

---

## 14. Report outline

`docs/report.qmd` should contain:

```markdown
# Scheduled regularization in PINNs

## 1. Motivation
Explain the problem with fixed loss weights.

## 2. Composite objectives in deep learning
Show the general loss formula.

## 3. PINNs as a natural example
Introduce data, IC, BC, and PDE losses.

## 4. Optimization perspective
Constrained problem -> Lagrangian -> quadratic penalty -> scheduled penalty continuation.

## 5. Experiment design
Describe the 1D heat equation and why it creates a useful failure mode.

## 6. Methods compared
Data only, fixed low, fixed high, scheduled.

## 7. Results
Show figures and metrics.

## 8. Practical recommendations
When to schedule, how to choose ramp length, what to monitor.

## 9. Limitations
Discuss nonconvexity, sensitivity, and when adaptive or hard-constraint methods may be better.

## 10. References
Include PINN, adaptive weighting, gradient pathology, and constrained optimization sources.
```

---

## 15. Practical recommendations to include in the report

### 15.1 Normalize before scheduling

Schedules work better when the losses are roughly comparable or when the target weights are chosen with gradient norms in mind. Track both raw losses and gradient norms.

### 15.2 Ramp the effective gradient, not only the scalar coefficient

A small coefficient can still dominate if the raw gradient is huge. The most informative quantity is

\[
\lambda_j(k)\left\|\nabla_\theta\mathcal{L}_j\right\|.
\]

### 15.3 Use warm-up for representation learning

A useful starting point:

```text
first 10%–20% of steps: physics coefficient near zero
next 30%–50% of steps: smooth ramp
last 30%–60% of steps: full target weight
```

### 15.4 Do not over-delay physics

If the warm-up is too long, the model may overfit noisy data and later struggle to become physically consistent.

### 15.5 Prefer smooth ramps over abrupt jumps

Abrupt changes in \(\lambda\) can shock the optimizer. Cosine and sigmoid ramps are usually easier to explain and safer to try first.

### 15.6 Compare to adaptive weighting, but keep the main demo simple

Adaptive schemes are valuable, but a scheduled coefficient is easier to communicate as a first demonstration.

---

## 16. Milestone plan

### Milestone 1: Minimal working PINN

Deliverables:

- exact solution generator;
- MLP model;
- data, IC, BC, PDE losses;
- training loop;
- relative \(L^2\) metric.

Acceptance check:

- a low/moderate fixed-weight PINN can approximate the heat equation with visible accuracy.

### Milestone 2: Schedules and baselines

Deliverables:

- constant, linear, cosine, sigmoid schedules;
- `data_only`, `fixed_low`, `fixed_high`, and `scheduled_cosine` configs;
- saved training histories.

Acceptance check:

- `fixed_high` and `scheduled_cosine` show different training dynamics.

### Milestone 3: Diagnostics

Deliverables:

- gradient contribution logging;
- loss curves;
- schedule curves;
- solution/error heatmaps;
- summary metrics over seeds.

Acceptance check:

- the gradient contribution plot explains why fixed-high behaves poorly.

### Milestone 4: Report

Deliverables:

- `docs/report.qmd`;
- rendered `docs/report.html`;
- final figures embedded;
- reference list.

Acceptance check:

- a partner can understand the motivation, math, experiment, and takeaway without reading the notebook code line by line.

### Milestone 5: Cleanup and reproducibility

Deliverables:

- `README.md` with setup and run instructions;
- `requirements.txt` or `environment.yml`;
- tests for schedules and exact solution;
- deterministic seeds;
- saved outputs.

Acceptance check:

- a fresh clone can reproduce the main figures with one command or one notebook run.

---

## 17. README draft

```markdown
# PINN loss-weight scheduling demo

This repository demonstrates why fixed high weights on regularization or physics-informed loss terms can hurt training, and how a simple schedule can improve optimization.

We use a 1D heat-equation PINN with four loss components:

- sparse data-fitting loss;
- initial-condition loss;
- boundary-condition loss;
- PDE residual loss.

The main comparison is:

1. data-only training;
2. fixed low physics weight;
3. fixed high physics weight;
4. warm-up + cosine ramp of physics/boundary weights.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run notebook

```bash
jupyter lab notebooks/01_scheduled_pinn_loss_weights.ipynb
```

## Render report

```bash
quarto render docs/report.qmd --to html
```

## Main takeaway

High fixed coefficients can make the optimizer prioritize constraint satisfaction before the network has learned the main data structure. A scheduled coefficient starts with an easier objective and gradually introduces the regularizer.
```

---

## 18. Possible extension: Burgers equation

After the heat-equation demo works, add a second notebook for the 1D viscous Burgers equation:

\[
u_t + uu_x - \nu u_{xx}=0.
\]

This example is more visually dramatic because the solution can develop sharp gradients. However, it is harder to make reproducible because it typically needs either a numerical reference solver or a stored benchmark dataset. Use it only as a stretch goal.

Suggested extension file:

```text
notebooks/02_scheduled_weights_burgers.ipynb
```

Keep the first release focused on the heat equation.

---

## 19. Key references to include

Use these references in `docs/references.bib` or a Markdown references section.

1. **Raissi, Perdikaris, Karniadakis (2019)** — Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics. DOI: `10.1016/j.jcp.2018.10.045`.
2. **Wang, Teng, Perdikaris (2020/2021)** — Understanding and mitigating gradient pathologies in physics-informed neural networks. arXiv: `2001.04536`; SIAM Journal on Scientific Computing.
3. **Bischof, Kraus (2021/2025)** — Multi-objective loss balancing for physics-informed deep learning; ReLoBRaLo. arXiv: `2110.09813`; Computer Methods in Applied Mechanics and Engineering.
4. **McClenny, Braga-Neto (2020/2023)** — Self-adaptive physics-informed neural networks using a soft attention mechanism. arXiv: `2009.04544`; Journal of Computational Physics.
5. **Rathore et al. (2024)** — Challenges in training PINNs: a loss landscape perspective. arXiv: `2402.01868`; ICML 2024.
6. **Subramanian et al. (2022/2023)** — Adaptive self-supervision algorithms for physics-informed neural networks. arXiv: `2207.04084`.
7. **Bertsekas** — Constrained Optimization and Lagrange Multiplier Methods. Use for the classical optimization background.
8. Optional recent context: **curriculum learning / curriculum regularization for PINNs**, including 2024–2026 work on dynamic curriculum regularization and spatially correlated curriculum learning.

---

## 20. Final success criterion

The repo is successful if the partner-facing report can make these three points clear:

1. **Composite losses are multi-objective optimization problems in practice.** A scalar weight is not just a cosmetic hyperparameter; it changes the effective optimization direction.
2. **PINN regularizers can be interpreted as soft constraints.** Loss weights act like penalty coefficients in a constrained-optimization approximation.
3. **Scheduling is a simple continuation strategy.** It can prevent one term from dominating too early, allowing the network to learn the main structure first and enforce constraints later.
