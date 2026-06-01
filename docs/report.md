# Scheduled regularization in PINNs

## 1. Motivation

Neural networks are often trained with composite objectives:

\[
\mathcal{J}(\theta;k)
= \mathcal{L}_{\text{main}}(\theta)
+ \sum_j \lambda_j(k)\mathcal{R}_j(\theta).
\]

The scalar weight \(\lambda_j\) is not cosmetic. It changes the effective gradient followed by the optimizer. If a regularizer or soft constraint has a large fixed coefficient early in training, the network may spend its first updates satisfying that term rather than learning the signal we ultimately care about.

This repository demonstrates the issue with a physics-informed neural network (PINN), where the objective naturally combines data fitting, initial conditions, boundary conditions, and a PDE residual.

## 2. PINNs as composite objectives

For this heat-equation example, the PINN loss is

\[
\mathcal{J}(\theta;k)
= \lambda_{\text{data}}\mathcal{L}_{\text{data}}
+ \lambda_{\text{ic}}(k)\mathcal{L}_{\text{ic}}
+ \lambda_{\text{bc}}(k)\mathcal{L}_{\text{bc}}
+ \lambda_{\text{pde}}(k)\mathcal{L}_{\text{pde}}.
\]

The optimizer sees the weighted gradient

\[
\nabla_\theta \mathcal{J}
= \lambda_{\text{data}}\nabla_\theta\mathcal{L}_{\text{data}}
+ \lambda_{\text{ic}}\nabla_\theta\mathcal{L}_{\text{ic}}
+ \lambda_{\text{bc}}\nabla_\theta\mathcal{L}_{\text{bc}}
+ \lambda_{\text{pde}}\nabla_\theta\mathcal{L}_{\text{pde}}.
\]

The most useful diagnostic is therefore the effective contribution

\[
G_j(k)=\lambda_j(k)\left\|\nabla_\theta\mathcal{L}_j(\theta_k)\right\|_2.
\]

The training code logs both raw gradient norms and weighted gradient norms so the figures can show when a term dominates.

## 3. Experiment design

The demo uses the 1D heat equation

\[
u_t - \kappa u_{xx}=0,
\qquad x\in[0,1],\; t\in[0,1],
\]

with zero boundary conditions and initial condition

\[
u(x,0)=\sin(\pi x).
\]

The manufactured exact solution is

\[
u^*(x,t)=e^{-\kappa\pi^2 t}\sin(\pi x),
\]

with \(\kappa=0.1\). Sparse noisy interior observations make the data-fitting signal important, while the PDE and boundary losses act as soft physical constraints.

The key baseline is now a same-target fixed-strong run. It uses coefficients that are strong enough to enforce physics, but can distort early optimization if applied from step 0:

- \(\lambda_{\text{bc}}=10^2\)
- \(\lambda_{\text{pde}}=10^3\)

The scheduled methods ramp to those same final target values after a short warm-up phase. The claim is not that scheduling beats every possible fixed coefficient; the more focused claim is that scheduling can improve training when the desired final penalty is strong enough to hurt if it is applied immediately.

The scenarios are:

- `data_ic_only`: sparse data plus initial-condition supervision, with no BC or PDE penalty.
- `fixed_low`: moderate fixed BC/PDE penalty reference.
- `fixed_strong`: same final BC/PDE targets as the scheduled methods, applied from step 0.
- `scheduled_cosine`: main scheduling method, using a smooth cosine ramp.
- `scheduled_sigmoid`: smooth-ramp sensitivity check.

## 4. Optimization perspective

The ideal constrained problem can be written as

\[
\min_\theta \mathcal{L}_{\text{data}}(\theta)
\quad\text{subject to}\quad c_j(\theta)=0.
\]

PINNs usually do not solve this exact constrained problem. They use squared soft penalties:

\[
\Phi(\theta;\rho)
= \mathcal{L}_{\text{data}}(\theta)
+ \frac{1}{2}\sum_j \rho_j\|c_j(\theta)\|_2^2.
\]

So the PINN coefficients are best described as penalty coefficients, not exact Lagrange multipliers. Scheduling them is a practical continuation strategy: first solve an easier weakly constrained problem, then gradually transform it into the strongly constrained problem.

## 5. Results to generate

After running the experiments and plotting command, the report figures are written to `figures/`.

### Composite objective schematic

![Composite loss schematic](../figures/composite_loss_schematic.png)

This schematic summarizes the core idea: the data and initial-condition losses are always present, while the penalty coefficients for BC and PDE losses can be held fixed or scheduled over training.

### Schedule curves: fixed versus scheduled coefficients

![Schedule curves](../figures/schedule_curves.png)

The schedule plot is intentionally normalized and only shows the strong-penalty comparison. BC and PDE use the same schedule shape, with different final magnitudes, so plotting both would be redundant. The fixed-strong and scheduled runs share the same final targets; the difference is whether those targets are active from the beginning or introduced gradually. `data_ic_only` and `fixed_low` are reference baselines and are omitted from this schedule summary.

### Loss curves: raw component behavior

![Loss curves](../figures/loss_curves.png)

These curves show raw loss components before weighting. They help separate "the PDE loss is small" from "the PDE term is dominating optimization because its coefficient is huge."

### Effective gradient contributions

![Effective gradient contributions](../figures/gradient_contributions.png)

This is the most direct diagnostic for loss-weight imbalance. Each curve is \(\lambda_j(k)\|\nabla_\theta \mathcal{L}_j\|_2\), so large values indicate which term is steering the optimizer at that point in training.

### Prediction heatmaps: learned solution by scenario

![Solution heatmaps](../figures/solution_heatmaps.png)

The prediction heatmaps compare the exact solution against every trained scenario. All prediction panels share a common color scale, so under-amplitude or distorted solutions are visually comparable. The scheduling value is most relevant when comparing `fixed_strong` to `scheduled_cosine` or `scheduled_sigmoid`, because those runs use the same final BC/PDE weights.

### Absolute error heatmaps: deviation from the exact solution

![Error heatmaps](../figures/error_heatmaps.png)

The error heatmaps show \(|u_\theta-u^*|\) for every scenario. A lower and more spatially uniform error field indicates better recovery of the heat-equation solution over the full \(x,t\) grid.

### Training trajectories: data loss versus PDE loss

![Pareto trajectory with arrows indicating increasing training step](../figures/pareto_trajectory.png)

The trajectory plot shows how each run moves through the trade-off between data fit and PDE consistency. Arrows indicate increasing training step; open circles mark the first logged point and X markers mark the final logged point. A useful scheduling pattern is: reduce data loss first, then move toward low PDE loss after the penalty ramp.

### Summary metrics across seeds

![Summary metrics](../figures/summary_table.png)

The generated `figures/summary_table.csv` contains the metrics below. The current fast configuration uses one seed for quick iteration, so treat the values as a design diagnostic rather than a statistical claim.

Metric glossary:

- Relative \(L^2\): normalized solution error on the dense evaluation grid, \(\|u_\theta-u^*\|_2 / \|u^*\|_2\). Lower means the learned surface is closer to the exact heat-equation solution overall.
- Data RMSE: root-mean-square prediction error on the sparse noisy interior observations. Lower means better fit to the supervised data points.
- PDE RMSE: root-mean-square heat-equation residual at collocation points. Lower means the learned function is more consistent with \(u_t-\kappa u_{xx}=0\).
- IC RMSE: root-mean-square mismatch at \(t=0\). Lower means better recovery of the initial condition \(\sin(\pi x)\).
- BC RMSE: root-mean-square mismatch at \(x=0\) and \(x=1\). Lower means better enforcement of the zero boundary conditions.

## 6. Practical recommendations

Normalize and inspect losses before choosing target weights. A small scalar coefficient can still dominate if the raw gradient is large.

Ramp the effective gradient, not just the scalar coefficient. Monitor \(\lambda_j\|\nabla_\theta\mathcal{L}_j\|_2\) during training.

Use a warm-up when the network needs to learn the main data structure before constraint enforcement. A useful starting point is 10-20% of steps near zero, 30-50% of steps ramping, then the remaining steps at the target value.

Prefer smooth ramps over abrupt jumps. Cosine and sigmoid schedules are simple and usually easier on the optimizer.

Do not over-delay physics. If the warm-up is too long, the network may overfit noisy data and later struggle to become physically consistent.

## 7. Limitations

A schedule is not universally better. A well-chosen moderate fixed penalty can still be best on this simple heat-equation problem. The scheduling result should be read as a comparison against the same final strong penalty applied from step 0.

Schedules introduce hyperparameters: warm-up length, ramp length, and target weight. PINN training is also nonconvex, so multi-seed runs should be restored before making robustness claims.

This v1 intentionally excludes adaptive methods and the Burgers-equation extension so the main idea stays clear.

## 8. References

- Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics. DOI: `10.1016/j.jcp.2018.10.045`.
- Wang, S., Teng, Y., and Perdikaris, P. (2020/2021). Understanding and mitigating gradient pathologies in physics-informed neural networks. arXiv: `2001.04536`.
- Bischof, R. and Kraus, M. (2021/2025). Multi-objective loss balancing for physics-informed deep learning / ReLoBRaLo. arXiv: `2110.09813`.
- McClenny, L. and Braga-Neto, U. (2020/2023). Self-adaptive physics-informed neural networks using a soft attention mechanism. arXiv: `2009.04544`.
- Rathore, P. et al. (2024). Challenges in training PINNs: a loss landscape perspective. arXiv: `2402.01868`.
- Subramanian, S. et al. (2022/2023). Adaptive self-supervision algorithms for physics-informed neural networks. arXiv: `2207.04084`.
- Bertsekas, D. P. Constrained Optimization and Lagrange Multiplier Methods.
