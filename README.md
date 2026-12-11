# Simulations for "Small-Noise Approximation of Metastable Diffusions"

This repository contains the cleaned up code for my PhD thesis *Small-Noise Approximation of Metastable Diffusions* (BTU 2026).

The code solves the Fokker–Planck equation of the overdamped Langevin dynamics

```
dx = -∇V(x) dt + √(2ε) dW
```

for a given potential V, and compares its solution with the marginal density of an HMM whose emissions are Gaussians at the minima of V,

```
p_t(x) = Σₖ βₖ(t) μₖ(x),    β(t)ᵀ = p₀ᵀ exp(tQ),
```

where p₀ is the initial state distribution. The rate matrix Q is either set to the Kramers rates or obtained by minimising the relative entropy between the HMM marginal and the Fokker–Planck solution over a set of times. For the symmetric double well this is a one-parameter problem, solved with `scipy.optimize.minimize_scalar` (bounded); otherwise all off-diagonal rates are optimised in log-space with `scipy.optimize.minimize` (L-BFGS-B).

## Files

- `potentials.py`: potentials (1D double well, skewed double well, triple well; 2D Müller–Brown, 2D double well)
- `geometry.py`: minima, saddles and Kramers rates
- `fokker_planck.py`: Fokker–Planck solver in 1D and 2D (finite differences, Crank–Nicolson)
- `hmm_model.py`: HMM marginal with Gaussian emissions, relative entropy, rate optimisation
- `analysis.py`: driver that runs the comparison and writes the figures

## Reproducing the thesis figures

```bash
pip install -r requirements.txt
python analysis.py double_well_1d
python analysis.py muller_brown
```

Each command runs the comparison at a single noise level, writes `<name>_fp_evolution.png`, `<name>_basin_masses.png` and `<name>_density_comparison.png`, and then runs the sweep over ε that produces `<name>_epsilon_sweep.png` and `<name>_epsilon_sweep_rates.png`. The thesis uses the basin masses, the density comparison and the sweep of the rates.

The settings are the defaults in `Config` in `analysis.py`. The initial condition is a discrete Dirac delta at one of the minima. The double well is solved on [−1.5, 1.5] with 600 grid points, ε = 0.35 and Δt = 0.001; Müller–Brown on [−1.7, 1.3] × [−0.5, 2.2] with an 80 × 80 grid, ε = 0.3 and Δt = 0.01. Both run up to t = 50 and save every 10 steps. The relative-entropy objective skips the first 10 % of the saved times. The sweep runs ε ∈ {0.15, 0.17, 0.20, 0.22, 0.25} up to t = 200 and uses the middle 80 % of the saved times. It takes considerably longer than the single run.

## Other commands

```bash
python analysis.py list                   # available potentials
python analysis.py sweep double_well_1d   # sweep on a coarser grid with short runs (not the one in the thesis)
python analysis.py                        # double well, then a sweep over ε ∈ {0.20, ..., 0.40}
```

From Python:

```python
from analysis import Config, run_analysis, generate_all_plots, plot_epsilon_sweep

results = run_analysis(Config('double_well_1d', epsilon=0.3, t_final=10.0))
generate_all_plots(results, prefix='dw')
plot_epsilon_sweep('double_well_1d', eps_values=[0.25, 0.30], t_final=20.0)
```

## Adding a potential

Subclass `Potential1D` or `Potential2D` in `potentials.py`, implement `V`, the gradient and the Hessian (`dV`, `d2V` in 1D; `grad_V`, `hessian_V` in 2D), `name` and `default_domain`, and register it in `get_potential()` and `list_potentials()`.

## Requirements

`requirements.txt` pins the package versions of the environment the code was written in (Python 3.13). It has also been run on Python 3.13 with numpy 2.5, scipy 1.18 and matplotlib 3.11.
