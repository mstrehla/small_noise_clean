"""
Unified analysis script for HMM rate matrix recovery.

Supports both 1D and 2D potentials with easy switching.

Usage:
    python analysis.py                    # 1D double well (default)
    python analysis.py double_well_1d     # 1D double well
    python analysis.py muller_brown       # 2D Müller-Brown
    python analysis.py sweep              # Epsilon sweep for current potential
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from time import time
import sys

from potentials import get_potential, list_potentials
from geometry import (find_critical_points, compute_kramers_rates, 
                     get_transition_topology, print_geometry_info)
from fokker_planck import create_fp_solver
from hmm_model import (HMMModel, optimize_rate_matrix_kl, 
                       optimize_rate_matrix_mass_based, relative_entropy)


# =============================================================================
# Configuration
# =============================================================================

class Config:
    """Configuration for analysis."""
    
    def __init__(self, potential_name: str = 'double_well_1d', **kwargs):
        self.potential_name = potential_name
        self.potential = get_potential(potential_name)
        self.dim = self.potential.dim
        
        # Default parameters
        if self.dim == 1:
            self.nx = kwargs.get('nx', 600)
            self.ny = None
            self.epsilon = kwargs.get('epsilon', 0.35)
            self.t_final = kwargs.get('t_final', 50.0)
            self.dt = kwargs.get('dt', 0.001)
            self.save_every = kwargs.get('save_every', 10)
        else:
            self.nx = kwargs.get('nx', 80)
            self.ny = kwargs.get('ny', 80)
            self.epsilon = kwargs.get('epsilon', 0.3)
            self.t_final = kwargs.get('t_final', 50.0)
            self.dt = kwargs.get('dt', 0.01)
            self.save_every = kwargs.get('save_every', 10)
        
        self.initial_state = kwargs.get('initial_state', None)  # Auto-select if None
        
        # Use equilibrium Gaussian IC (simpler, more stable numerically)
        # Set to False to use delta IC with time-dependent covariances
        self.use_equilibrium_ic = kwargs.get('use_equilibrium_ic', True)


# =============================================================================
# Main Analysis
# =============================================================================

def run_analysis(config: Config, verbose: bool = True) -> dict:
    """
    Run full HMM vs FP analysis.
    
    Returns dict with all results.
    """
    potential = config.potential
    epsilon = config.epsilon
    
    if verbose:
        print("=" * 70)
        print(f"HMM RATE MATRIX RECOVERY: {potential.name}")
        print(f"Dimension: {potential.dim}D, ε = {epsilon}")
        print("=" * 70)
    
    # Step 1: Find critical points
    if verbose:
        print("\n[1] Finding critical points...")
    
    if potential.dim == 2 and config.potential_name == 'muller_brown':
        # Use known good guesses for Müller-Brown
        guesses = [
            np.array([-0.55, 1.44]),
            np.array([-0.05, 0.47]),
            np.array([0.62, 0.03]),
            np.array([-0.82, 0.62]),
            np.array([0.21, 0.29]),
        ]
        cp = find_critical_points(potential, initial_guesses=guesses)
    else:
        cp = find_critical_points(potential)
    
    minima, saddles = cp['minima'], cp['saddles']
    
    if verbose:
        print_geometry_info(potential, cp, epsilon)
    
    # Step 2: Compute Kramers rates
    if verbose:
        print(f"\n[2] Computing Kramers rate matrix...")
    
    Q_kramers = compute_kramers_rates(potential, minima, saddles, epsilon)
    
    if verbose:
        print(f"Q_Kramers =\n{Q_kramers}")
        timescales = -1.0 / np.diag(Q_kramers)
        print(f"Kramers timescales: {timescales}")
    
    # Step 3: Solve Fokker-Planck
    if verbose:
        print(f"\n[3] Solving Fokker-Planck equation...")
    
    fp_solver = create_fp_solver(potential, epsilon, config.nx, config.ny)
    
    # Select initial state (shallowest minimum by default)
    if config.initial_state is None:
        initial_state = len(minima) - 1  # Shallowest
    else:
        initial_state = config.initial_state
    
    # Initial condition - use delta Dirac at the initial minimum
    # This matches the HMM emission and avoids numerical issues with delta IC
    if potential.dim == 1:
        init_pos = minima[initial_state]['position']
        sigma = np.sqrt(epsilon / minima[initial_state]['curvature'])
        fp_solver.set_initial_condition('delta', center=init_pos, sigma=sigma)
        if verbose:
            print(f"  Initial: Delta Dirac at minimum {initial_state}, x = {init_pos:.4f}, σ = {sigma:.4f}")
    else:
        init_pos = minima[initial_state]['position']
        sigma = np.sqrt(epsilon / np.min(minima[initial_state]['eigenvalues']))
        fp_solver.set_initial_condition('delta', center=init_pos, sigma=sigma)
        if verbose:
            print(f"  Initial: Delta Dirac at minimum {initial_state}")
    
    t0 = time()
    fp_result = fp_solver.evolve(config.t_final, config.dt, config.save_every)
    
    if verbose:
        print(f"  Saved {len(fp_result['times'])} snapshots in {time()-t0:.1f}s")
    
    # Step 4: Optimize HMM
    if verbose:
        print(f"\n[4] Optimizing HMM rate matrix...")
    
    # Use fixed equilibrium covariances (simpler and numerically stable)
    hmm = HMMModel(minima, epsilon, potential.dim, time_dependent_cov=False)
    
    n_states = len(minima)
    alpha0 = np.zeros(n_states)
    alpha0[initial_state] = 1.0
    
    # Skip early transient
    t_skip = max(1, len(fp_result['times']) // 10)
    t_points = fp_result['times'][t_skip:]
    fp_densities = fp_result['densities'][t_skip:]
    
    # Initialize from Kramers
    np.random.seed(42)
    Q_init = Q_kramers.copy() * (1 + 0.1 * np.random.randn(n_states, n_states))
    for i in range(n_states):
        Q_init[i, :] = np.abs(Q_init[i, :])
        Q_init[i, i] = 0
        Q_init[i, i] = -np.sum(Q_init[i, :])
    
    # For 2-state symmetric potentials (like double well), use symmetric optimization
    # This constrains the optimization to a single rate parameter
    is_symmetric_2state = (n_states == 2 and 
                           config.potential_name in ['double_well_1d', 'double_well_2d'])
    
    t0 = time()
    opt_result = optimize_rate_matrix_kl(
        hmm, fp_solver, alpha0, t_points, fp_densities,
        Q_init=Q_init.copy(), verbose=verbose,
        force_symmetric=is_symmetric_2state
    )
    
    Q_opt = opt_result['Q_opt']
    hmm.set_rate_matrix(Q_opt)
    
    if verbose:
        print(f"\n  Optimization time: {time()-t0:.1f}s")
        print(f"\n  Q_optimized =\n{Q_opt}")
        print(f"  Optimized timescales: {-1.0/np.diag(Q_opt)}")
    
    return {
        'config': config,
        'potential': potential,
        'critical_points': cp,
        'minima': minima,
        'saddles': saddles,
        'Q_kramers': Q_kramers,
        'Q_opt': Q_opt,
        'fp_solver': fp_solver,
        'fp_result': fp_result,
        't_points': t_points,
        'fp_densities': fp_densities,
        'hmm': hmm,
        'alpha0': alpha0,
        'initial_state': initial_state,
        'epsilon': epsilon
    }


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_fp_evolution(results: dict, n_snapshots: int = 12, filename: str = 'fp_evolution.png'):
    """Plot FP density evolution over time."""
    potential = results['potential']
    fp_solver = results['fp_solver']
    fp_result = results['fp_result']
    minima = results['minima']
    saddles = results['saddles']
    
    # Select snapshots
    n_total = len(fp_result['times'])
    indices = np.linspace(0, n_total - 1, n_snapshots, dtype=int)
    
    if potential.dim == 1:
        fig, axes = plt.subplots(3, 4, figsize=(14, 9))
        axes = axes.flatten()
        
        x = fp_solver.x
        V = potential.V(x)
        
        # Find global max for consistent y-axis
        all_max = max(np.max(fp_result['densities'][i]) for i in indices)
        
        for ax_idx, i in enumerate(indices):
            ax = axes[ax_idx]
            t = fp_result['times'][i]
            p = fp_result['densities'][i]
            
            ax.plot(x, p, 'b-', linewidth=2)
            
            # Overlay potential (scaled)
            V_scaled = V / np.max(np.abs(V)) * all_max * 0.5
            ax.plot(x, V_scaled, 'k--', alpha=0.3, linewidth=1)
            
            # Mark minima
            for m in minima:
                ax.axvline(m['position'], color='green', linestyle=':', alpha=0.5)
            for s in saddles:
                ax.axvline(s['position'], color='red', linestyle=':', alpha=0.5)
            
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(0, all_max * 1.1)
            ax.set_title(f't = {t:.3f}')
            ax.set_xlabel('x')
            ax.set_ylabel('p(x,t)')
        
        # Hide unused axes
        for ax_idx in range(len(indices), len(axes)):
            axes[ax_idx].set_visible(False)
    
    else:  # 2D
        n_cols = 4
        n_rows = (n_snapshots + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
        axes = axes.flatten()
        
        X, Y = fp_solver.X, fp_solver.Y
        V = potential.V(X, Y)
        
        vmax = max(np.max(fp_result['densities'][i]) for i in indices)
        
        for ax_idx, i in enumerate(indices):
            ax = axes[ax_idx]
            t = fp_result['times'][i]
            p = fp_result['densities'][i]
            
            c = ax.contourf(X, Y, p, levels=30, cmap='hot', vmin=0, vmax=vmax)
            ax.contour(X, Y, V, levels=15, colors='white', alpha=0.3, linewidths=0.5)
            
            for m in minima:
                ax.plot(*m['position'], 'c*', markersize=8)
            for s in saddles:
                ax.plot(*s['position'], 'wx', markersize=6, mew=2)
            
            ax.set_title(f't = {t:.2f}')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
        
        for ax_idx in range(len(indices), len(axes)):
            axes[ax_idx].set_visible(False)
    
    fig.suptitle(f'Fokker-Planck Evolution: {potential.name} (ε = {results["epsilon"]})', 
                fontsize=14)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    plt.close()


def plot_basin_masses(results: dict, filename: str = 'basin_masses.png'):
    """Plot basin mass evolution: FP vs HMM (Kramers) vs HMM (optimized)."""
    potential = results['potential']
    fp_solver = results['fp_solver']
    fp_result = results['fp_result']
    minima = results['minima']
    Q_kramers = results['Q_kramers']
    Q_opt = results['Q_opt']
    alpha0 = results['alpha0']
    
    n_states = len(minima)
    
    # Compute FP basin masses at each time
    if potential.dim == 1:
        minima_pos = [m['position'] for m in minima]
        dV = fp_solver.dx
    else:
        minima_pos = [m['position'] for m in minima]
        dV = fp_solver.dx * fp_solver.dy
    
    times = fp_result['times']
    fp_masses = []
    
    for q_t in fp_result['densities']:
        if potential.dim == 1:
            masses = np.zeros(n_states)
            for i, xi in enumerate(fp_solver.x):
                dists = [np.abs(xi - m) for m in minima_pos]
                basin = np.argmin(dists)
                masses[basin] += q_t[i] * dV
        else:
            masses = np.zeros(n_states)
            for i in range(fp_solver.nx):
                for j in range(fp_solver.ny):
                    pos = np.array([fp_solver.x[i], fp_solver.y[j]])
                    dists = [np.linalg.norm(pos - m) for m in minima_pos]
                    basin = np.argmin(dists)
                    masses[basin] += q_t[i, j] * dV
        fp_masses.append(masses)
    fp_masses = np.array(fp_masses)
    
    # HMM masses
    alpha_kramers = np.array([alpha0 @ expm(t * Q_kramers) for t in times])
    alpha_opt = np.array([alpha0 @ expm(t * Q_opt) for t in times])
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_states))
    
    for i in range(n_states):
        label_fp = f'Basin {i} — FP'
        label_kramers = f'Basin {i} — Kramers'
        label_opt = f'Basin {i} — Optimized'
        
        ax.plot(times, fp_masses[:, i], 'o', color=colors[i], 
                markersize=3, alpha=0.6, label=label_fp)
        ax.plot(times, alpha_kramers[:, i], '-', color=colors[i], 
                linewidth=1.5, alpha=0.8, label=label_kramers)
        ax.plot(times, alpha_opt[:, i], '--', color=colors[i], 
                linewidth=2, label=label_opt)
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Basin mass', fontsize=12)
    ax.set_title(f'Basin Mass Evolution: {potential.name} (ε = {results["epsilon"]})')
    ax.legend(ncol=n_states, fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, times[-1])
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    plt.close()


def plot_density_comparison(results: dict, n_times: int = 4, 
                           filename: str = 'density_comparison.png'):
    """Plot density comparison (FP vs HMM Kramers vs HMM optimized) at multiple times."""
    potential = results['potential']
    fp_solver = results['fp_solver']
    fp_result = results['fp_result']
    minima = results['minima']
    Q_kramers = results['Q_kramers']
    Q_opt = results['Q_opt']
    alpha0 = results['alpha0']
    epsilon = results['epsilon']
    
    # Select time points (skip t=0)
    n_total = len(fp_result['times'])
    indices = np.linspace(n_total // 5, n_total - 1, n_times, dtype=int)
    
    # Use fixed equilibrium covariances
    hmm_kramers = HMMModel(minima, epsilon, potential.dim, Q=Q_kramers, 
                           time_dependent_cov=False)
    hmm_opt = HMMModel(minima, epsilon, potential.dim, Q=Q_opt,
                       time_dependent_cov=False)
    
    if potential.dim == 1:
        fig, axes = plt.subplots(n_times, 3, figsize=(12, 3 * n_times))
        
        x = fp_solver.x
        
        for row, idx in enumerate(indices):
            t = fp_result['times'][idx]
            q_fp = fp_result['densities'][idx]
            p_kramers = hmm_kramers.marginal_at_time(alpha0, t, x)
            p_opt = hmm_opt.marginal_at_time(alpha0, t, x)
            
            titles = ['FP (truth)', 'HMM (Kramers)', 'HMM (optimized)']
            densities = [q_fp, p_kramers, p_opt]
            
            y_max = max(np.max(d) for d in densities) * 1.1
            
            for col, (title, p) in enumerate(zip(titles, densities)):
                ax = axes[row, col]
                ax.plot(x, p, 'b-', linewidth=2)
                ax.fill_between(x, 0, p, alpha=0.3)
                
                for m in minima:
                    ax.axvline(m['position'], color='green', linestyle=':', alpha=0.5)
                
                ax.set_xlim(x[0], x[-1])
                ax.set_ylim(0, y_max)
                ax.set_xlabel('x')
                ax.set_ylabel('p(x,t)')
                
                if row == 0:
                    ax.set_title(title, fontsize=12, fontweight='bold')
                if col == 0:
                    ax.text(-0.15, 0.5, f't = {t:.2f}', transform=ax.transAxes,
                           fontsize=11, fontweight='bold', rotation=90, va='center')
    
    else:  # 2D
        fig, axes = plt.subplots(n_times, 3, figsize=(12, 3.5 * n_times))
        
        X, Y = fp_solver.X, fp_solver.Y
        V = potential.V(X, Y)
        
        for row, idx in enumerate(indices):
            t = fp_result['times'][idx]
            q_fp = fp_result['densities'][idx]
            p_kramers = hmm_kramers.marginal_at_time(alpha0, t, X, Y)
            p_opt = hmm_opt.marginal_at_time(alpha0, t, X, Y)
            
            titles = ['FP (truth)', 'HMM (Kramers)', 'HMM (optimized)']
            densities = [q_fp, p_kramers, p_opt]
            
            vmax = max(np.max(d) for d in densities)
            
            for col, (title, p) in enumerate(zip(titles, densities)):
                ax = axes[row, col]
                c = ax.contourf(X, Y, p, levels=30, cmap='hot', vmin=0, vmax=vmax)
                ax.contour(X, Y, V, levels=10, colors='white', alpha=0.3, linewidths=0.5)
                
                for m in minima:
                    ax.plot(*m['position'], 'c*', markersize=6)
                
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                
                if row == 0:
                    ax.set_title(title, fontsize=12, fontweight='bold')
                if col == 0:
                    ax.text(-0.15, 0.5, f't = {t:.2f}', transform=ax.transAxes,
                           fontsize=11, fontweight='bold', rotation=90, va='center')
    
    fig.suptitle(f'Density Comparison: {potential.name} (ε = {epsilon})', fontsize=14)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    plt.close()


def plot_epsilon_sweep(potential_name: str, eps_values: list[float] = None,
                      filename: str = 'epsilon_sweep.png', 
                      t_final_multiples: float = 2.0,
                      **kwargs) -> dict:
    """
    Run epsilon sweep and plot relative entropy vs epsilon.
    
    Parameters
    ----------
    t_final_multiples : float
        Run for this many Kramers timescales (default 2.0).
    """
    if eps_values is None:
        eps_values = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    
    potential = get_potential(potential_name)
    
    print("=" * 70)
    print(f"EPSILON SWEEP: {potential.name}")
    print("=" * 70)
    
    # Find critical points once
    if potential.dim == 2 and potential_name == 'muller_brown':
        guesses = [
            np.array([-0.55, 1.44]), np.array([-0.05, 0.47]),
            np.array([0.62, 0.03]), np.array([-0.82, 0.62]),
            np.array([0.21, 0.29]),
        ]
        cp = find_critical_points(potential, initial_guesses=guesses)
    else:
        cp = find_critical_points(potential)
    
    minima, saddles = cp['minima'], cp['saddles']
    n_states = len(minima)
    
    results = {
        'epsilon': [],
        'D_kramers': [],
        'D_opt': [],
        'gamma_kramers': [],
        'gamma_opt': [],
        'Q_kramers_list': [],  # Full Q matrices for multi-state plotting
        'Q_opt_list': []
    }
    
    for eps in eps_values:
        print(f"\n{'='*50}")
        print(f"ε = {eps}")
        print('='*50)
        
        np.random.seed(int(eps * 1000))
        
        Q_kramers = compute_kramers_rates(potential, minima, saddles, eps)
        kramers_timescales = -1/np.diag(Q_kramers)
        slowest_timescale = np.max(kramers_timescales)
        print(f"  Kramers timescales: {kramers_timescales}")
        print(f"  Slowest timescale: τ = {slowest_timescale:.2f}")
        
        # Adaptive t_final: run for t_final_multiples of the slowest timescale
        # This ensures we stay in the transient regime where Q matters!
        if 't_final' in kwargs:
            t_final_use = kwargs['t_final']
        else:
            t_final_use = t_final_multiples * slowest_timescale
        print(f"  Using t_final = {t_final_use:.2f} ({t_final_use/slowest_timescale:.1f}x slowest τ)")
        
        # Create config with adaptive t_final
        config_kwargs = kwargs.copy()
        config_kwargs['t_final'] = t_final_use
        config = Config(potential_name, epsilon=eps, **config_kwargs)
        
        # FP solver
        fp_solver = create_fp_solver(potential, eps, config.nx, config.ny)
        
        initial_state = n_states - 1  # Shallowest
        if potential.dim == 1:
            init_pos = minima[initial_state]['position']
            sigma = np.sqrt(eps / minima[initial_state]['curvature'])
        else:
            init_pos = minima[initial_state]['position']
            sigma = np.sqrt(eps / np.min(minima[initial_state]['eigenvalues']))
        
        fp_solver.set_initial_condition('delta', center=init_pos, sigma=sigma)
        
        print("  Solving FP...")
        fp_result = fp_solver.evolve(config.t_final, config.dt, config.save_every)
        
        # Focus on TRANSIENT regime: skip very early (numerical artifacts) 
        # and very late (equilibrium where Q doesn't matter)
        # Use middle 80% of time points
        n_times = len(fp_result['times'])
        t_start_idx = max(1, n_times // 10)  # Skip first 10%
        t_end_idx = min(n_times, int(n_times * 0.9))  # Skip last 10%
        t_points = fp_result['times'][t_start_idx:t_end_idx]
        fp_densities = fp_result['densities'][t_start_idx:t_end_idx]
        
        print(f"  Using time window [{t_points[0]:.2f}, {t_points[-1]:.2f}] ({len(t_points)} points)")
        
        alpha0 = np.zeros(n_states)
        alpha0[initial_state] = 1.0
        
        # For symmetric 2-state potentials, use single-parameter optimization
        is_symmetric_2state = (n_states == 2 and 
                               potential_name in ['double_well_1d', 'double_well_2d'])
        
        hmm = HMMModel(minima, eps, potential.dim, time_dependent_cov=False)
        print("  Optimizing...")
        opt_result = optimize_rate_matrix_kl(
            hmm, fp_solver, alpha0, t_points, fp_densities,
            Q_init=Q_kramers.copy(), verbose=False,
            force_symmetric=is_symmetric_2state
        )
        Q_opt = opt_result['Q_opt']
        
        # Compute total relative entropy (not mean - matches minimal_comparison.py)
        hmm_kramers = HMMModel(minima, eps, potential.dim, Q=Q_kramers,
                               time_dependent_cov=False)
        hmm_opt = HMMModel(minima, eps, potential.dim, Q=Q_opt,
                           time_dependent_cov=False)
        
        if potential.dim == 1:
            x = fp_solver.x
            dV = fp_solver.dx
        else:
            X, Y = fp_solver.X, fp_solver.Y
            dV = fp_solver.dx * fp_solver.dy
        
        D_kramers_total = 0.0
        D_opt_total = 0.0
        
        for t, q_t in zip(t_points, fp_densities):
            if t == 0:
                continue
            if potential.dim == 1:
                p_kramers = hmm_kramers.marginal_at_time(alpha0, t, x)
                p_opt = hmm_opt.marginal_at_time(alpha0, t, x)
            else:
                p_kramers = hmm_kramers.marginal_at_time(alpha0, t, X, Y)
                p_opt = hmm_opt.marginal_at_time(alpha0, t, X, Y)
            
            d_k = relative_entropy(p_kramers, q_t, dV)
            d_opt = relative_entropy(p_opt, q_t, dV)
            
            if np.isfinite(d_k):
                D_kramers_total += d_k
            if np.isfinite(d_opt):
                D_opt_total += d_opt
        
        # Extract rates for reporting
        gamma_kramers = Q_kramers[0, 1] if n_states == 2 else -Q_kramers[0, 0]
        gamma_opt = Q_opt[0, 1] if n_states == 2 else -Q_opt[0, 0]
        
        results['epsilon'].append(eps)
        results['D_kramers'].append(D_kramers_total)
        results['D_opt'].append(D_opt_total)
        results['gamma_kramers'].append(gamma_kramers)
        results['gamma_opt'].append(gamma_opt)
        results['Q_kramers_list'].append(Q_kramers.copy())
        results['Q_opt_list'].append(Q_opt.copy())
        
        print(f"  γ_Kramers = {gamma_kramers:.6f}, γ_opt = {gamma_opt:.6f}, ratio = {gamma_opt/gamma_kramers:.4f}")
        print(f"  D(Kramers||FP) = {D_kramers_total:.4f}")
        print(f"  D(Optimized||FP) = {D_opt_total:.4f}")
    
    # Convert to arrays
    for key in results:
        results[key] = np.array(results[key])
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("\n    ε       γ_Kramers    γ_opt       ratio      D(Kramers)   D(Opt)")
    print("-" * 75)
    for i, eps in enumerate(results['epsilon']):
        ratio = results['gamma_opt'][i] / results['gamma_kramers'][i]
        print(f"  {eps:.2f}    {results['gamma_kramers'][i]:.6f}   {results['gamma_opt'][i]:.6f}   {ratio:.4f}    {results['D_kramers'][i]:.2f}      {results['D_opt'][i]:.2f}")
    
    # Plot relative entropy
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(results['epsilon'], results['D_kramers'], 'o-', 
            linewidth=2, markersize=8, label='HMM (Kramers rates)')
    ax.plot(results['epsilon'], results['D_opt'], 's--', 
            linewidth=2, markersize=8, label='HMM (Optimized rates)')
    
    ax.set_xlabel('ε (noise strength)', fontsize=12)
    ax.set_ylabel('Total relative entropy D(p||q)', fontsize=12)
    ax.set_title(f'Relative Entropy vs Temperature: {potential.name}', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"\nSaved {filename}")
    plt.close()
    
    # Plot rates comparison
    plot_rates_vs_epsilon(results, potential.name, 
                         filename=filename.replace('.png', '_rates.png'))
    
    return results


def plot_rates_vs_epsilon(results: dict, potential_name: str, 
                          filename: str = 'rates_vs_epsilon.png'):
    """
    Plot optimized rates (argmin_Q D) vs epsilon.
    
    For 2-state symmetric systems: shows rate and ratio in two subplots.
    For multi-state systems: one subplot per transition pair (i,j).
    """
    eps_vals = results['epsilon']
    
    if 'Q_kramers_list' not in results or 'Q_opt_list' not in results:
        print("No Q matrices stored, skipping rates plot")
        return
    
    Q_kramers_list = results['Q_kramers_list']
    Q_opt_list = results['Q_opt_list']
    n_states = Q_kramers_list[0].shape[0]
    
    # For symmetric 2-state, just show single rate + ratio
    if n_states == 2:
        gamma_kramers = np.array([Q[0, 1] for Q in Q_kramers_list])
        gamma_opt = np.array([Q[0, 1] for Q in Q_opt_list])
        ratio = gamma_opt / gamma_kramers
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Left: rates
        ax = axes[0]
        ax.plot(eps_vals, gamma_kramers, 'o-', linewidth=2, markersize=8, 
                label=r'$\gamma_{\rm Kramers}$', color='C1')
        ax.plot(eps_vals, gamma_opt, 's-', linewidth=2, markersize=8,
                label=r'$\gamma_{\rm opt}$', color='C0')
        ax.set_xlabel('ε', fontsize=12)
        ax.set_ylabel('Rate γ', fontsize=12)
        ax.set_title('Transition rate', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Right: ratio
        ax = axes[1]
        ax.plot(eps_vals, ratio, 'o-', linewidth=2, markersize=8, color='C2')
        ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('ε', fontsize=12)
        ax.set_ylabel(r'$\gamma_{\rm opt} / \gamma_{\rm Kramers}$', fontsize=12)
        ax.set_title('Ratio (→ 1 as ε → 0)', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(f'Optimized Rate vs ε: {potential_name}', fontsize=13)
    
    else:
        # Multi-state: identify unique transitions (unordered pairs)
        transitions = []
        for i in range(n_states):
            for j in range(i+1, n_states):
                # Check if this transition exists (rate > 0)
                if Q_kramers_list[0][i, j] > 1e-10 or Q_kramers_list[0][j, i] > 1e-10:
                    transitions.append((i, j))
        
        n_trans = len(transitions)
        n_cols = min(3, n_trans)
        n_rows = (n_trans + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_trans == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = list(axes)
        else:
            axes = axes.flatten()
        
        for idx, (i, j) in enumerate(transitions):
            ax = axes[idx]
            
            # Both directions for this transition
            gamma_ij_kramers = np.array([Q[i, j] for Q in Q_kramers_list])
            gamma_ji_kramers = np.array([Q[j, i] for Q in Q_kramers_list])
            gamma_ij_opt = np.array([Q[i, j] for Q in Q_opt_list])
            gamma_ji_opt = np.array([Q[j, i] for Q in Q_opt_list])
            
            # Plot both directions
            ax.plot(eps_vals, gamma_ij_kramers, 'o--', linewidth=1.5, markersize=5,
                    label=f'{i}→{j} Kramers', color='C0', alpha=0.6)
            ax.plot(eps_vals, gamma_ij_opt, 'o-', linewidth=2, markersize=7,
                    label=f'{i}→{j} opt', color='C0')
            
            ax.plot(eps_vals, gamma_ji_kramers, 's--', linewidth=1.5, markersize=5,
                    label=f'{j}→{i} Kramers', color='C1', alpha=0.6)
            ax.plot(eps_vals, gamma_ji_opt, 's-', linewidth=2, markersize=7,
                    label=f'{j}→{i} opt', color='C1')
            
            ax.set_xlabel('ε', fontsize=11)
            ax.set_ylabel('Rate', fontsize=11)
            ax.set_title(f'Transition {i} ↔ {j}', fontsize=11)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_trans, len(axes)):
            axes[idx].set_visible(False)
        
        fig.suptitle(f'Optimized Rates vs ε: {potential_name}', fontsize=13)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    plt.close()


def generate_all_plots(results: dict, prefix: str = ''):
    """Generate all analysis plots."""
    if prefix:
        prefix = prefix + '_'
    
    plot_fp_evolution(results, filename=f'{prefix}fp_evolution.png')
    plot_basin_masses(results, filename=f'{prefix}basin_masses.png')
    plot_density_comparison(results, filename=f'{prefix}density_comparison.png')


# =============================================================================
# Check if notebook or terminal
# =============================================================================

def is_notebook() -> bool:
    """
    Robustly detects if the code is running inside a Jupyter Notebook.
    
    Returns:
        True if running in a notebook (Jupyter, Colab, etc.), False otherwise.
    """
    try:
        # get_ipython is injected into the builtins by the IPython kernel.
        shell = get_ipython().__class__.__name__
        
        if shell == 'ZMQInteractiveShell':
            return True   # Jupyter notebook or qtconsole
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
            
    except NameError:
        return False      # Standard Python interpreter

# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    if is_notebook():
        # Set parameters
        # arg = 'double_well_1d'
        arg = 'muller_brown'
        arg_name = 'double_well_1d'
    else:
        # Parse command line
        if len(sys.argv) > 1:
            arg = sys.argv[1]
            arg_name = sys.argv[2] if len(sys.argv) > 2 else 'double_well_1d'
        else:
            arg = ''

    if len(arg) > 1:
        if arg == 'sweep':
            # Epsilon sweep
            potential_name = arg_name
            
            if potential_name in ['muller_brown', 'double_well_2d']:
                plot_epsilon_sweep(potential_name, 
                                  eps_values=[0.30, 0.35, 0.40, 0.45, 0.50],
                                  nx=60, ny=60, t_final=8.0, dt=0.01, save_every=20)
            else:
                plot_epsilon_sweep(potential_name,
                                  eps_values=[0.20, 0.25, 0.30, 0.35, 0.40],
                                  nx=200, t_final=5.0, dt=0.001, save_every=20)
        
        elif arg == 'list':
            # List available potentials
            print("\nAvailable potentials:")
            for name, info in list_potentials().items():
                print(f"  {name}: {info['dim']}D - {info['description']}")
        
        elif arg in list_potentials():
            # Run analysis for specified potential
            config = Config(arg)
            results = run_analysis(config)
            generate_all_plots(results, prefix=arg)
            
            # Also run sweep
            print("\n" + "="*70)
            print("Running epsilon sweep...")
            print("="*70)
            #eps_values=[0.30, 0.35, 0.40, 0.45, 0.50]
            eps_values=[0.15, 0.17, 0.2, 0.22, 0.25]
            if config.dim == 1:
                plot_epsilon_sweep(arg, eps_values=eps_values,
                                  filename=f'{arg}_epsilon_sweep.png', t_final=200)
            else:
                plot_epsilon_sweep(arg, eps_values=eps_values,
                                  filename=f'{arg}_epsilon_sweep.png', t_final=200)
        
        else:
            print(f"Unknown argument: {arg}")
            print("Usage: python analysis.py [potential_name|sweep|list]")
    
    else:
        # Default: 1D double well
        print("Running default analysis: 1D Double Well")
        print("Use 'python analysis.py list' to see available potentials")
        print("Use 'python analysis.py muller_brown' for 2D Müller-Brown")
        print()
        
        config = Config('double_well_1d')
        results = run_analysis(config)
        generate_all_plots(results, prefix='double_well_1d')
        
        # Epsilon sweep
        print("\n" + "="*70)
        print("Running epsilon sweep...")
        print("="*70)
        plot_epsilon_sweep('double_well_1d', 
                          eps_values=[0.20, 0.25, 0.30, 0.35, 0.40],
                          filename='double_well_1d_epsilon_sweep.png')
