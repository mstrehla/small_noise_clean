"""
Critical point finding and Kramers rate computation for 1D and 2D potentials.
"""

import numpy as np
from scipy.optimize import minimize, brentq
from numpy.typing import NDArray
from potentials import Potential1D, Potential2D


# =============================================================================
# 1D Critical Points and Kramers Rates
# =============================================================================

def find_critical_points_1d(potential: Potential1D, n_search: int = 50) -> dict:
    """
    Find minima and maxima (saddles) of a 1D potential.
    
    Returns dict with:
        'minima': list of {'position': x, 'energy': V(x), 'curvature': V''(x)}
        'saddles': list of {'position': x, 'energy': V(x), 'curvature': V''(x)}
    """
    x_min, x_max = potential.default_domain
    
    # Search for critical points
    critical_points = []
    search_points = np.linspace(x_min, x_max, n_search)
    
    for x0 in search_points:
        # Minimize |V'(x)|²
        result = minimize(
            lambda x: potential.dV(x[0])**2,
            [x0], method='L-BFGS-B',
            bounds=[(x_min, x_max)],
            options={'ftol': 1e-12}
        )
        x_crit = result.x[0]
        
        if np.abs(potential.dV(x_crit)) < 1e-6:
            # Check if this is a new critical point
            is_new = True
            for cp in critical_points:
                if np.abs(cp['position'] - x_crit) < 1e-4:
                    is_new = False
                    break
            
            if is_new:
                d2V = potential.d2V(x_crit)
                critical_points.append({
                    'position': x_crit,
                    'energy': potential.V(np.array([x_crit]))[0],
                    'curvature': d2V,
                    'type': 'minimum' if d2V > 0 else 'maximum'
                })
    
    # Separate minima and saddles (maxima in 1D)
    minima = sorted([cp for cp in critical_points if cp['type'] == 'minimum'],
                   key=lambda m: m['energy'])
    saddles = sorted([cp for cp in critical_points if cp['type'] == 'maximum'],
                    key=lambda s: s['energy'])
    
    return {'minima': minima, 'saddles': saddles}


def get_transition_topology_1d(minima: list[dict], saddles: list[dict]) -> list[tuple]:
    """
    Determine which minima are connected by which saddles in 1D.
    
    In 1D, saddles connect adjacent minima (sorted by position).
    
    Returns list of (min_i, min_j, saddle_idx) tuples.
    """
    # Sort minima by position
    min_positions = [(i, m['position']) for i, m in enumerate(minima)]
    min_positions.sort(key=lambda x: x[1])
    
    transitions = []
    
    for s_idx, saddle in enumerate(saddles):
        s_pos = saddle['position']
        
        # Find which two minima this saddle is between
        left_min = None
        right_min = None
        
        for i, (min_idx, min_pos) in enumerate(min_positions):
            if min_pos < s_pos:
                left_min = min_idx
            elif min_pos > s_pos and right_min is None:
                right_min = min_idx
                break
        
        if left_min is not None and right_min is not None:
            i, j = min(left_min, right_min), max(left_min, right_min)
            transitions.append((i, j, s_idx))
    
    return transitions


def compute_kramers_rates_1d(minima: list[dict], saddles: list[dict], 
                             epsilon: float) -> NDArray:
    """
    Compute Kramers escape rates for 1D potential.
    
    For 1D overdamped Langevin, the rate i -> j through saddle s is:
    
        k_{ij} = (ω_i * ω_s) / (2π) * exp(-ΔV/ε)
    
    where ω_i = sqrt(V''(x_i)) and ω_s = sqrt(|V''(x_s)|)
    
    Returns n x n rate matrix Q.
    """
    n = len(minima)
    Q = np.zeros((n, n))
    
    transitions = get_transition_topology_1d(minima, saddles)
    
    for i, j, s_idx in transitions:
        min_i, min_j = minima[i], minima[j]
        saddle = saddles[s_idx]
        
        # Frequencies
        omega_i = np.sqrt(np.abs(min_i['curvature']))
        omega_j = np.sqrt(np.abs(min_j['curvature']))
        omega_s = np.sqrt(np.abs(saddle['curvature']))
        
        # Barrier heights
        Delta_V_ij = saddle['energy'] - min_i['energy']
        Delta_V_ji = saddle['energy'] - min_j['energy']
        
        # Kramers prefactor
        prefactor_ij = (omega_i * omega_s) / (2 * np.pi)
        prefactor_ji = (omega_j * omega_s) / (2 * np.pi)
        
        Q[i, j] = prefactor_ij * np.exp(-Delta_V_ij / epsilon)
        Q[j, i] = prefactor_ji * np.exp(-Delta_V_ji / epsilon)
    
    # Diagonal: ensure rows sum to zero
    for i in range(n):
        Q[i, i] = -np.sum(Q[i, :])
    
    return Q


# =============================================================================
# 2D Critical Points and Kramers Rates
# =============================================================================

def find_critical_points_2d(potential: Potential2D, 
                            initial_guesses: list[NDArray] = None) -> dict:
    """
    Find minima and saddles of a 2D potential.
    
    Parameters:
        potential: 2D potential object
        initial_guesses: List of initial guess positions. If None, uses a grid.
    
    Returns dict with:
        'minima': list of {'position', 'energy', 'hessian', 'eigenvalues'}
        'saddles': list of {'position', 'energy', 'hessian', 'eigenvalues'}
    """
    x_range, y_range = potential.default_domain
    
    if initial_guesses is None:
        # Create a grid of initial guesses
        nx, ny = 5, 5
        x_pts = np.linspace(x_range[0] + 0.1, x_range[1] - 0.1, nx)
        y_pts = np.linspace(y_range[0] + 0.1, y_range[1] - 0.1, ny)
        initial_guesses = [np.array([x, y]) for x in x_pts for y in y_pts]
    
    critical_points = []
    
    for x0 in initial_guesses:
        # Minimize |∇V|²
        result = minimize(
            lambda xy: np.sum(potential.grad_V(xy[0], xy[1])**2),
            x0, method='L-BFGS-B',
            options={'ftol': 1e-12}
        )
        pos = result.x
        
        grad = potential.grad_V(pos[0], pos[1])
        if np.linalg.norm(grad) < 1e-5:
            # Check if new
            is_new = True
            for cp in critical_points:
                if np.linalg.norm(cp['position'] - pos) < 1e-4:
                    is_new = False
                    break
            
            if is_new:
                H = potential.hessian_V(pos[0], pos[1])
                eigs = np.linalg.eigvalsh(H)
                
                if eigs[0] > 0:
                    cp_type = 'minimum'
                elif eigs[0] < 0 < eigs[1]:
                    cp_type = 'saddle'
                else:
                    cp_type = 'maximum'
                
                # Compute energy
                x_arr = np.array([pos[0]])
                y_arr = np.array([pos[1]])
                energy = potential.V(x_arr, y_arr)[0]
                
                critical_points.append({
                    'position': pos,
                    'energy': energy,
                    'hessian': H,
                    'eigenvalues': eigs,
                    'type': cp_type
                })
    
    minima = sorted([cp for cp in critical_points if cp['type'] == 'minimum'],
                   key=lambda m: m['energy'])
    saddles = sorted([cp for cp in critical_points if cp['type'] == 'saddle'],
                    key=lambda s: s['energy'])
    
    return {'minima': minima, 'saddles': saddles}


def get_transition_topology_2d(minima: list[dict], saddles: list[dict]) -> list[tuple]:
    """
    Determine which minima are connected by which saddles in 2D.
    Uses proximity - each saddle connects its two nearest minima.
    """
    transitions = []
    
    for s_idx, saddle in enumerate(saddles):
        dists = [np.linalg.norm(saddle['position'] - m['position']) for m in minima]
        sorted_idx = np.argsort(dists)
        i, j = int(sorted_idx[0]), int(sorted_idx[1])
        if i > j:
            i, j = j, i
        transitions.append((i, j, s_idx))
    
    return transitions


def compute_kramers_rates_2d(minima: list[dict], saddles: list[dict],
                             epsilon: float) -> NDArray:
    """
    Compute Kramers escape rates for 2D potential using Eyring-Kramers formula.
    
    k_{ij} = sqrt(det H_i) * sqrt(|λ^-|) / (2π * sqrt(λ^+)) * exp(-ΔV/ε)
    
    Returns n x n rate matrix Q.
    """
    n = len(minima)
    Q = np.zeros((n, n))
    
    transitions = get_transition_topology_2d(minima, saddles)
    
    for i, j, s_idx in transitions:
        min_i, min_j = minima[i], minima[j]
        saddle = saddles[s_idx]
        
        omega_i = np.sqrt(np.abs(np.linalg.det(min_i['hessian'])))
        omega_j = np.sqrt(np.abs(np.linalg.det(min_j['hessian'])))
        
        lambda_unstable = np.abs(saddle['eigenvalues'][0])
        lambda_stable = saddle['eigenvalues'][1]
        
        Delta_V_ij = saddle['energy'] - min_i['energy']
        Delta_V_ji = saddle['energy'] - min_j['energy']
        
        prefactor_ij = (omega_i * np.sqrt(lambda_unstable)) / (2 * np.pi * np.sqrt(lambda_stable))
        prefactor_ji = (omega_j * np.sqrt(lambda_unstable)) / (2 * np.pi * np.sqrt(lambda_stable))
        
        Q[i, j] = prefactor_ij * np.exp(-Delta_V_ij / epsilon)
        Q[j, i] = prefactor_ji * np.exp(-Delta_V_ji / epsilon)
    
    for i in range(n):
        Q[i, i] = -np.sum(Q[i, :])
    
    return Q


# =============================================================================
# Unified Interface
# =============================================================================

def find_critical_points(potential, **kwargs) -> dict:
    """Find critical points for either 1D or 2D potential."""
    if potential.dim == 1:
        return find_critical_points_1d(potential, **kwargs)
    else:
        return find_critical_points_2d(potential, **kwargs)


def compute_kramers_rates(potential, minima: list[dict], saddles: list[dict],
                         epsilon: float) -> NDArray:
    """Compute Kramers rates for either 1D or 2D potential."""
    if potential.dim == 1:
        return compute_kramers_rates_1d(minima, saddles, epsilon)
    else:
        return compute_kramers_rates_2d(minima, saddles, epsilon)


def get_transition_topology(potential, minima: list[dict], saddles: list[dict]) -> list[tuple]:
    """Get transition topology for either 1D or 2D potential."""
    if potential.dim == 1:
        return get_transition_topology_1d(minima, saddles)
    else:
        return get_transition_topology_2d(minima, saddles)


def print_geometry_info(potential, critical_points: dict, epsilon: float = None):
    """Print summary of critical points."""
    minima = critical_points['minima']
    saddles = critical_points['saddles']
    
    print("=" * 60)
    print(f"CRITICAL POINTS: {potential.name}")
    print("=" * 60)
    
    print(f"\nMINIMA ({len(minima)}):")
    for i, m in enumerate(minima):
        if potential.dim == 1:
            print(f"  Min {i}: x = {m['position']:.4f}, V = {m['energy']:.4f}, V'' = {m['curvature']:.4f}")
        else:
            print(f"  Min {i}: pos = ({m['position'][0]:.4f}, {m['position'][1]:.4f}), V = {m['energy']:.4f}")
    
    print(f"\nSADDLES ({len(saddles)}):")
    for i, s in enumerate(saddles):
        if potential.dim == 1:
            print(f"  Saddle {i}: x = {s['position']:.4f}, V = {s['energy']:.4f}, V'' = {s['curvature']:.4f}")
        else:
            print(f"  Saddle {i}: pos = ({s['position'][0]:.4f}, {s['position'][1]:.4f}), V = {s['energy']:.4f}")
    
    print("\nBARRIER HEIGHTS:")
    transitions = get_transition_topology(potential, minima, saddles)
    for mi, mj, si in transitions:
        dV_ij = saddles[si]['energy'] - minima[mi]['energy']
        dV_ji = saddles[si]['energy'] - minima[mj]['energy']
        print(f"  {mi} <-> {mj} via saddle {si}: ΔV = {dV_ij:.4f} / {dV_ji:.4f}")
    
    if epsilon is not None:
        print(f"\nKRAMERS TIMESCALES (ε = {epsilon}):")
        Q = compute_kramers_rates(potential, minima, saddles, epsilon)
        timescales = -1.0 / np.diag(Q)
        for i, tau in enumerate(timescales):
            print(f"  τ_{i} = {tau:.4f}")


if __name__ == "__main__":
    from potentials import get_potential
    
    # Test 1D
    print("\n" + "="*70)
    print("1D DOUBLE WELL")
    print("="*70)
    pot1d = get_potential('double_well_1d')
    cp1d = find_critical_points(pot1d)
    print_geometry_info(pot1d, cp1d, epsilon=0.3)
    
    # Test 2D
    print("\n" + "="*70)
    print("2D MÜLLER-BROWN")
    print("="*70)
    pot2d = get_potential('muller_brown')
    # Use known good initial guesses for Müller-Brown
    guesses_2d = [
        np.array([-0.55, 1.44]),
        np.array([-0.05, 0.47]),
        np.array([0.62, 0.03]),
        np.array([-0.82, 0.62]),
        np.array([0.21, 0.29]),
    ]
    cp2d = find_critical_points(pot2d, initial_guesses=guesses_2d)
    print_geometry_info(pot2d, cp2d, epsilon=0.3)
