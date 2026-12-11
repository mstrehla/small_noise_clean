"""
Hidden Markov Model with Gaussian emissions for metastable diffusions.

Works for both 1D and 2D potentials.

The HMM marginal density is:
    p_t(x) = sum_i alpha_i(t) * mu_i(x)

where:
    - alpha(t) = alpha_0 @ exp(t*Q)  (state occupation probabilities)
    - mu_i(x) = N(m_i, Sigma_i)      (local equilibrium Gaussians)
    - Sigma_i = epsilon * H_i^{-1}   (covariance from OU at minimum i)
"""

import numpy as np
from scipy.linalg import expm
from scipy.stats import norm, multivariate_normal
from scipy.optimize import minimize
from numpy.typing import NDArray


class HMMModel:
    """HMM model for metastable diffusions with Gaussian emissions."""
    
    def __init__(self, minima: list[dict], epsilon: float, dim: int,
                 Q: NDArray = None, time_dependent_cov: bool = False):
        """
        Parameters
        ----------
        minima : list of dicts
            Each dict has:
                1D: 'position' (float), 'curvature' (float)
                2D: 'position' (ndarray), 'hessian' (2x2 ndarray)
        epsilon : float
            Noise strength / temperature
        dim : int
            Dimension (1 or 2)
        Q : ndarray, optional
            Rate matrix. If None, must be set later.
        time_dependent_cov : bool
            If True, use time-dependent covariances that start at 0 (delta IC)
            and relax to equilibrium: Σ(t) = Σ_eq * (1 - exp(-2Ht))
            If False, use fixed equilibrium covariances (standard).
        """
        self.minima = minima
        self.n_states = len(minima)
        self.epsilon = epsilon
        self.dim = dim
        self.Q = Q
        self.time_dependent_cov = time_dependent_cov
        
        if dim == 1:
            self.centers = [m['position'] for m in minima]
            self.curvatures = [m['curvature'] for m in minima]
            # Equilibrium variance = epsilon / curvature
            self.variances_eq = [epsilon / m['curvature'] for m in minima]
            
            if not time_dependent_cov:
                self.gaussians = [
                    norm(loc=self.centers[i], scale=np.sqrt(self.variances_eq[i]))
                    for i in range(self.n_states)
                ]
        else:
            self.centers = [m['position'] for m in minima]
            self.hessians = [m['hessian'] for m in minima]
            # Equilibrium covariance = epsilon * H^{-1}
            self.covariances_eq = [epsilon * np.linalg.inv(m['hessian']) for m in minima]
            
            if not time_dependent_cov:
                self.gaussians = [
                    multivariate_normal(mean=self.centers[i], cov=self.covariances_eq[i])
                    for i in range(self.n_states)
                ]
    
    def set_rate_matrix(self, Q: NDArray):
        """Set the rate matrix Q."""
        self.Q = Q.copy()
        for i in range(self.n_states):
            self.Q[i, i] = -np.sum(self.Q[i, :]) + self.Q[i, i]
    
    def state_evolution(self, alpha0: NDArray, t: float) -> NDArray:
        """Evolve state distribution: alpha(t) = alpha_0 @ exp(t*Q)"""
        return alpha0 @ expm(t * self.Q)
    
    def _get_variance_1d(self, state: int, t: float) -> float:
        """Get variance for state at time t (1D)."""
        if not self.time_dependent_cov:
            return self.variances_eq[state]
        
        # OU relaxation: σ²(t) = σ²_eq * (1 - exp(-2Ht))
        H = self.curvatures[state]
        relaxation = 1.0 - np.exp(-2 * H * t)
        # Avoid zero variance at t=0 (use small regularization)
        relaxation = max(relaxation, 1e-12)
        return self.variances_eq[state] * relaxation
    
    def _get_covariance_2d(self, state: int, t: float) -> NDArray:
        """Get covariance matrix for state at time t (2D)."""
        if not self.time_dependent_cov:
            return self.covariances_eq[state]
        
        # OU relaxation: Σ(t) = Σ_eq * (I - exp(-2Ht))
        # For matrix exponential: exp(-2Ht) where H is Hessian
        H = self.hessians[state]
        exp_2Ht = expm(-2 * H * t)
        relaxation = np.eye(2) - exp_2Ht
        
        # Regularize to avoid singular covariance at t=0
        min_eig = np.min(np.linalg.eigvalsh(relaxation))
        if min_eig < 1e-6:
            relaxation = relaxation + (1e-6 - min_eig) * np.eye(2)
        
        return self.covariances_eq[state] @ relaxation
    
    def emission_density_1d(self, x: NDArray, t: float = None) -> NDArray:
        """Evaluate emission densities mu_i(x) on a 1D grid."""
        if not self.time_dependent_cov:
            return np.array([g.pdf(x) for g in self.gaussians])
        
        # Time-dependent: compute Gaussians with time-dependent variance
        densities = []
        for i in range(self.n_states):
            var_t = self._get_variance_1d(i, t)
            g = norm(loc=self.centers[i], scale=np.sqrt(var_t))
            densities.append(g.pdf(x))
        return np.array(densities)
    
    def emission_density_2d(self, X: NDArray, Y: NDArray, t: float = None) -> NDArray:
        """Evaluate emission densities mu_i(x,y) on a 2D grid."""
        pos = np.stack([X.ravel(), Y.ravel()], axis=-1)
        
        if not self.time_dependent_cov:
            densities = np.array([g.pdf(pos) for g in self.gaussians])
        else:
            # Time-dependent: compute Gaussians with time-dependent covariance
            densities = []
            for i in range(self.n_states):
                cov_t = self._get_covariance_2d(i, t)
                g = multivariate_normal(mean=self.centers[i], cov=cov_t)
                densities.append(g.pdf(pos))
            densities = np.array(densities)
        
        return densities.reshape(self.n_states, *X.shape)
    
    def marginal_density_1d(self, alpha: NDArray, x: NDArray, t: float = None) -> NDArray:
        """Compute marginal p(x) = sum_i alpha_i * mu_i(x) for 1D."""
        mu = self.emission_density_1d(x, t)
        return np.einsum('i,ij->j', alpha, mu)
    
    def marginal_density_2d(self, alpha: NDArray, X: NDArray, Y: NDArray, t: float = None) -> NDArray:
        """Compute marginal p(x,y) = sum_i alpha_i * mu_i(x,y) for 2D."""
        mu = self.emission_density_2d(X, Y, t)
        return np.einsum('i,ijk->jk', alpha, mu)
    
    def marginal_at_time(self, alpha0: NDArray, t: float, *grid) -> NDArray:
        """
        Compute marginal density at time t.
        
        For 1D: marginal_at_time(alpha0, t, x)
        For 2D: marginal_at_time(alpha0, t, X, Y)
        """
        alpha_t = self.state_evolution(alpha0, t)
        if self.dim == 1:
            return self.marginal_density_1d(alpha_t, grid[0], t)
        else:
            return self.marginal_density_2d(alpha_t, grid[0], grid[1], t)


def relative_entropy(p: NDArray, q: NDArray, dV: float, eps: float = 1e-15) -> float:
    """
    Compute KL divergence D(p || q) = integral p log(p/q) dx
    
    Parameters
    ----------
    p, q : ndarray
        Density arrays (same shape)
    dV : float
        Volume element (dx for 1D, dx*dy for 2D)
    """
    p_sum = np.sum(p) * dV
    q_sum = np.sum(q) * dV
    
    if p_sum < eps or q_sum < eps:
        return np.inf
    
    p_norm = p / p_sum
    q_norm = q / q_sum
    
    mask = (p_norm > eps) & (q_norm > eps)
    
    if not np.any(mask):
        return np.inf
    
    integrand = np.zeros_like(p)
    integrand[mask] = p_norm[mask] * np.log(p_norm[mask] / q_norm[mask])
    
    bad_mask = (p_norm > eps) & (q_norm <= eps)
    if np.any(bad_mask):
        integrand[bad_mask] = p_norm[bad_mask] * 20
    
    result = np.sum(integrand) * dV
    return max(result, 0.0)


def _params_to_Q(params: NDArray, n: int) -> NDArray:
    """Convert flat log-rate parameters to rate matrix."""
    Q = np.zeros((n, n))
    idx = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                Q[i, j] = np.exp(np.clip(params[idx], -20, 10))
                idx += 1
    for i in range(n):
        Q[i, i] = -np.sum(Q[i, :])
    return Q


def _Q_to_params(Q: NDArray) -> NDArray:
    """Convert rate matrix to flat log-rate parameters."""
    n = Q.shape[0]
    params = []
    for i in range(n):
        for j in range(n):
            if i != j:
                params.append(np.log(np.clip(Q[i, j], 1e-20, 1e10)))
    return np.array(params)


def optimize_rate_matrix_kl(
    hmm: HMMModel,
    fp_solver,
    alpha0: NDArray,
    t_points: NDArray,
    fp_densities: list[NDArray],
    Q_init: NDArray = None,
    verbose: bool = True,
    force_symmetric: bool = False
) -> dict:
    """
    Optimize Q by minimizing total relative entropy D(p_HMM || q_FP).
    
    Objective: D_total = Σ_j D(p_HMM(·,t_j) || q_FP(·,t_j))
    
    Parameters
    ----------
    force_symmetric : bool
        If True and n_states=2, optimize a single rate (symmetric Q).
    """
    n = hmm.n_states
    dim = hmm.dim
    
    if dim == 1:
        x = fp_solver.x
        dx = fp_solver.dx
    else:
        X, Y = fp_solver.X, fp_solver.Y
        dx = fp_solver.dx * fp_solver.dy
    
    # Special case: symmetric 2-state system
    if force_symmetric and n == 2:
        from scipy.stats import norm
        
        # Get emission parameters
        centers = [m['position'] for m in hmm.minima]
        sigmas = [np.sqrt(hmm.epsilon / m['curvature']) for m in hmm.minima]
        
        def objective(gamma):
            if gamma <= 0:
                return 1e10
            Q = np.array([[-gamma, gamma], [gamma, -gamma]])
            
            D_total = 0.0
            for t, q_fp in zip(t_points, fp_densities):
                if t == 0:
                    continue
                
                # β(t) = π_0 @ exp(tQ)
                beta_t = alpha0 @ expm(t * Q)
                
                # p_HMM(x,t) = Σ_k β_k(t) N(x; x_k, σ_k)
                p_hmm = beta_t[0] * norm.pdf(x, centers[0], sigmas[0]) + \
                        beta_t[1] * norm.pdf(x, centers[1], sigmas[1])
                
                # D(p_HMM || q_FP)
                D = relative_entropy(p_hmm, q_fp, dx)
                if np.isfinite(D):
                    D_total += D
            
            return D_total
        
        # Get initial guess from Q_init
        if Q_init is not None:
            gamma_init = (np.abs(Q_init[0,1]) + np.abs(Q_init[1,0])) / 2
        else:
            gamma_init = 0.1
        
        if verbose:
            print(f"  Optimizing symmetric rate (single parameter)...")
            print(f"  Initial γ = {gamma_init:.6f}")
        
        # Use bounded scalar optimization
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(
            objective, 
            bounds=(1e-12, 2), # bounds=(gamma_init * 0.1, gamma_init * 3.0),
            method='bounded'
        )
        
        gamma_opt = result.x
        Q_opt = np.array([[-gamma_opt, gamma_opt], [gamma_opt, -gamma_opt]])
        
        if verbose:
            print(f"  Optimal γ = {gamma_opt:.6f}")
            print(f"  Final D_total = {result.fun:.4f}")
        
        return {'Q_opt': Q_opt, 'history': [], 'result': result}
    
    # General case: optimize all off-diagonal elements
    def objective(params):
        Q = _params_to_Q(params, n)
        hmm.set_rate_matrix(Q)
        total = 0.0
        for t, q_t in zip(t_points, fp_densities):
            if t == 0:
                continue
            if dim == 1:
                p_t = hmm.marginal_at_time(alpha0, t, x)
            else:
                p_t = hmm.marginal_at_time(alpha0, t, X, Y)
            d = relative_entropy(p_t, q_t, dx)
            if np.isfinite(d):
                total += d
        return total
    
    if Q_init is None:
        Q_init = 0.1 * (np.ones((n, n)) - n * np.eye(n))
    
    params_init = _Q_to_params(Q_init)
    
    if verbose:
        print("  Optimizing rate matrix (relative entropy)...")
    
    history = []
    def callback(params):
        history.append(objective(params))
        if verbose and len(history) % 20 == 0:
            print(f"    Iter {len(history)}: D = {history[-1]:.4f}")
    
    result = minimize(objective, params_init, method='L-BFGS-B',
                      callback=callback, options={'maxiter': 500, 'ftol': 1e-10})
    
    Q_opt = _params_to_Q(result.x, n)
    
    if verbose:
        print(f"    Final D = {result.fun:.4f}, iterations = {result.nit}")
    
    return {'Q_opt': Q_opt, 'history': history, 'result': result}


def optimize_rate_matrix_mass_based(
    hmm: HMMModel,
    fp_solver,
    alpha0: NDArray,
    t_points: NDArray,
    fp_densities: list[NDArray],
    Q_init: NDArray = None,
    verbose: bool = True
) -> dict:
    """
    Optimize Q by matching basin masses.
    """
    n = hmm.n_states
    dim = hmm.dim
    
    if dim == 1:
        dV = fp_solver.dx
        minima_pos = [m['position'] for m in hmm.minima]
    else:
        dV = fp_solver.dx * fp_solver.dy
        minima_pos = [m['position'] for m in hmm.minima]
    
    # Precompute FP basin masses
    fp_masses = []
    for q_t in fp_densities:
        if dim == 1:
            masses = np.zeros(n)
            for i, xi in enumerate(fp_solver.x):
                dists = [np.abs(xi - m) for m in minima_pos]
                basin = np.argmin(dists)
                masses[basin] += q_t[i] * dV
        else:
            masses = np.zeros(n)
            for i in range(fp_solver.nx):
                for j in range(fp_solver.ny):
                    pos = np.array([fp_solver.x[i], fp_solver.y[j]])
                    dists = [np.linalg.norm(pos - m) for m in minima_pos]
                    basin = np.argmin(dists)
                    masses[basin] += q_t[i, j] * dV
        fp_masses.append(masses)
    fp_masses = np.array(fp_masses)
    
    def objective(params):
        Q = _params_to_Q(params, n)
        error = 0.0
        for k, t in enumerate(t_points):
            if t == 0:
                continue
            alpha_t = alpha0 @ expm(t * Q)
            error += np.sum((alpha_t - fp_masses[k])**2)
        return error
    
    if Q_init is None:
        Q_init = 0.1 * (np.ones((n, n)) - n * np.eye(n))
    
    params_init = _Q_to_params(Q_init)
    
    if verbose:
        print("  Optimizing rate matrix (mass-based)...")
    
    history = []
    def callback(params):
        history.append(objective(params))
        if verbose and len(history) % 20 == 0:
            print(f"    Iter {len(history)}: error = {history[-1]:.6e}")
    
    result = minimize(objective, params_init, method='L-BFGS-B',
                      callback=callback, options={'maxiter': 500, 'ftol': 1e-12})
    
    Q_opt = _params_to_Q(result.x, n)
    
    if verbose:
        print(f"    Final error = {result.fun:.6e}, iterations = {result.nit}")
    
    return {'Q_opt': Q_opt, 'history': history, 'fp_masses': fp_masses, 'result': result}
