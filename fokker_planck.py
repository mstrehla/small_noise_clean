"""
Fokker-Planck solvers for 1D and 2D potentials using Crank-Nicolson scheme.

Solves: ∂_t p = ε Δp + ∇·(p ∇V)
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, eye, diags
from scipy.sparse.linalg import spsolve
from numpy.typing import NDArray
from potentials import Potential1D, Potential2D


class FokkerPlanckSolver1D:
    """1D Fokker-Planck solver using Crank-Nicolson."""
    
    def __init__(self, potential: Potential1D, x_range: tuple[float, float],
                 nx: int, epsilon: float):
        """
        Parameters
        ----------
        potential : Potential1D
            The potential
        x_range : tuple
            Domain (x_min, x_max)
        nx : int
            Number of grid points
        epsilon : float
            Noise strength / temperature
        """
        self.potential = potential
        self.epsilon = epsilon
        self.nx = nx
        
        self.x = np.linspace(x_range[0], x_range[1], nx)
        self.dx = self.x[1] - self.x[0]
        
        self.V_grid = potential.V(self.x)
        self._compute_derivatives()
        self._build_operator()
    
    def _compute_derivatives(self):
        """Precompute V' on the grid."""
        self.dV = np.array([self.potential.dV(xi) for xi in self.x])
    
    def _build_operator(self):
        """
        Build the FP operator L*.
        
        L* p = ε ∂²p/∂x² + ∂(V' p)/∂x
             = ε p_xx + V' p_x + V'' p
        """
        dx = self.dx
        eps = self.epsilon
        n = self.nx
        
        L = lil_matrix((n, n))
        
        for i in range(n):
            # Compute V'' at this point
            if 0 < i < n-1:
                d2V = (self.dV[i+1] - self.dV[i-1]) / (2*dx)
            else:
                d2V = 0.0
            
            # Diagonal
            L[i, i] = -2*eps/dx**2 + d2V
            
            # Off-diagonal: diffusion + drift
            if i > 0:
                L[i, i-1] = eps/dx**2 - self.dV[i]/(2*dx)
            if i < n-1:
                L[i, i+1] = eps/dx**2 + self.dV[i]/(2*dx)
        
        self.L = csr_matrix(L)
    
    def set_initial_condition(self, p0: NDArray | str, **kwargs):
        """
        Set initial condition.
        
        Options:
            'gaussian': Gaussian at kwargs['center'] with kwargs['sigma']
            'equilibrium': Gibbs measure exp(-V/ε)
            'delta': Delta at kwargs['center']
            ndarray: Direct specification
        """
        if isinstance(p0, np.ndarray):
            self.p = p0.copy()
        elif p0 == 'gaussian':
            center = kwargs.get('center', 0.0)
            sigma = kwargs.get('sigma', 0.1)
            self.p = np.exp(-(self.x - center)**2 / (2*sigma**2))
            self.p /= np.sum(self.p) * self.dx
        elif p0 == 'equilibrium':
            self.p = np.exp(-self.V_grid / self.epsilon)
            self.p /= np.sum(self.p) * self.dx
        elif p0 == 'delta':
            center = kwargs.get('center', 0.0)
            i_c = np.argmin(np.abs(self.x - center))
            self.p = np.zeros(self.nx)
            self.p[i_c] = 1.0 / self.dx
        else:
            raise ValueError(f"Unknown initial condition: {p0}")
        
        self.t = 0.0
    
    def step(self, dt: float):
        """Advance one step using Crank-Nicolson."""
        I = eye(self.nx, format='csr')
        A = I - (dt/2) * self.L
        B = I + (dt/2) * self.L
        
        rhs = B @ self.p
        self.p = spsolve(A, rhs)
        
        # Ensure non-negativity and normalize
        self.p = np.maximum(self.p, 0)
        mass = np.sum(self.p) * self.dx
        if mass > 0:
            self.p /= mass
        
        self.t += dt
    
    def evolve(self, t_final: float, dt: float, save_every: int = 1) -> dict:
        """Evolve to t_final, saving snapshots."""
        n_steps = int(t_final / dt)
        times = [self.t]
        densities = [self.p.copy()]
        
        for step in range(n_steps):
            self.step(dt)
            if (step + 1) % save_every == 0:
                times.append(self.t)
                densities.append(self.p.copy())
        
        return {'times': np.array(times), 'densities': densities}
    
    def get_density(self) -> NDArray:
        """Return current density."""
        return self.p.copy()
    
    def compute_basin_masses(self, minima_positions: list[float]) -> NDArray:
        """Compute mass in each basin (Voronoi partition)."""
        n_basins = len(minima_positions)
        masses = np.zeros(n_basins)
        
        for i, xi in enumerate(self.x):
            dists = [np.abs(xi - m) for m in minima_positions]
            basin = np.argmin(dists)
            masses[basin] += self.p[i] * self.dx
        
        return masses


class FokkerPlanckSolver2D:
    """2D Fokker-Planck solver using Crank-Nicolson."""
    
    def __init__(self, potential: Potential2D, 
                 x_range: tuple[float, float], y_range: tuple[float, float],
                 nx: int, ny: int, epsilon: float):
        """
        Parameters
        ----------
        potential : Potential2D
            The potential
        x_range, y_range : tuple
            Domain boundaries
        nx, ny : int
            Grid points in each direction
        epsilon : float
            Noise strength / temperature
        """
        self.potential = potential
        self.epsilon = epsilon
        self.nx, self.ny = nx, ny
        self.n_dof = nx * ny
        
        self.x = np.linspace(x_range[0], x_range[1], nx)
        self.y = np.linspace(y_range[0], y_range[1], ny)
        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]
        
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')
        self.V_grid = potential.V(self.X, self.Y)
        
        self._compute_gradient_field()
        self._build_operator()
    
    def _compute_gradient_field(self):
        """Precompute ∇V on the grid."""
        self.dVdx = np.zeros((self.nx, self.ny))
        self.dVdy = np.zeros((self.nx, self.ny))
        
        for i in range(self.nx):
            for j in range(self.ny):
                grad = self.potential.grad_V(self.x[i], self.y[j])
                self.dVdx[i, j] = grad[0]
                self.dVdy[i, j] = grad[1]
    
    def _idx(self, i: int, j: int) -> int:
        """Convert 2D index to 1D."""
        return i * self.ny + j
    
    def _build_operator(self):
        """Build the FP operator L*."""
        dx, dy = self.dx, self.dy
        eps = self.epsilon
        n = self.n_dof
        
        L = lil_matrix((n, n))
        
        for i in range(self.nx):
            for j in range(self.ny):
                k = self._idx(i, j)
                
                im, ip = max(i-1, 0), min(i+1, self.nx-1)
                jm, jp = max(j-1, 0), min(j+1, self.ny-1)
                
                dVx = self.dVdx[i, j]
                dVy = self.dVdy[i, j]
                
                # Approximate ΔV
                d2Vdx2 = (self.dVdx[ip, j] - self.dVdx[im, j]) / (2*dx) if 0 < i < self.nx-1 else 0.0
                d2Vdy2 = (self.dVdy[i, jp] - self.dVdy[i, jm]) / (2*dy) if 0 < j < self.ny-1 else 0.0
                laplacian_V = d2Vdx2 + d2Vdy2
                
                L[k, k] = -2*eps*(1/dx**2 + 1/dy**2) + laplacian_V
                
                if i > 0:
                    L[k, self._idx(im, j)] = eps/dx**2 - dVx/(2*dx)
                if i < self.nx - 1:
                    L[k, self._idx(ip, j)] = eps/dx**2 + dVx/(2*dx)
                if j > 0:
                    L[k, self._idx(i, jm)] = eps/dy**2 - dVy/(2*dy)
                if j < self.ny - 1:
                    L[k, self._idx(i, jp)] = eps/dy**2 + dVy/(2*dy)
        
        self.L = csr_matrix(L)
    
    def set_initial_condition(self, p0: NDArray | str, **kwargs):
        """Set initial condition."""
        if isinstance(p0, np.ndarray):
            self.p = p0.flatten()
        elif p0 == 'gaussian':
            center = kwargs.get('center', [0, 0])
            sigma = kwargs.get('sigma', 0.1)
            p_grid = np.exp(-((self.X - center[0])**2 + (self.Y - center[1])**2) / (2*sigma**2))
            p_grid /= np.sum(p_grid) * self.dx * self.dy
            self.p = p_grid.flatten()
        elif p0 == 'equilibrium':
            p_grid = np.exp(-self.V_grid / self.epsilon)
            p_grid /= np.sum(p_grid) * self.dx * self.dy
            self.p = p_grid.flatten()
        elif p0 == 'delta':
            center = kwargs.get('center', [0, 0])
            i_c = np.argmin(np.abs(self.x - center[0]))
            j_c = np.argmin(np.abs(self.y - center[1]))
            p_grid = np.zeros((self.nx, self.ny))
            p_grid[i_c, j_c] = 1.0 / (self.dx * self.dy)
            self.p = p_grid.flatten()
        else:
            raise ValueError(f"Unknown initial condition: {p0}")
        
        self.t = 0.0
    
    def step(self, dt: float):
        """Advance one step using Crank-Nicolson."""
        I = eye(self.n_dof, format='csr')
        A = I - (dt/2) * self.L
        B = I + (dt/2) * self.L
        
        rhs = B @ self.p
        self.p = spsolve(A, rhs)
        
        self.p = np.maximum(self.p, 0)
        mass = np.sum(self.p) * self.dx * self.dy
        if mass > 0:
            self.p /= mass
        
        self.t += dt
    
    def evolve(self, t_final: float, dt: float, save_every: int = 1) -> dict:
        """Evolve to t_final, saving snapshots."""
        n_steps = int(t_final / dt)
        times = [self.t]
        densities = [self.p.reshape(self.nx, self.ny).copy()]
        
        for step in range(n_steps):
            self.step(dt)
            if (step + 1) % save_every == 0:
                times.append(self.t)
                densities.append(self.p.reshape(self.nx, self.ny).copy())
        
        return {'times': np.array(times), 'densities': densities}
    
    def get_density(self) -> NDArray:
        """Return current density as 2D array."""
        return self.p.reshape(self.nx, self.ny)
    
    def compute_basin_masses(self, minima_positions: list[NDArray]) -> NDArray:
        """Compute mass in each basin."""
        n_basins = len(minima_positions)
        masses = np.zeros(n_basins)
        p_2d = self.get_density()
        
        for i in range(self.nx):
            for j in range(self.ny):
                pos = np.array([self.x[i], self.y[j]])
                dists = [np.linalg.norm(pos - m) for m in minima_positions]
                basin = np.argmin(dists)
                masses[basin] += p_2d[i, j] * self.dx * self.dy
        
        return masses


# =============================================================================
# Unified Interface
# =============================================================================

def create_fp_solver(potential, epsilon: float, nx: int, ny: int = None,
                     x_range: tuple = None, y_range: tuple = None):
    """
    Create appropriate FP solver for the potential.
    
    Parameters
    ----------
    potential : Potential1D or Potential2D
    epsilon : float
    nx : int
        Grid points in x (and only dimension for 1D)
    ny : int, optional
        Grid points in y (2D only)
    x_range, y_range : tuple, optional
        Override default domain
    """
    if potential.dim == 1:
        if x_range is None:
            x_range = potential.default_domain
        return FokkerPlanckSolver1D(potential, x_range, nx, epsilon)
    else:
        if x_range is None or y_range is None:
            x_range, y_range = potential.default_domain
        if ny is None:
            ny = nx
        return FokkerPlanckSolver2D(potential, x_range, y_range, nx, ny, epsilon)


if __name__ == "__main__":
    from potentials import get_potential
    import matplotlib.pyplot as plt
    
    # Test 1D
    print("Testing 1D FP solver...")
    pot1d = get_potential('double_well_1d')
    solver1d = create_fp_solver(pot1d, epsilon=0.3, nx=200)
    solver1d.set_initial_condition('gaussian', center=-1.0, sigma=0.2)
    result1d = solver1d.evolve(t_final=2.0, dt=0.001, save_every=100)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    for i in [0, len(result1d['times'])//2, -1]:
        ax.plot(solver1d.x, result1d['densities'][i], 
               label=f"t={result1d['times'][i]:.2f}")
    ax.set_xlabel('x')
    ax.set_ylabel('p(x,t)')
    ax.set_title('1D FP Evolution')
    ax.legend()
    plt.savefig('fp_1d_test.png', dpi=150)
    print("Saved fp_1d_test.png")
    
    # Test 2D
    print("Testing 2D FP solver...")
    pot2d = get_potential('muller_brown')
    solver2d = create_fp_solver(pot2d, epsilon=0.3, nx=60, ny=60)
    solver2d.set_initial_condition('gaussian', center=[-0.05, 0.47], sigma=0.15)
    result2d = solver2d.evolve(t_final=1.0, dt=0.001, save_every=100)
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, i in zip(axes, [0, len(result2d['times'])//2, -1]):
        c = ax.contourf(solver2d.X, solver2d.Y, result2d['densities'][i], 
                       levels=30, cmap='hot')
        ax.set_title(f"t={result2d['times'][i]:.2f}")
    plt.savefig('fp_2d_test.png', dpi=150)
    print("Saved fp_2d_test.png")
