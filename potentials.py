"""
Potential functions for metastable diffusion analysis.
Supports both 1D and 2D potentials with a unified interface.

To add a new potential:
1. Create a class inheriting from Potential1D or Potential2D
2. Implement V, grad_V, hessian_V methods
3. Add to get_potential() function
"""

import numpy as np
from numpy.typing import NDArray
from abc import ABC, abstractmethod


# =============================================================================
# Abstract Base Classes
# =============================================================================

class Potential1D(ABC):
    """Base class for 1D potentials."""
    dim = 1
    
    @abstractmethod
    def V(self, x: NDArray) -> NDArray:
        """Potential energy V(x)."""
        pass
    
    @abstractmethod
    def dV(self, x: float) -> float:
        """First derivative V'(x) at a single point."""
        pass
    
    @abstractmethod
    def d2V(self, x: float) -> float:
        """Second derivative V''(x) at a single point."""
        pass
    
    @property
    @abstractmethod
    def default_domain(self) -> tuple[float, float]:
        """Default x range for visualization."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass


class Potential2D(ABC):
    """Base class for 2D potentials."""
    dim = 2
    
    @abstractmethod
    def V(self, x: NDArray, y: NDArray) -> NDArray:
        """Potential energy V(x, y) - vectorized."""
        pass
    
    @abstractmethod
    def grad_V(self, x: float, y: float) -> NDArray:
        """Gradient [dV/dx, dV/dy] at a single point."""
        pass
    
    @abstractmethod
    def hessian_V(self, x: float, y: float) -> NDArray:
        """Hessian matrix (2x2) at a single point."""
        pass
    
    @property
    @abstractmethod
    def default_domain(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Default (x_range, y_range) for visualization."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass


# =============================================================================
# 1D Potentials
# =============================================================================

class DoubleWell1D(Potential1D):
    """
    Symmetric double well: V(x) = a * (x² - b)²
    
    Parameters:
        a: Overall scale (default 1.0)
        b: Location of minima at x = ±sqrt(b) (default 1.0)
    
    Critical points:
        - Minima at x = ±sqrt(b) with V = 0
        - Saddle (maximum) at x = 0 with V = a*b²
    """
    
    def __init__(self, a: float = 1.0, b: float = 1.0):
        self.a = a
        self.b = b
    
    @property
    def name(self) -> str:
        return f"Double Well (a={self.a}, b={self.b})"
    
    @property
    def default_domain(self) -> tuple[float, float]:
        margin = 0.5
        return (-np.sqrt(self.b) - margin, np.sqrt(self.b) + margin)
    
    def V(self, x: NDArray) -> NDArray:
        return self.a * (x**2 - self.b)**2
    
    def dV(self, x: float) -> float:
        return 4 * self.a * x * (x**2 - self.b)
    
    def d2V(self, x: float) -> float:
        return 4 * self.a * (3 * x**2 - self.b)


class SkewedDoubleWell1D(Potential1D):
    """
    Asymmetric double well: V(x) = a * (x² - b)² + c * x
    
    The linear term c*x breaks the symmetry, making one well deeper.
    
    Parameters:
        a: Overall scale (default 1.0)
        b: Base location parameter (default 1.0)
        c: Skewness / asymmetry (default 0.3)
    """
    
    def __init__(self, a: float = 1.0, b: float = 1.0, c: float = 0.3):
        self.a = a
        self.b = b
        self.c = c
    
    @property
    def name(self) -> str:
        return f"Skewed Double Well (a={self.a}, b={self.b}, c={self.c})"
    
    @property
    def default_domain(self) -> tuple[float, float]:
        return (-2.0, 2.0)
    
    def V(self, x: NDArray) -> NDArray:
        return self.a * (x**2 - self.b)**2 + self.c * x
    
    def dV(self, x: float) -> float:
        return 4 * self.a * x * (x**2 - self.b) + self.c
    
    def d2V(self, x: float) -> float:
        return 4 * self.a * (3 * x**2 - self.b)


class TripleWell1D(Potential1D):
    """
    Triple well: V(x) = a * (x² - b)² * (x² - c)
    
    Creates three wells for appropriate parameter choices.
    
    Parameters:
        a: Overall scale (default 0.5)
        b: Parameter controlling outer wells (default 2.25)
        c: Parameter controlling central well (default 0.5)
    """
    
    def __init__(self, a: float = 0.5, b: float = 2.25, c: float = 0.5):
        self.a = a
        self.b = b
        self.c = c
    
    @property
    def name(self) -> str:
        return f"Triple Well"
    
    @property
    def default_domain(self) -> tuple[float, float]:
        return (-2.5, 2.5)
    
    def V(self, x: NDArray) -> NDArray:
        return self.a * (x**2 - self.b)**2 * (x**2 - self.c)
    
    def dV(self, x: float) -> float:
        # d/dx [(x²-b)²(x²-c)] = 2x(x²-b)(x²-c) * 2 + (x²-b)² * 2x
        #                      = 2x(x²-b)[2(x²-c) + (x²-b)]
        #                      = 2x(x²-b)(3x² - 2c - b)
        return 2 * self.a * x * (x**2 - self.b) * (3*x**2 - 2*self.c - self.b)
    
    def d2V(self, x: float) -> float:
        # Numerical for simplicity
        h = 1e-5
        return (self.dV(x + h) - self.dV(x - h)) / (2 * h)


class CustomPolynomial1D(Potential1D):
    """
    Custom polynomial potential: V(x) = sum_i coeffs[i] * x^i
    
    Parameters:
        coeffs: List of coefficients [c0, c1, c2, ...] for c0 + c1*x + c2*x² + ...
        domain: (x_min, x_max) for visualization
        name: Display name
    """
    
    def __init__(self, coeffs: list[float], domain: tuple[float, float] = (-2, 2), 
                 potential_name: str = "Custom Polynomial"):
        self.coeffs = np.array(coeffs)
        self._domain = domain
        self._name = potential_name
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def default_domain(self) -> tuple[float, float]:
        return self._domain
    
    def V(self, x: NDArray) -> NDArray:
        result = np.zeros_like(x, dtype=float)
        for i, c in enumerate(self.coeffs):
            result += c * x**i
        return result
    
    def dV(self, x: float) -> float:
        result = 0.0
        for i, c in enumerate(self.coeffs[1:], start=1):
            result += i * c * x**(i-1)
        return result
    
    def d2V(self, x: float) -> float:
        result = 0.0
        for i, c in enumerate(self.coeffs[2:], start=2):
            result += i * (i-1) * c * x**(i-2)
        return result


# =============================================================================
# 2D Potentials
# =============================================================================

class MullerBrown2D(Potential2D):
    """
    Müller-Brown potential - standard 2D test case with 3 minima and 2 saddles.
    
    Scaled by 0.01 to give barriers of O(1) instead of O(100).
    
    Parameters:
        scale: Overall scaling factor (default 0.01)
    """
    
    def __init__(self, scale: float = 0.01):
        self.scale = scale
        self.A = scale * np.array([-200, -100, -170, 15], dtype=float)
        self.a = np.array([-1, -1, -6.5, 0.7], dtype=float)
        self.b = np.array([0, 0, 11, 0.6], dtype=float)
        self.c = np.array([-10, -10, -6.5, 0.7], dtype=float)
        self.x0 = np.array([1, 0, -0.5, -1], dtype=float)
        self.y0 = np.array([0, 0.5, 1.5, 1], dtype=float)
    
    @property
    def name(self) -> str:
        return f"Müller-Brown (scale={self.scale})"
    
    @property
    def default_domain(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((-1.7, 1.3), (-0.5, 2.2))
    
    def V(self, x: NDArray, y: NDArray) -> NDArray:
        result = np.zeros_like(x, dtype=float)
        for i in range(4):
            dx, dy = x - self.x0[i], y - self.y0[i]
            result += self.A[i] * np.exp(self.a[i]*dx**2 + self.b[i]*dx*dy + self.c[i]*dy**2)
        return result
    
    def grad_V(self, x: float, y: float) -> NDArray:
        dVdx, dVdy = 0.0, 0.0
        for i in range(4):
            dx, dy = x - self.x0[i], y - self.y0[i]
            exp_term = self.A[i] * np.exp(self.a[i]*dx**2 + self.b[i]*dx*dy + self.c[i]*dy**2)
            dVdx += exp_term * (2*self.a[i]*dx + self.b[i]*dy)
            dVdy += exp_term * (self.b[i]*dx + 2*self.c[i]*dy)
        return np.array([dVdx, dVdy])
    
    def hessian_V(self, x: float, y: float) -> NDArray:
        H = np.zeros((2, 2))
        for i in range(4):
            dx, dy = x - self.x0[i], y - self.y0[i]
            exp_term = self.A[i] * np.exp(self.a[i]*dx**2 + self.b[i]*dx*dy + self.c[i]*dy**2)
            fx = 2*self.a[i]*dx + self.b[i]*dy
            fy = self.b[i]*dx + 2*self.c[i]*dy
            fxx, fxy, fyy = 2*self.a[i], self.b[i], 2*self.c[i]
            H[0, 0] += exp_term * (fx**2 + fxx)
            H[0, 1] += exp_term * (fx*fy + fxy)
            H[1, 0] += exp_term * (fx*fy + fxy)
            H[1, 1] += exp_term * (fy**2 + fyy)
        return H


class DoubleWell2D(Potential2D):
    """
    2D double well: V(x,y) = a*(x² - b)² + c*y²
    
    Two minima along the x-axis, harmonic confinement in y.
    """
    
    def __init__(self, a: float = 1.0, b: float = 1.0, c: float = 2.0):
        self.a = a
        self.b = b
        self.c = c
    
    @property
    def name(self) -> str:
        return f"2D Double Well"
    
    @property
    def default_domain(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((-2.0, 2.0), (-1.5, 1.5))
    
    def V(self, x: NDArray, y: NDArray) -> NDArray:
        return self.a * (x**2 - self.b)**2 + self.c * y**2
    
    def grad_V(self, x: float, y: float) -> NDArray:
        dVdx = 4 * self.a * x * (x**2 - self.b)
        dVdy = 2 * self.c * y
        return np.array([dVdx, dVdy])
    
    def hessian_V(self, x: float, y: float) -> NDArray:
        d2Vdx2 = 4 * self.a * (3*x**2 - self.b)
        d2Vdy2 = 2 * self.c
        return np.array([[d2Vdx2, 0], [0, d2Vdy2]])


# =============================================================================
# Potential Factory
# =============================================================================

def get_potential(name: str, **kwargs):
    """
    Get a potential by name.
    
    Available potentials:
        1D: 'double_well_1d', 'skewed_double_well_1d', 'triple_well_1d'
        2D: 'muller_brown', 'double_well_2d'
    
    Parameters:
        name: Potential name
        **kwargs: Parameters passed to the potential constructor
    
    Returns:
        Potential instance
    """
    potentials = {
        # 1D
        'double_well_1d': DoubleWell1D,
        'skewed_double_well_1d': SkewedDoubleWell1D,
        'triple_well_1d': TripleWell1D,
        # 2D
        'muller_brown': MullerBrown2D,
        'double_well_2d': DoubleWell2D,
    }
    
    if name not in potentials:
        raise ValueError(f"Unknown potential: {name}. Available: {list(potentials.keys())}")
    
    return potentials[name](**kwargs)


def list_potentials() -> dict:
    """Return dict of available potentials with their dimensions."""
    return {
        'double_well_1d': {'dim': 1, 'description': 'Symmetric double well'},
        'skewed_double_well_1d': {'dim': 1, 'description': 'Asymmetric double well'},
        'triple_well_1d': {'dim': 1, 'description': 'Triple well'},
        'muller_brown': {'dim': 2, 'description': 'Müller-Brown (3 minima, 2 saddles)'},
        'double_well_2d': {'dim': 2, 'description': '2D double well with y-confinement'},
    }


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Test 1D potentials
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    for ax, name in zip(axes, ['double_well_1d', 'skewed_double_well_1d', 'triple_well_1d']):
        pot = get_potential(name)
        x = np.linspace(*pot.default_domain, 200)
        ax.plot(x, pot.V(x), 'b-', linewidth=2)
        ax.set_xlabel('x')
        ax.set_ylabel('V(x)')
        ax.set_title(pot.name)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('potentials_1d_test.png', dpi=150)
    print("Saved potentials_1d_test.png")
    
    # Test 2D potential
    pot = get_potential('muller_brown')
    x_range, y_range = pot.default_domain
    x = np.linspace(*x_range, 100)
    y = np.linspace(*y_range, 100)
    X, Y = np.meshgrid(x, y, indexing='ij')
    Z = pot.V(X, Y)
    
    plt.figure(figsize=(8, 6))
    plt.contourf(X, Y, Z, levels=50, cmap='viridis')
    plt.colorbar(label='V(x,y)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(pot.name)
    plt.savefig('potential_2d_test.png', dpi=150)
    print("Saved potential_2d_test.png")
