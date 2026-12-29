"""Material parameters and the original smooth unit initial magnetization."""
import numpy as np
import ufl

# All three energy experiments share these initial conditions and material parameters.
A_ex = 1.0
alpha = 1.0
mu = 1.0
lam = 1.0
kappa = 0.15
eta = 1.0
theta_amplitude = 1.2


def m0(x):
    """Original single-angle data: |m0|=1 and partial_n m0=0."""
    theta = theta_amplitude * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]) * np.cos(np.pi * x[2])
    return np.vstack((np.cos(theta), np.sin(theta) / np.sqrt(2), np.sin(theta) / np.sqrt(2)))


def magnetostrain(m):
    return kappa * (ufl.outer(m, m) - ufl.inner(m, m) * ufl.Identity(3) / 3)


def derivative_magnetostrain(m, v):
    return kappa * (ufl.outer(m, v) + ufl.outer(v, m)
                    - 2 * ufl.inner(m, v) * ufl.Identity(3) / 3)


def compliance(sigma):
    return (sigma - lam * ufl.tr(sigma) * ufl.Identity(3) / (2 * mu + 3 * lam)) / (2 * mu)


def check_initial_data():
    """Sample the callback and its analytic normal derivative on all six faces."""
    axis = np.linspace(0, 1, 9)
    x = np.array(np.meshgrid(axis, axis, axis, indexing="ij")).reshape(3, -1)
    unit_error = np.max(np.abs(np.linalg.norm(m0(x), axis=0) - 1))
    normal_error = 0.0
    for direction in range(3):
        for side in (0.0, 1.0):
            points = x.copy()
            points[direction] = side
            # The derivative of m0 with respect to theta has length one, so |dm0/dn| = |d theta/dn|.
            derivative = -theta_amplitude * np.pi * np.sin(np.pi * points[direction])
            for other in range(3):
                if other != direction:
                    derivative *= np.cos(np.pi * points[other])
            normal_error = max(normal_error, np.max(np.abs(derivative)))
    if max(unit_error, normal_error) > 1e-13:
        raise AssertionError("Initial unit length or Neumann compatibility failed")
    return float(unit_error), float(normal_error)
