"""Material parameters and smooth unit initial data for the unforced problem."""
import numpy as np
import ufl

# Mesh and time settings are in experiments/01_convergence/parameters.py.
A_ex = 1.0
alpha = 1.0
mu = 1.0
lam = 1.0
kappa = 0.15
eta = 1.0  # Dimensionless density.


def magnetostrain(m):
    return kappa * (ufl.outer(m, m) - ufl.inner(m, m) * ufl.Identity(3) / 3)


def compliance(sigma):
    return (sigma - lam * ufl.tr(sigma) * ufl.Identity(3) / (2 * mu + 3 * lam)) / (2 * mu)


def m0(x):
    """Smooth initial magnetization with |m0|=1 and partial_n m0=0."""
    theta = 0.35 + (0.25 / 6) * (
        np.cos(np.pi * x[0]) + 2 * np.cos(np.pi * x[1]) + 3 * np.cos(np.pi * x[2])
    )
    phi = 0.25 + 0.05 * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]) * np.cos(np.pi * x[2])
    return np.vstack((np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), np.sin(phi)))
