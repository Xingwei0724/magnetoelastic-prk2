"""Initial magnetization for the four pure-exchange LL realizations."""
import numpy as np


def m0(x):
    """Smooth unit initial magnetization with homogeneous Neumann data."""
    theta = 0.35 + (0.25 / 6) * (
        np.cos(np.pi * x[0]) + 2 * np.cos(np.pi * x[1]) + 3 * np.cos(np.pi * x[2])
    )
    phi = 0.25 + 0.05 * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]) * np.cos(np.pi * x[2])
    return np.vstack((np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), np.sin(phi)))
