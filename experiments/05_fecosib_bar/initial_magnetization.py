"""Uniform initial magnetization along the bar."""
import numpy as np


def m0(x):
    return np.vstack((np.ones_like(x[0]), np.zeros_like(x[0]), np.zeros_like(x[0])))
