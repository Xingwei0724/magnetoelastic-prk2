"""Orthographic projection of the deformed bilayer."""
import numpy as np


def project(x, y, z):
    az, el = np.deg2rad([24., 44.])
    c, s = np.cos(az), np.sin(az)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1) @ np.array(
        [[c, s, 0.], [-s*np.sin(el), c*np.sin(el), np.cos(el)]]).T
