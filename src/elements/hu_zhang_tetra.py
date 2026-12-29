"""Public entry point for the affine tetrahedral Hu--Zhang k=2 element.

See hu_zhang_k2_basix.py for the Basix reference element, physical reconstruction,
and the distinction between modal coefficients and physical tensor fields.
"""
from hu_zhang_k2_basix import (
    LOCAL_STRESS_DIMENSION, LOCAL_DISPLACEMENT_DIMENSION, LOCAL_MIXED_DIMENSION,
    create_hu_zhang_k2_function_space, create_hu_zhang_tetra_space,
    expected_global_dimension, reference_stress_element, stress_tensor,
)

__all__ = ['LOCAL_STRESS_DIMENSION','LOCAL_DISPLACEMENT_DIMENSION','LOCAL_MIXED_DIMENSION',
           'create_hu_zhang_k2_function_space','create_hu_zhang_tetra_space',
           'expected_global_dimension','reference_stress_element','stress_tensor']
