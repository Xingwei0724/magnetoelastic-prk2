"""Public entry point for the axis-aligned Hu ``k=2`` cuboid element.

The implementation uses an explicit DOLFINx entity dof layout because the
anisotropic shear traces are not compatible with Basix's generic
quadrilateral face-axis transformations.  See
``hu_k2_cuboid_hand_layout.py`` for the construction and its geometry
restrictions.
"""

from hu_k2_cuboid_hand_layout import (
    LOCAL_DISPLACEMENT_DIMENSION,
    LOCAL_MIXED_DIMENSION,
    LOCAL_STRESS_DIMENSION,
    assert_axis_aligned_reference_axes,
    create_hu_k2_displacement_space,
    create_hu_k2_function_space,
    expected_global_dimension,
)

__all__ = [
    "LOCAL_STRESS_DIMENSION",
    "LOCAL_DISPLACEMENT_DIMENSION",
    "LOCAL_MIXED_DIMENSION",
    "assert_axis_aligned_reference_axes",
    "create_hu_k2_displacement_space",
    "create_hu_k2_function_space",
    "expected_global_dimension",
]
