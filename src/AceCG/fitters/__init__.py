"""Table fitters: turn a LAMMPS table into an AceCG potential.

``TABLE_FITTERS`` maps the ``table_fit`` config name to its fitter class;
:func:`create_table_fitter` builds one by that name.
"""

from .base import BaseTableFitter
from .fit_bspline import (
    BSplineConfig,
    BSplineTableFitter,
    DihedralBSplineConfig,
    DihedralBSplineTableFitter,
)
from .fit_harmonic import HarmonicTableFitter
from .fit_multi_gaussian import MultiGaussianTableFitter

TABLE_FITTERS = {
    "bspline": BSplineTableFitter,
    "dihedral_bspline": DihedralBSplineTableFitter,
    "harmonic": HarmonicTableFitter,
    "multigaussian": MultiGaussianTableFitter,
}


def create_table_fitter(name: str, **kwargs) -> BaseTableFitter:
    """Instantiate the table fitter registered as ``name`` in ``TABLE_FITTERS``."""
    if name not in TABLE_FITTERS:
        raise KeyError(f"Unknown table fitter '{name}'. Available: {list(TABLE_FITTERS)}")
    return TABLE_FITTERS[name](**kwargs)


__all__ = [
    "BaseTableFitter",
    "TABLE_FITTERS",
    "create_table_fitter",
    "BSplineConfig",
    "BSplineTableFitter",
    "DihedralBSplineConfig",
    "DihedralBSplineTableFitter",
    "HarmonicTableFitter",
    "MultiGaussianTableFitter",
]
