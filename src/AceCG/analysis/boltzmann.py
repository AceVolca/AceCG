"""Boltzmann inversion of AceCG interaction distributions.

This module turns the explicit measure carried by :class:`DistributionResult`
into mean forces on the distribution grid. It contains no trajectory traversal
and no file formats: inverse Boltzmann (IB) fits these forces into the ordinary
force-basis :class:`~AceCG.topology.forcefield.Forcefield`, and the IBI trainer
uses the same grid helpers for its log-ratio update.

Coordinates follow the AceCG potential convention: distances in Angstrom,
angles and dihedrals in degrees. Bonded measures are divided by their
Jacobian (``r^2`` for bonds, ``sin(theta)`` for angles) before inversion unless
``legacy_coordinate_pmf`` reproduces the OpenMSCG coordinate-PDF convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import savgol_filter

from ..units import K_B_KCAL_PER_MOL_K
from .rdf import DistributionResult


@dataclass(frozen=True)
class BoltzmannRegularization:
    """Numerical policy for turning a sampled probability into a mean force.

    ``probability_floor`` regularizes the logarithm but never changes the
    support: bins with too few counts are filled by interpolation of the
    supported log density, so the force stays finite on the full grid.
    """

    probability_floor: float = 1.0e-8
    minimum_count: float = 0.0
    smoothing_window: int = 0
    smoothing_order: int = 3
    maximum_force: Optional[float] = None
    legacy_coordinate_pmf: bool = False

    def __post_init__(self) -> None:
        if self.probability_floor <= 0.0 or not np.isfinite(self.probability_floor):
            raise ValueError("probability_floor must be finite and positive")
        if self.minimum_count < 0.0:
            raise ValueError("minimum_count must be non-negative")
        if self.smoothing_window < 0 or self.smoothing_order < 0:
            raise ValueError("smoothing settings must be non-negative")
        if self.smoothing_window and (
            self.smoothing_window % 2 == 0
            or self.smoothing_window <= self.smoothing_order
        ):
            raise ValueError("smoothing_window must be odd and exceed smoothing_order")
        if self.maximum_force is not None and self.maximum_force <= 0.0:
            raise ValueError("maximum_force must be positive when provided")


def distribution_coordinates(result: DistributionResult) -> np.ndarray:
    """Return the bin centers in AceCG potential units (Angstrom or degrees)."""
    x = np.asarray(result.x, dtype=np.float64)
    if result.variable == "distance":
        return x
    units = str(result.meta.get("units", "")).strip().lower()
    if units in {"degree", "degrees", "deg"}:
        return x
    if units in {"radian", "radians", "rad"}:
        return np.degrees(x)
    raise ValueError(f"{result.key}: angular DistributionResult.meta['units'] must be explicit")


def is_periodic(result: DistributionResult) -> bool:
    """Signed dihedral distributions live on a periodic, half-open grid."""
    return result.key.style == "dihedral" and bool(result.meta.get("periodic", True))


def supported_bins(result: DistributionResult, minimum_count: float) -> np.ndarray:
    """Bins with a finite, positive value backed by more than ``minimum_count`` counts."""
    values = np.asarray(result.values, dtype=np.float64)
    counts = np.asarray(result.counts, dtype=np.float64)
    return (
        np.isfinite(values)
        & (values > 0.0)
        & np.isfinite(counts)
        & (counts > minimum_count)
    )


def boltzmann_mean_force(
    target: DistributionResult,
    *,
    temperature: float,
    regularization: BoltzmannRegularization = BoltzmannRegularization(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean force ``-dW/dx`` of ``W(x) = -k_B T ln rho(x)`` on the distribution grid.

    Returns ``(x, force, support)`` with ``x`` in potential units. Only the
    ``support`` bins carry data; the force elsewhere comes from interpolating the
    supported log density and is meaningful only between supported bins. Pair
    keys require an RDF; bonded keys require a PDF over their own coordinate.
    """
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    key = target.key
    raw_x = np.asarray(target.x, dtype=np.float64)
    if raw_x.ndim != 1 or raw_x.size < 3:
        raise ValueError(f"{key}: distribution grid must be 1D with at least 3 bins")
    if np.any(~np.isfinite(raw_x)) or np.any(np.diff(raw_x) <= 0.0):
        raise ValueError(f"{key}: distribution grid must be finite and increasing")
    x = distribution_coordinates(target)
    density = np.asarray(target.values, dtype=np.float64) / _jacobian(
        target, x, regularization.legacy_coordinate_pmf
    )
    support = supported_bins(target, regularization.minimum_count)
    if not np.any(support):
        raise ValueError(f"{key}: inverse Boltzmann has no valid support")
    periodic = is_periodic(target)
    log_density = np.log(np.maximum(density, regularization.probability_floor))
    log_density = fill_unsupported(x, log_density, support, periodic=periodic)
    log_density = smooth(
        log_density,
        window=regularization.smoothing_window,
        order=regularization.smoothing_order,
        periodic=periodic,
    )
    force = force_from_potential(
        x, -K_B_KCAL_PER_MOL_K * float(temperature) * log_density, periodic=periodic
    )
    if regularization.maximum_force is not None:
        limit = float(regularization.maximum_force)
        force = np.clip(force, -limit, limit)
    return x, force, support


def _jacobian(target: DistributionResult, x: np.ndarray, legacy: bool) -> np.ndarray:
    key = target.key
    if key.style == "pair":
        if target.variable != "distance":
            raise ValueError(f"{key}: pair distribution must use a distance coordinate")
        if target.mode != "rdf":
            raise ValueError(
                f"{key}: pair PDF cannot be inverted without density/volume normalization"
            )
        return np.ones_like(x)
    if target.mode != "pdf":
        raise ValueError(f"{key}: bonded inverse Boltzmann requires a PDF")
    expected_variable = {"bond": "distance", "angle": "angle", "dihedral": "dihedral"}.get(
        key.style
    )
    if expected_variable is None:
        raise ValueError(f"unsupported interaction style for inverse Boltzmann: {key.style!r}")
    if target.variable != expected_variable:
        raise ValueError(f"{key}: {key.style} distribution must use {expected_variable}")
    if legacy or key.style == "dihedral":
        return np.ones_like(x)
    tiny = np.finfo(float).tiny
    if key.style == "bond":
        return np.maximum(np.square(x), tiny)
    return np.maximum(np.sin(np.radians(x)), tiny)


def fill_unsupported(
    x: np.ndarray,
    values: np.ndarray,
    support: np.ndarray,
    *,
    periodic: bool,
) -> np.ndarray:
    """Replace unsupported bins by (periodic) linear interpolation of supported ones."""
    if np.all(support):
        return values.copy()
    if np.count_nonzero(support) == 1:
        return np.full_like(values, float(values[support][0]))
    if not periodic:
        return np.interp(x, x[support], values[support])
    period = uniform_grid_step(x) * x.size
    xp = np.concatenate((x[support] - period, x[support], x[support] + period))
    fp = np.tile(values[support], 3)
    order = np.argsort(xp, kind="stable")
    return np.interp(x, xp[order], fp[order])


def smooth(values: np.ndarray, *, window: int, order: int, periodic: bool) -> np.ndarray:
    """Savitzky-Golay smoothing; ``window = 0`` returns a copy."""
    if not window:
        return values.copy()
    if window > values.size:
        raise ValueError("smoothing_window cannot exceed the number of bins")
    return savgol_filter(values, window, order, mode="wrap" if periodic else "interp")


def force_from_potential(x: np.ndarray, potential: np.ndarray, *, periodic: bool) -> np.ndarray:
    """Second-order finite-difference ``-dU/dx`` (periodic central difference for dihedrals)."""
    if periodic:
        step = uniform_grid_step(x)
        return -(np.roll(potential, -1) - np.roll(potential, 1)) / (2.0 * step)
    return -np.gradient(potential, x, edge_order=2)


def uniform_grid_step(x: np.ndarray) -> float:
    steps = np.diff(x)
    step = float(np.mean(steps))
    if not np.allclose(steps, step, rtol=1.0e-8, atol=1.0e-12):
        raise ValueError("periodic grid must be uniform")
    return step


__all__ = [
    "BoltzmannRegularization",
    "boltzmann_mean_force",
    "distribution_coordinates",
    "fill_unsupported",
    "force_from_potential",
    "is_periodic",
    "smooth",
    "supported_bins",
    "uniform_grid_step",
]
