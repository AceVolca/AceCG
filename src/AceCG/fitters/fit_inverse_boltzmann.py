"""Fit force-basis Forcefield potentials to distribution-derived mean forces.

Inverse Boltzmann (IB) initializes a Forcefield by least-squares fitting each
interaction's linear force basis to the Boltzmann mean force of its target
distribution. The same projection turns an IBI correction into a parameter
step, so tables never act as the parameter container.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np

from ..analysis.boltzmann import BoltzmannRegularization, boltzmann_mean_force, is_periodic
from ..analysis.rdf import DistributionResult
from ..potentials.base import BasePotential
from ..topology.forcefield import Forcefield
from ..topology.types import InteractionKey


def force_basis_blocks(
    forcefield: Forcefield,
    keys: Iterable[InteractionKey],
) -> dict[InteractionKey, tuple[BasePotential, slice]]:
    """Return the single linear force-basis potential and its parameter slice per key."""
    blocks: dict[InteractionKey, list[tuple[BasePotential, slice]]] = {}
    for key, potential, block in forcefield.param_blocks():
        blocks.setdefault(key, []).append((potential, block))
    selected = {}
    for key in keys:
        entries = blocks.get(key, [])
        if len(entries) != 1 or not np.all(entries[0][0].is_param_linear()):
            raise ValueError(
                f"{key.label()}: IB/IBI need exactly one force-basis potential with "
                "linear parameters per interaction (read tables with table_fit = bspline)."
            )
        selected[key] = entries[0]
    return selected


# Rows outside the sampled range only regularize the basis functions the data
# barely reaches; at this weight they cannot compete with the data rows.
EXTERIOR_WEIGHT = 0.05


def force_support(potential: BasePotential) -> tuple[float, float]:
    """Coordinate interval on which a B-spline force basis is defined."""
    return float(potential.knots[potential.degree]), float(potential.knots[-potential.degree - 1])


def _design(potential: BasePotential, x: np.ndarray) -> np.ndarray:
    design = potential.force_grad(np.asarray(x, dtype=np.float64))
    if hasattr(design, "toarray"):
        design = design.toarray()
    return np.asarray(design, dtype=np.float64)


def fit_force_coefficients(
    potential: BasePotential,
    x: np.ndarray,
    force: np.ndarray,
    support: np.ndarray,
    *,
    periodic: bool,
    exterior: str,
    core_force: Optional[float] = None,
) -> np.ndarray:
    """Least-squares force-basis coefficients for a force known on the supported bins.

    The bins between the first and last supported bin enter at full weight
    (gaps carry the interpolated force). For a periodic coordinate that is the
    whole circle. Otherwise the rest of the potential's support is sampled at
    the bin spacing with ``EXTERIOR_WEIGHT``: ``exterior = "edge"`` continues
    the edge force outward (a linear potential), ``exterior = "zero"`` asks for
    no force there. ``core_force`` replaces the inner exterior by a constant
    wall that starts one knot spacing below the first supported bin, so the
    basis can turn smoothly from the data into the wall.
    """
    x = np.asarray(x, dtype=np.float64)
    force = np.asarray(force, dtype=np.float64)
    ids = np.flatnonzero(support)
    if periodic:
        rows, targets, weights = x, force, np.ones_like(x)
    else:
        first, last = int(ids[0]), int(ids[-1])
        lo, hi = force_support(potential)
        step = float(x[1] - x[0])
        below = np.arange(lo, x[first] - 0.5 * step, step)
        above = np.arange(x[last] + step, hi + 0.5 * step, step)
        if exterior == "edge":
            below_force = np.full(below.size, force[first])
            above_force = np.full(above.size, force[last])
        elif exterior == "zero":
            below_force, above_force = np.zeros(below.size), np.zeros(above.size)
        else:
            raise ValueError(f"exterior must be 'edge' or 'zero', got {exterior!r}")
        if core_force is not None:
            knot_spacing = (hi - lo) / (potential.n_params() - potential.degree)
            below = below[below < x[first] - knot_spacing]
            below_force = np.full(below.size, float(core_force))
        rows = np.concatenate((below, x[first:last + 1], above))
        targets = np.concatenate((below_force, force[first:last + 1], above_force))
        weights = np.concatenate((
            np.full(below.size, EXTERIOR_WEIGHT),
            np.ones(last + 1 - first),
            np.full(above.size, EXTERIOR_WEIGHT),
        ))
    coefficients, *_ = np.linalg.lstsq(
        _design(potential, rows) * weights[:, None], targets * weights, rcond=None
    )
    return coefficients


def fit_inverse_boltzmann(
    forcefield: Forcefield,
    target: Mapping[InteractionKey, DistributionResult],
    *,
    temperature: float,
    regularization: BoltzmannRegularization = BoltzmannRegularization(),
    inner_repulsive_force: Optional[float] = None,
) -> None:
    """Replace each target interaction's trainable coefficients by its inverse-Boltzmann fit.

    Outside the sampled range the mean force continues at its edge value (a
    linear potential of mean force), so bonds and angles keep a restoring force
    beyond the sampled coordinates. Pair RDFs carry no information inside the
    excluded core; ``inner_repulsive_force`` sets a constant wall there instead.
    """
    blocks = force_basis_blocks(forcefield, target)
    current = forcefield.param_array()
    params = current.copy()
    for key, result in target.items():
        potential, block = blocks[key]
        x, force, support = boltzmann_mean_force(
            result, temperature=temperature, regularization=regularization
        )
        params[block] = fit_force_coefficients(
            potential, x, force, support,
            periodic=is_periodic(result),
            exterior="edge",
            core_force=inner_repulsive_force if key.style == "pair" else None,
        )
    # Masked coefficients keep their values; bounds hold as for any training step.
    forcefield.update_params(
        forcefield.apply_bounds(np.where(forcefield.param_mask, params, current))
    )


__all__ = [
    "EXTERIOR_WEIGHT",
    "fit_force_coefficients",
    "fit_inverse_boltzmann",
    "force_basis_blocks",
    "force_support",
]
