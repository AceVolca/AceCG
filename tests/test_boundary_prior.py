from __future__ import annotations

import copy
import pickle

import numpy as np

from AceCG.potentials.boundary_prior import BoundaryPriorPotential
from AceCG.potentials.gaussian import GaussianPotential
from AceCG.potentials.harmonic import HarmonicPotential
from AceCG.topology.forcefield import Forcefield
from AceCG.topology.types import InteractionKey


def _gaussian() -> GaussianPotential:
    return GaussianPotential("A", "B", A=1.0, r0=2.0, sigma=0.5, cutoff=4.0)


def test_boundary_prior_forwards_property_style_mask_and_bounds() -> None:
    base = _gaussian()
    base.param_mask = np.array([True, False, True], dtype=bool)
    base.param_bounds = (
        np.array([0.0, -np.inf, 0.1], dtype=float),
        np.array([5.0, np.inf, 2.0], dtype=float),
    )

    wrapped = BoundaryPriorPotential(base, style="pair", lower=1.0)

    np.testing.assert_array_equal(wrapped.param_mask, [True, False, True])
    lb, ub = wrapped.param_bounds
    np.testing.assert_allclose(lb, [0.0, -np.inf, 0.1])
    np.testing.assert_allclose(ub, [5.0, np.inf, 2.0])

    wrapped.param_mask = np.array([False, True, True], dtype=bool)
    np.testing.assert_array_equal(base.param_mask, [False, True, True])

    wrapped.param_bounds = (
        np.array([-1.0, 0.0, 0.2], dtype=float),
        np.array([6.0, 4.0, 1.8], dtype=float),
    )
    base_lb, base_ub = base.param_bounds
    np.testing.assert_allclose(base_lb, [-1.0, 0.0, 0.2])
    np.testing.assert_allclose(base_ub, [6.0, 4.0, 1.8])


def test_boundary_prior_forcefield_cache_tracks_base_bounds_update() -> None:
    key = InteractionKey.pair("A", "B")
    wrapped = BoundaryPriorPotential(_gaussian(), style="pair", lower=1.0)
    forcefield = Forcefield({key: [wrapped]})

    lb_first, _ = forcefield.param_bounds
    forcefield[key][0].base.param_bounds = (
        np.array([-2.0, 0.0, 0.2], dtype=float),
        np.array([2.0, 4.0, 1.8], dtype=float),
    )
    lb_updated, ub_updated = forcefield.param_bounds

    assert lb_updated is not lb_first
    np.testing.assert_allclose(lb_updated, [-2.0, 0.0, 0.2])
    np.testing.assert_allclose(ub_updated, [2.0, 4.0, 1.8])


def test_boundary_prior_supports_method_style_base_bounds() -> None:
    base = HarmonicPotential("A", "B", k=1.0, r0=2.0)
    wrapped = BoundaryPriorPotential(base, style="bond", lower=1.0, upper=3.0)

    lb, ub = wrapped.param_bounds
    np.testing.assert_allclose(lb, [0.0, -np.inf])
    assert np.isposinf(ub).all()

    wrapped.param_bounds = (
        np.array([0.5, 1.0], dtype=float),
        np.array([5.0, 3.0], dtype=float),
    )
    lb_updated, ub_updated = wrapped.param_bounds
    np.testing.assert_allclose(lb_updated, [0.5, 1.0])
    np.testing.assert_allclose(ub_updated, [5.0, 3.0])


def test_boundary_prior_round_trips_through_pickle_deepcopy_and_forcefield_updates() -> None:
    key = InteractionKey.pair("A", "B")
    forcefield = Forcefield({key: [BoundaryPriorPotential(_gaussian(), style="pair", lower=1.0)]})
    r = np.linspace(0.5, 3.5, 13)
    wrapped = forcefield[key][0]
    reference_value = wrapped.value(r)

    for clone in (copy.deepcopy(wrapped), pickle.loads(pickle.dumps(wrapped))):
        assert clone.base is not wrapped.base
        np.testing.assert_array_equal(clone.value(r), reference_value)
        clone.set_params(np.array([2.0, 2.5, 0.4]))
        np.testing.assert_array_equal(clone.base.get_params(), [2.0, 2.5, 0.4])
        np.testing.assert_array_equal(wrapped.get_params(), [1.0, 2.0, 0.5])

    forcefield.update_params(np.array([1.5, 2.0, 0.5]))
    np.testing.assert_array_equal(wrapped.base.get_params(), [1.5, 2.0, 0.5])
    forcefield.param_mask = np.array([True, False, False])
    np.testing.assert_array_equal(wrapped.base.param_mask, [True, False, False])


def test_force_grad_of_a_wrapped_bspline_is_dense_and_masked_below_the_pair_bound():
    from AceCG.potentials.boundary_prior import BoundaryPriorPotential
    from AceCG.potentials.bspline import BSplinePotential

    base = BSplinePotential(
        "A", "A",
        knots=BSplinePotential.clamped_uniform_knots(2.0, 8.0, 10, 3),
        coefficients=np.linspace(-1.0, 1.0, 10),
        degree=3,
        cutoff=8.0,
    )
    prior = BoundaryPriorPotential(base, style="pair", lower=3.0)
    r = np.linspace(2.0, 8.0, 25)
    grad = prior.force_grad(r)
    assert isinstance(grad, np.ndarray) and grad.shape == (25, 10)
    inside = r >= 3.0
    np.testing.assert_array_equal(grad[~inside], 0.0)
    np.testing.assert_array_equal(grad[inside], base.force_grad(r).toarray()[inside])
