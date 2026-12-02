"""BSplinePotential design-matrix paths agree with per-basis B-spline evaluation.

``BSpline.design_matrix`` and an independent ``BSpline(knots, e_i, k)`` per
basis function evaluate the same de Boor recurrence, so every row-level
channel must match the per-basis reference bit for bit — inside the base
interval, extrapolated on either side, exactly on knots, for empty and batched
inputs, and for non-finite coordinates (which ``design_matrix`` rejects and the
potential evaluates per basis, propagating them like ``force()``).

Summed channels re-associate the reduction as ``(sum_rows B) @ C - n * ref``
instead of summing materialized rows, so they are compared to the row sum with
a round-off tolerance scaled to the (extrapolated, possibly large) magnitude.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import BSpline

from AceCG.potentials.bspline import BSplinePotential


def _potential(degree: int, *, bonded: bool, cutoff: float) -> BSplinePotential:
    potential = BSplinePotential.from_range(
        "A", "B", minimum=2.3, maximum=7.9, resolution=0.37, degree=degree, bonded=bonded
    )
    potential.cutoff = cutoff
    potential.set_params(np.random.default_rng(degree).normal(size=potential.n_params()))
    return potential


def _per_basis(potential: BSplinePotential, r: np.ndarray, *, integral: bool = False) -> np.ndarray:
    """Evaluate each basis function as its own SciPy spline (the reference)."""
    flat = np.asarray(r, dtype=float).ravel()
    columns = []
    for coefficients in np.eye(potential.n_params()):
        spline = BSpline(potential.knots, coefficients, potential.degree, extrapolate=True)
        if integral:
            spline = spline.antiderivative()
            columns.append(spline(flat) - spline(potential._r_ref))
        else:
            columns.append(spline(flat))
    return np.stack(columns, axis=-1).reshape(np.shape(r) + (potential.n_params(),))


def _coordinates(potential: BSplinePotential) -> dict[str, np.ndarray]:
    lo, hi = potential._support_min, potential._support_max
    rng = np.random.default_rng(11)
    inside = rng.uniform(lo, hi, 25)
    return {
        "inside": inside,
        "below": rng.uniform(lo - 3.0, lo, 7),
        "above": rng.uniform(hi, hi + 3.0, 7),
        "on_knots": np.unique(potential.knots),
        "ends": np.array([lo, hi, np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)]),
        "empty": np.array([], dtype=float),
        "batched": rng.uniform(lo - 1.0, hi + 1.0, (12, 5)),
        "non_finite": np.r_[inside[:4], np.nan, np.inf, -np.inf, inside[4:8]],
    }


CASES = [
    (degree, bonded, cutoff)
    for degree in (0, 1, 3, 5)
    for bonded in (False, True)
    for cutoff in (6.4, np.inf)
]


@pytest.mark.parametrize("degree,bonded,cutoff", CASES)
def test_row_channels_match_per_basis_splines_bitwise(degree, bonded, cutoff):
    potential = _potential(degree, bonded=bonded, cutoff=cutoff)
    for label, r in _coordinates(potential).items():
        basis = _per_basis(potential, r)
        np.testing.assert_array_equal(potential.basis_values(r), basis, err_msg=label)
        np.testing.assert_array_equal(
            potential.basis_integrals(r), _per_basis(potential, r, integral=True), err_msg=label
        )

        force_grad = potential.force_grad(r)
        force_grad = force_grad.toarray() if hasattr(force_grad, "toarray") else force_grad
        expected = basis.copy()
        expected[np.asarray(r) > cutoff] = 0.0
        np.testing.assert_array_equal(
            np.reshape(force_grad, expected.shape), expected, err_msg=label
        )


@pytest.mark.parametrize("degree,bonded,cutoff", CASES)
def test_summed_energy_gradients_match_row_sums(degree, bonded, cutoff):
    potential = _potential(degree, bonded=bonded, cutoff=cutoff)
    coordinates = _coordinates(potential)

    r = np.r_[coordinates["inside"], coordinates["below"], coordinates["above"]]
    expected = potential.energy_grad(r).sum(axis=0)
    np.testing.assert_allclose(
        potential.energy_grad_sum(r), expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max()
    )

    # Few samples reduce row by row; many samples use the single sparse
    # bincount reduction. Non-finite padding is ignored in both.
    for n_samples in (4, 12):
        batched = coordinates["batched"][:n_samples].copy()
        batched[0, 1] = np.nan
        active = np.random.default_rng(n_samples).random(batched.shape) < 0.7
        rows = np.where(active & np.isfinite(batched), batched, np.inf)
        expected = np.stack(
            [potential.energy_grad(row[np.isfinite(row)]).sum(axis=0) for row in rows]
        )
        np.testing.assert_allclose(
            potential.energy_grad_sum_by_sample(batched, active=active),
            expected,
            rtol=1e-10,
            atol=1e-12 * np.abs(expected).max(),
        )


def test_non_finite_coordinate_poisons_one_dimensional_sum():
    potential = _potential(3, bonded=False, cutoff=np.inf)
    total = potential.energy_grad_sum(np.array([3.0, np.nan, 5.0]))
    assert np.isnan(total).all()


def _all_channels(potential: BSplinePotential, r: np.ndarray) -> list[np.ndarray]:
    return [
        potential.basis_values(r),
        potential.basis_integrals(r),
        potential.basis_derivatives(r),
        potential.energy_grad(r),
        potential.energy_grad_sum(r),
        potential.value(r),
        potential.dc2(r),
        potential.dc2dr(r),
    ]


def test_basis_caches_are_per_instance_and_survive_cycling_bitwise():
    """Cycling many splines (DPPC carries 46 keys) never evicts or mixes banks.

    Each potential's channels must equal those of a fresh, never-cycled copy
    bit for bit, and its cache must hold its own knots, not a neighbour's.
    """
    import pickle

    potentials = [
        BSplinePotential.from_range(
            "A", "B", minimum=1.0 + 0.1 * i, maximum=8.0 + 0.2 * i,
            resolution=0.25 + 0.01 * i, degree=3, bonded=bool(i % 2),
        )
        for i in range(20)
    ]
    for i, potential in enumerate(potentials):
        potential.set_params(np.random.default_rng(i).normal(size=potential.n_params()))
    r = np.linspace(0.5, 9.0, 57)
    for _ in range(3):
        cycled = [_all_channels(potential, r) for potential in potentials]
    for potential, channels in zip(potentials, cycled):
        fresh = pickle.loads(pickle.dumps(potential))
        assert "_basis_cache" not in fresh.__dict__
        for got, expected in zip(channels, _all_channels(fresh, r)):
            np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(potential._basis_bank(0)[0].t, potential.knots)


def test_basis_caches_follow_cutoff_and_spline_replacement():
    import copy

    potential = _potential(3, bonded=False, cutoff=6.4)
    r = np.linspace(2.5, 7.5, 31)
    potential.basis_integrals(r)
    potential.cutoff = 5.1
    np.testing.assert_array_equal(
        potential.basis_integrals(r), _per_basis(potential, r, integral=True)
    )

    replacement = BSplinePotential.from_range(
        "A", "B", minimum=1.7, maximum=8.3, resolution=0.41, degree=3
    )
    potential.spline = replacement.spline
    potential.cutoff = replacement.cutoff
    np.testing.assert_array_equal(potential.basis_values(r), _per_basis(potential, r))
    np.testing.assert_array_equal(
        potential.basis_integrals(r), _per_basis(potential, r, integral=True)
    )

    clone = copy.deepcopy(potential)
    assert "_basis_cache" not in clone.__dict__
    np.testing.assert_array_equal(clone.basis_integrals(r), potential.basis_integrals(r))
