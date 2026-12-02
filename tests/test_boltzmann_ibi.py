"""Inverse Boltzmann mean forces, the IB force-basis fit, and the IBI trainer step."""

import numpy as np
import pytest

from AceCG.analysis.boltzmann import (
    BoltzmannRegularization,
    boltzmann_mean_force,
    force_from_potential,
)
from AceCG.analysis.rdf import DistributionResult
from AceCG.fitters.fit_inverse_boltzmann import fit_inverse_boltzmann
from AceCG.optimizers import SGDMaskedOptimizer
from AceCG.potentials.bspline import BSplinePotential
from AceCG.topology.forcefield import Forcefield
from AceCG.topology.types import InteractionKey
from AceCG.trainers.analytic.ibi import IBITrainerAnalytic
from AceCG.units import K_B_KCAL_PER_MOL_K


def _distribution(key, x, values, *, mode, variable, units, counts=None):
    x = np.asarray(x, dtype=float)
    dx = float(x[1] - x[0])
    edges = np.concatenate(([x[0] - 0.5 * dx], x + 0.5 * dx))
    return DistributionResult(
        key=key,
        x=x,
        values=np.asarray(values, dtype=float),
        counts=np.ones_like(x) if counts is None else np.asarray(counts, dtype=float),
        edges=edges,
        mode=mode,
        variable=variable,
        n_frames=10,
        weight_sum=10.0,
        meta={"units": units},
    )


def _pair_rdf(key, x, values, counts=None):
    return _distribution(
        key, x, values, mode="rdf", variable="distance", units="angstrom", counts=counts
    )


def _pair_forcefield(key, lo, hi, n_coeffs=24):
    potential = BSplinePotential(
        *key.types,
        knots=BSplinePotential.clamped_uniform_knots(lo, hi, n_coeffs, 3),
        coefficients=np.zeros(n_coeffs),
        degree=3,
        cutoff=hi,
    )
    return Forcefield({key: [potential]})


def _ibi_trainer(forcefield, *, temperature, lr, **kwargs):
    optimizer = SGDMaskedOptimizer(
        L=forcefield.param_array(), mask=forcefield.param_mask, lr=lr
    )
    return IBITrainerAnalytic(
        forcefield, optimizer, beta=1.0 / (K_B_KCAL_PER_MOL_K * temperature), **kwargs
    )


def test_ideal_gas_pair_rdf_has_zero_mean_force():
    key = InteractionKey.pair("A", "A")
    target = _pair_rdf(key, np.linspace(1.0, 5.0, 41), np.ones(41))
    _, force, _ = boltzmann_mean_force(target, temperature=300.0)
    np.testing.assert_allclose(force, 0.0, atol=1.0e-13)


def test_harmonic_bond_force_is_recovered_after_radial_jacobian():
    temperature = 300.0
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature)
    x = np.linspace(1.0, 3.0, 201)
    expected = 2.0 * np.square(x - 2.0)
    key = InteractionKey.bond("A", "B")
    target = _distribution(
        key, x, np.square(x) * np.exp(-beta * expected),
        mode="pdf", variable="distance", units="angstrom",
    )
    grid, force, _ = boltzmann_mean_force(target, temperature=temperature)
    np.testing.assert_allclose(grid, x)
    np.testing.assert_allclose(force, force_from_potential(x, expected, periodic=False), atol=1e-9)


def test_harmonic_angle_force_is_recovered_in_degrees_after_sine_jacobian():
    temperature = 310.0
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature)
    theta = np.linspace(0.08, np.pi - 0.08, 181)
    expected = 1.5 * np.square(theta - 1.4)
    key = InteractionKey.angle("A", "B", "C")
    target = _distribution(
        key, theta, np.sin(theta) * np.exp(-beta * expected),
        mode="pdf", variable="angle", units="radians",
    )
    grid, force, _ = boltzmann_mean_force(target, temperature=temperature)
    np.testing.assert_allclose(grid, np.degrees(theta))
    np.testing.assert_allclose(
        force, force_from_potential(grid, expected, periodic=False), atol=1e-9
    )


def test_periodic_dihedral_force_uses_the_wrapped_central_difference():
    temperature = 298.15
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature)
    n = 180
    step = 360.0 / n
    phi = -180.0 + 0.5 * step + np.arange(n) * step
    expected = 1.7 * (1.0 - np.cos(np.radians(phi)))
    key = InteractionKey.dihedral("A", "B", "C", "D")
    target = _distribution(
        key, phi, np.exp(-beta * expected), mode="pdf", variable="dihedral", units="degrees"
    )
    _, force, _ = boltzmann_mean_force(target, temperature=temperature)
    wrapped = -(np.roll(expected, -1) - np.roll(expected, 1)) / (2.0 * step)
    np.testing.assert_allclose(force, wrapped, atol=1e-9)


def test_zero_count_bins_are_filled_with_a_finite_force():
    key = InteractionKey.pair("A", "B")
    x = np.linspace(1.0, 5.0, 21)
    counts = np.ones(21)
    counts[4:7] = 0.0
    values = np.ones(21)
    values[4:7] = 0.0
    _, force, _ = boltzmann_mean_force(_pair_rdf(key, x, values, counts), temperature=300.0)
    assert force.shape == x.shape
    np.testing.assert_allclose(force, 0.0, atol=1e-13)


def test_pair_pdf_is_rejected_without_rdf_normalization():
    key = InteractionKey.pair("A", "A")
    target = _distribution(
        key, np.linspace(1.0, 2.0, 11), np.ones(11),
        mode="pdf", variable="distance", units="angstrom",
    )
    with pytest.raises(ValueError, match="pair PDF"):
        boltzmann_mean_force(target, temperature=300.0)


def test_maximum_force_clips_the_mean_force():
    temperature = 300.0
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature)
    key = InteractionKey.pair("A", "A")
    x = np.linspace(2.0, 6.0, 81)
    target = _pair_rdf(key, x, np.exp(-beta * 20.0 * np.exp(-(x - 2.0))))
    _, force, _ = boltzmann_mean_force(
        target, temperature=temperature,
        regularization=BoltzmannRegularization(maximum_force=5.0),
    )
    assert np.max(np.abs(force)) == pytest.approx(5.0)


def test_inverse_boltzmann_fit_reproduces_the_mean_force_and_walls_the_core():
    temperature = 300.0
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature)
    key = InteractionKey.pair("A", "A")
    x = np.linspace(3.0, 9.0, 121)
    # Soft-core repulsion plus a shallow attractive well, like a liquid RDF.
    potential = 4.0 * np.exp(-(x - 3.0) / 0.4) - 0.3 * np.exp(-np.square(x - 4.5))
    target = _pair_rdf(key, x, np.exp(-beta * potential))
    forcefield = _pair_forcefield(key, 2.0, 9.0, n_coeffs=48)

    fit_inverse_boltzmann(
        forcefield, {key: target}, temperature=temperature, inner_repulsive_force=50.0
    )

    fitted = forcefield[key][0]
    _, mean_force, _ = boltzmann_mean_force(target, temperature=temperature)
    sampled = (x > 3.2) & (x < 8.8)
    np.testing.assert_allclose(
        fitted.force(x[sampled]), mean_force[sampled], rtol=0.02, atol=0.02
    )
    assert fitted.force(2.0) == pytest.approx(50.0, rel=0.02)
    assert np.all(fitted.force(np.linspace(2.0, 2.6, 13)) > 20.0)


def test_ibi_step_is_damped_log_ratio_projected_on_the_force_basis():
    temperature = 298.15
    damping = 0.2
    kT = K_B_KCAL_PER_MOL_K * temperature
    key = InteractionKey.pair("SL", "SL")
    x = np.linspace(2.0, 5.0, 31)
    target_values = 0.8 + 0.1 * np.cos(x)
    # ln(g_CG / g_target) is linear in r, so the force correction -0.15 kT is
    # a constant the B-spline basis represents exactly.
    sampled_values = target_values * np.exp(0.15 * (x - x[-1]))
    forcefield = _pair_forcefield(key, 2.0, 5.0)
    trainer = _ibi_trainer(forcefield, temperature=temperature, lr=damping)

    out = trainer.step(
        IBITrainerAnalytic.make_batch(
            {key: _pair_rdf(key, x, target_values)},
            {key: _pair_rdf(key, x, sampled_values)},
            step_index=1,
        )
    )

    updated = trainer.forcefield[key][0]
    np.testing.assert_allclose(updated.force(x), -damping * 0.15 * kT, atol=1e-10)
    assert out["rms_potential_update"] > 0.0
    assert out["minimum_support_fraction"] == pytest.approx(1.0)


def test_ibi_matched_distribution_leaves_the_forcefield_unchanged():
    key = InteractionKey.pair("A", "A")
    x = np.linspace(2.0, 5.0, 31)
    distribution = _pair_rdf(key, x, np.exp(-np.square(x - 3.0)) + 0.5)
    forcefield = _pair_forcefield(key, 2.0, 5.0)
    params = forcefield.param_array().copy()
    trainer = _ibi_trainer(forcefield, temperature=300.0, lr=0.5)

    out = trainer.step(
        IBITrainerAnalytic.make_batch({key: distribution}, {key: distribution})
    )

    np.testing.assert_allclose(trainer.get_params(), params, atol=1e-14)
    assert out["weighted_rms_distribution_error"] == pytest.approx(0.0)
    assert out["rms_potential_update"] == pytest.approx(0.0, abs=1e-14)


def test_ibi_rejects_insufficient_support_overlap():
    key = InteractionKey.pair("A", "A")
    x = np.linspace(2.0, 3.0, 11)
    counts = np.zeros(11)
    counts[:5] = 1.0
    trainer = _ibi_trainer(
        _pair_forcefield(key, 2.0, 3.0, n_coeffs=8),
        temperature=300.0, lr=0.2, minimum_support_fraction=0.95,
    )
    batch = IBITrainerAnalytic.make_batch(
        {key: _pair_rdf(key, x, np.ones(11))},
        {key: _pair_rdf(key, x, np.ones(11), counts)},
    )
    with pytest.raises(ValueError, match="support overlap"):
        trainer.step(batch)


# ── Dilute-limit IBI: the sampled distribution of the current potential is
#    exactly jacobian * exp(-beta U), so one undamped step reaches the target.

def _dilute(key, edges, potential, *, jacobian, mode, variable, units, temperature, cut=0.0):
    edges = np.asarray(edges, dtype=float)
    x = 0.5 * (edges[1:] + edges[:-1])
    u = potential(x)
    weight = jacobian(x) * np.exp(-(u - u.min()) / (K_B_KCAL_PER_MOL_K * temperature))
    if mode == "pdf":
        weight /= np.sum(weight * np.diff(edges))
    counts = np.where(weight > cut * weight.max(), 1000.0, 0.0)
    return DistributionResult(
        key=key, x=x, values=np.where(counts > 0, weight, 0.0), counts=counts, edges=edges,
        mode=mode, variable=variable, n_frames=10, weight_sum=10.0, meta={"units": units},
    )


def _bonded_bspline(types, lo, hi, n_coeffs):
    return BSplinePotential(
        types[0], types[-1],
        knots=BSplinePotential.clamped_uniform_knots(lo, hi, n_coeffs, 3),
        coefficients=np.zeros(n_coeffs), degree=3, cutoff=hi, bonded=True,
    )


@pytest.mark.parametrize(
    "style",
    ["bond", "angle", "dihedral"],
)
def test_one_undamped_ibi_step_recovers_the_target_in_the_dilute_limit(style):
    from AceCG.potentials.dihedral_bspline import DihedralBSplinePotential

    temperature = 300.0
    if style == "bond":
        key = InteractionKey.bond("A", "B")
        potential = _bonded_bspline(("A", "B"), 1.0, 2.0, 20)
        edges, jacobian = np.linspace(1.0, 2.0, 101), np.square
        args = dict(mode="pdf", variable="distance", units="angstrom")
        target_u = lambda r: 50.0 * np.square(r - 1.5)
        window = (1.35, 1.65)
    elif style == "angle":
        key = InteractionKey.angle("A", "B", "C")
        potential = _bonded_bspline(("A", "C"), 0.0, 180.0, 30)
        edges, jacobian = np.linspace(0.0, 180.0, 181), lambda t: np.sin(np.radians(t))
        args = dict(mode="pdf", variable="angle", units="degrees")
        target_u = lambda t: 0.01 * np.square(t - 110.0)
        window = (90.0, 130.0)  # support edges at ~81 and ~139 degrees
    else:
        key = InteractionKey.dihedral("A", "B", "C", "D")
        potential = DihedralBSplinePotential.zeros(
            ("A", "B", "C", "D"), minimum=-180.0, maximum=180.0, n_coeffs=36,
            boundary_mode="periodic",
        )
        edges, jacobian = np.linspace(-180.0, 180.0, 181), np.ones_like
        args = dict(mode="pdf", variable="dihedral", units="degrees")
        target_u = lambda p: 1.2 * (1.0 + np.cos(np.radians(3 * p))) + 0.5 * np.cos(np.radians(p))
        window = (-180.0, 180.0)
    forcefield = Forcefield({key: [potential]})
    trainer = _ibi_trainer(forcefield, temperature=temperature, lr=1.0)
    # Bins below 1e-6 of the peak hold no counts, as in a real histogram.
    target = _dilute(key, edges, target_u, jacobian=jacobian, temperature=temperature,
                     cut=1.0e-6, **args)
    sampled = _dilute(
        key, edges, trainer.forcefield[key][0].value, jacobian=jacobian,
        temperature=temperature, cut=1.0e-6, **args,
    )

    trainer.step(IBITrainerAnalytic.make_batch({key: target}, {key: sampled}))

    x = target.x[(target.x > window[0]) & (target.x < window[1])]
    expected = force_from_potential(target.x, target_u(target.x), periodic=style == "dihedral")
    expected = np.interp(x, target.x, expected)
    scale = np.max(np.abs(expected))
    # One step is exact up to the projection's small ringing at the support edges.
    np.testing.assert_allclose(trainer.forcefield[key][0].force(x), expected, atol=0.05 * scale)


def test_ibi_converges_when_the_sampled_range_covers_a_small_part_of_the_grid():
    # DPPC-like bond: the PDF fills ~5% of a 2-15 A grid; the force basis spans 2-8 A.
    temperature = 300.0
    key = InteractionKey.bond("A", "B")
    edges = np.linspace(2.0, 15.0, 651)
    target_u = lambda r: 25.0 * np.square(r - 4.7)
    forcefield = Forcefield({key: [_bonded_bspline(("A", "B"), 2.0, 8.0, 12)]})
    trainer = _ibi_trainer(forcefield, temperature=temperature, lr=0.2)
    args = dict(jacobian=np.square, mode="pdf", variable="distance", units="angstrom",
                temperature=temperature, cut=1.0e-6)
    target = _dilute(key, edges, target_u, **args)
    for _ in range(100):
        current = trainer.forcefield[key][0]
        sampled = _dilute(key, edges, lambda r: np.where(r < 8.0, current.value(r), np.inf), **args)
        out = trainer.step(IBITrainerAnalytic.make_batch({key: target}, {key: sampled}))
    peak = float(np.max(target.values))
    assert out["weighted_rms_distribution_error"] < 0.01 * peak
    r = np.linspace(4.5, 4.9, 9)
    np.testing.assert_allclose(trainer.forcefield[key][0].force(r), -50.0 * (r - 4.7), atol=0.5)


def test_taper_shapes_only_the_pair_cutoff_side():
    temperature = 300.0
    key = InteractionKey.bond("A", "B")
    edges = np.linspace(1.0, 2.0, 101)
    args = dict(jacobian=np.square, mode="pdf", variable="distance", units="angstrom",
                temperature=temperature)
    target = _dilute(key, edges, lambda r: 50.0 * np.square(r - 1.5), **args)
    sampled = _dilute(key, edges, lambda r: 0.0 * r, **args)
    steps = []
    for taper in (0, 10):
        forcefield = Forcefield({key: [_bonded_bspline(("A", "B"), 1.0, 2.0, 20)]})
        trainer = _ibi_trainer(forcefield, temperature=temperature, lr=0.5, taper_bins=taper)
        steps.append(trainer.step(IBITrainerAnalytic.make_batch({key: target}, {key: sampled}))["update"])
    np.testing.assert_array_equal(steps[0], steps[1])


def test_inverse_boltzmann_walls_the_core_when_the_rdf_grid_starts_at_the_support():
    # DPPC case: pair_r_min equals the start of the force basis and the first
    # bins of the RDF are empty, so the wall must still reach the sampled region.
    temperature = 300.0
    beta = 1.0 / (K_B_KCAL_PER_MOL_K * temperature)
    key = InteractionKey.pair("A", "B")
    x = np.linspace(2.525, 14.975, 250)
    potential = 3.0 * np.exp(-(x - 4.0) / 0.3)
    values = np.exp(-beta * potential)
    counts = np.where(values > 1.0e-6, 100.0, 0.0)
    target = _pair_rdf(key, x, np.where(counts > 0, values, 0.0), counts)
    first = float(x[counts > 0][0])
    walled = []
    for wall in (100.0, None):
        forcefield = _pair_forcefield(key, 2.5, 15.0, n_coeffs=24)
        fit_inverse_boltzmann(forcefield, {key: target}, temperature=temperature,
                              inner_repulsive_force=wall)
        walled.append(forcefield[key][0])
    core = np.linspace(2.5, first - 0.8, 6)
    assert np.all(walled[0].force(core) > 50.0)
    assert not np.allclose(walled[0].force(core), walled[1].force(core))
