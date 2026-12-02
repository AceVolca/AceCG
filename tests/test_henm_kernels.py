from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from AceCG.units import K_B_KCAL_PER_MOL_K
from AceCG.compute.henm import (
    HeteroENMMomentState,
    HeteroENMReference,
    connected_components,
    edge_covariance,
    finalize_henm_reference,
    grounded_coordinates,
    henm_reference_moments,
    load_henm_reference,
    network_covariance,
    network_hessian,
    predicted_edge_variances,
    predicted_site_rmsf,
    procrustes_average,
    rigid_align,
)
from AceCG.configs.henm_config import HeteroENMSettings
from AceCG.io.trajectory import MPITrajReader
from AceCG.solvers.henm import fit_hetero_enm
from AceCG.topology.neighbor import neighbor_pairs

from repo_assets import needs_openmscg_fixtures


FIXTURES = Path(__file__).resolve().parent / "test_data" / "openmscg" / "henm"
# ED-CG 40-site GDP tubulin dimer references (35 and 50 A cutoffs, 1082 frames,
# 310 K); see test_data/henm_tubulin_dimer/README.md.
TUBULIN = Path(__file__).resolve().parent / "test_data" / "henm_tubulin_dimer"


def _random_rotation(generator):
    q, r = np.linalg.qr(generator.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _reference_state(frames, cutoff, skin=2.0, reference=0):
    records = [SimpleNamespace(positions=frame) for frame in frames]
    return henm_reference_moments(records, frames[reference], cutoff=cutoff, skin=skin)


def test_reference_is_the_procrustes_average_of_the_aligned_frames():
    # A fluctuating six-site structure, every frame rotated and translated at
    # random: the reference must undo the rigid motion.
    generator = np.random.default_rng(14772)
    base = generator.uniform(0.0, 9.0, size=(6, 3))
    internal = base + generator.normal(scale=0.3, size=(50, 6, 3))
    frames = np.stack(
        [frame @ _random_rotation(generator).T + generator.uniform(-20.0, 20.0, 3) for frame in internal]
    )
    reference = finalize_henm_reference(_reference_state(frames, cutoff=100.0), cutoff=100.0, temperature=310.0)
    left, right = reference.edges[:, 0], reference.edges[:, 1]
    average = reference.average_structure
    # The frames aligned onto the average average back to it; one alignment
    # onto the first frame is far from that.
    np.testing.assert_allclose(rigid_align(frames, average).mean(axis=0), average, atol=1.0e-6)
    np.testing.assert_allclose(average.mean(axis=0), frames[0].mean(axis=0), atol=1.0e-12)
    one_alignment = rigid_align(frames, frames[0]).mean(axis=0)
    assert np.max(np.abs(rigid_align(one_alignment[None], average)[0] - average)) > 1.0e-4
    # Another starting frame gives the same structure, up to a rigid motion.
    other = finalize_henm_reference(
        _reference_state(frames, cutoff=100.0, reference=31), cutoff=100.0, temperature=310.0
    )
    np.testing.assert_allclose(rigid_align(other.average_structure[None], average)[0], average, atol=1.0e-6)
    np.testing.assert_allclose(
        reference.rest_length, np.linalg.norm(average[right] - average[left], axis=1), rtol=1.0e-12
    )
    distances = np.linalg.norm(frames[:, right] - frames[:, left], axis=2)
    np.testing.assert_allclose(reference.distance_std, np.std(distances, axis=0), rtol=1.0e-10)
    # Rest lengths of a realizable structure, shorter than the mean distances.
    assert np.all(reference.rest_length < distances.mean(axis=0))


def test_procrustes_average_of_a_flat_ring_uses_proper_rotations():
    # Near-planar frames: the best orthogonal fit of many is a reflection,
    # which the average must not take.
    generator = np.random.default_rng(20921)
    angle = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.column_stack((5.0 * np.cos(angle), 5.0 * np.sin(angle), np.zeros(6)))
    frames = np.stack(
        [(ring + generator.normal(scale=0.3, size=(6, 3))) @ _random_rotation(generator).T for _ in range(200)]
    )
    average, _ = procrustes_average(frames, frames[0])
    np.testing.assert_allclose(rigid_align(frames, average).mean(axis=0), average, atol=1.0e-6)


def test_a_non_finite_frame_is_an_error():
    frames = np.random.default_rng(8113).uniform(0.0, 9.0, size=(4, 5, 3))
    frames[2, 3, 1] = np.nan
    records = [SimpleNamespace(positions=frame, frame_id=i) for i, frame in enumerate(frames)]
    with pytest.raises(ValueError, match="frame 2 has non-finite coordinates"):
        henm_reference_moments(records, frames[0], cutoff=6.0, skin=2.0)


def test_edges_are_the_average_structure_pairs_within_the_cutoff():
    generator = np.random.default_rng(23590)
    base = generator.uniform(0.0, 30.0, size=(60, 3))
    frames = base + generator.normal(scale=0.2, size=(5, 60, 3))
    state = _reference_state(frames, cutoff=8.0)
    for cutoff in (4.0, 8.0):
        reference = finalize_henm_reference(state, cutoff=cutoff, temperature=310.0)
        average = reference.average_structure
        left, right = np.triu_indices(60, k=1)
        within = np.linalg.norm(average[right] - average[left], axis=1) <= cutoff
        np.testing.assert_array_equal(reference.edges, np.column_stack((left[within], right[within])))


def test_a_pair_at_exactly_the_cutoff_is_an_edge():
    state = HeteroENMMomentState(
        pairs=np.array([[0, 1]]), shift=np.array([5.0]), frame_count=2,
        shifted_sum=np.array([0.0]), shifted_square_sum=np.array([0.02]),
        average_structure=np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]),
    )
    assert finalize_henm_reference(state, cutoff=5.0, temperature=300.0).edges.tolist() == [[0, 1]]


def test_skin_must_cover_the_reference_frame_distance_to_the_average():
    # The first frame sits far from the average: its skin must be wide, or a
    # frame closer to the average must serve as the reference.
    generator = np.random.default_rng(6104)
    base = generator.uniform(0.0, 12.0, size=(8, 3))
    frames = base + generator.normal(scale=0.2, size=(30, 8, 3))
    frames[0] = base + generator.normal(scale=3.0, size=(8, 3))
    with pytest.raises(ValueError, match="reference_frame") as error:
        _reference_state(frames, cutoff=6.0, skin=2.0)
    # The skin the error asks for is enough.
    needed = float(re.search(r"skin to at least ([0-9.]+) A", str(error.value)).group(1))
    assert needed > 2.0
    wide = finalize_henm_reference(
        _reference_state(frames, cutoff=6.0, skin=needed), cutoff=6.0, temperature=310.0
    )
    near = finalize_henm_reference(
        _reference_state(frames, cutoff=6.0, skin=2.0, reference=5), cutoff=6.0, temperature=310.0
    )
    np.testing.assert_array_equal(near.edges, wide.edges)
    np.testing.assert_allclose(near.distance_std, wide.distance_std, rtol=1.0e-10)


def test_neighbor_pairs_match_brute_force_with_and_without_a_box():
    generator = np.random.default_rng(31197)
    positions = generator.uniform(0.0, 25.0, size=(200, 3))
    left, right = np.triu_indices(200, k=1)
    distance = np.linalg.norm(positions[right] - positions[left], axis=1)
    within = distance <= 6.0
    np.testing.assert_array_equal(
        neighbor_pairs(positions, 6.0), np.column_stack((left[within], right[within]))
    )
    # Far from the origin the search keeps its precision.
    np.testing.assert_array_equal(
        neighbor_pairs(positions + 1.0e5, 6.0), np.column_stack((left[within], right[within]))
    )
    box = np.array([25.0, 25.0, 25.0, 90.0, 90.0, 90.0])
    delta = positions[right] - positions[left]
    delta -= 25.0 * np.rint(delta / 25.0)
    periodic = np.linalg.norm(delta, axis=1) <= 6.0
    np.testing.assert_array_equal(
        neighbor_pairs(positions, 6.0, box), np.column_stack((left[periodic], right[periodic]))
    )


def _covariance(coordinates, edges, springs, temperature=310.0):
    hessian = network_hessian(coordinates, edges, springs)
    keep = grounded_coordinates(hessian, 1.0e-10)
    return network_covariance(coordinates, edges, springs, keep, temperature)


def test_two_bead_network_has_five_null_modes_and_analytic_edge_variance():
    coordinates = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    edges = np.array([[0, 1]], dtype=np.int32)
    spring = np.array([4.0])
    hessian = network_hessian(coordinates, edges, spring)
    assert np.array_equal(hessian, hessian.T)
    assert grounded_coordinates(hessian, 1.0e-10).size == 1
    # The null tolerance is relative to the largest pivot: a planar triangle
    # keeps its three internal coordinates however its springs are scaled.
    triangle = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.5, 2.5, 0.0]])
    stiff = network_hessian(triangle, np.array([[0, 1], [0, 2], [1, 2]]), np.array([1.0, 2.0, 3.0]))
    assert [grounded_coordinates(stiff * scale, 1.0e-10).size for scale in (1.0e-12, 1.0, 1.0e8)] == [3, 3, 3]
    variance = predicted_edge_variances(coordinates, edges, _covariance(coordinates, edges, spring))
    np.testing.assert_allclose(variance, [K_B_KCAL_PER_MOL_K * 310.0 / 4.0])


def test_disconnected_bonds_report_components_and_extra_nullity():
    coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]]
    )
    edges = np.array([[0, 1], [2, 3]], dtype=np.int32)
    keep = grounded_coordinates(network_hessian(coordinates, edges, np.ones(2)), 1.0e-10)
    assert 12 - keep.size == 10
    assert [component.tolist() for component in connected_components(4, edges)] == [[0, 1], [2, 3]]


def _dense_reference(coordinates, edges, springs, temperature):
    """Dense (E x 3n) extension, E^T K E, and the eigendecomposed kBT H^+."""
    displacement = coordinates[edges[:, 0]] - coordinates[edges[:, 1]]
    direction = displacement / np.linalg.norm(displacement, axis=1)[:, None]
    extension = np.zeros((edges.shape[0], coordinates.size))
    rows = np.arange(edges.shape[0])[:, None]
    dims = np.arange(3)[None, :]
    extension[rows, 3 * edges[:, 0, None] + dims] = direction
    extension[rows, 3 * edges[:, 1, None] + dims] = -direction
    hessian = extension.T @ (springs[:, None] * extension)
    hessian = 0.5 * (hessian + hessian.T)
    values, vectors = np.linalg.eigh(hessian)
    active = values > 1.0e-10 * max(float(np.max(np.abs(values))), 1.0)
    inverse = np.zeros_like(values)
    inverse[active] = 1.0 / values[active]
    covariance = K_B_KCAL_PER_MOL_K * temperature * (vectors * inverse[None, :]) @ vectors.T
    covariance = 0.5 * (covariance + covariance.T)
    return extension, hessian, covariance, int(np.count_nonzero(~active))


@pytest.mark.parametrize("n_sites, cutoff", [(12, 9.0), (40, 14.0), (90, 12.0)])
def test_grounded_covariance_matches_the_pseudoinverse_on_every_observable(n_sites, cutoff):
    # Random geometries at these cutoffs include floppy and disconnected parts.
    generator = np.random.default_rng(20164)
    coordinates = generator.uniform(0.0, 20.0, size=(n_sites, 3))
    left, right = np.triu_indices(n_sites, k=1)
    keep_pairs = np.linalg.norm(coordinates[left] - coordinates[right], axis=1) <= cutoff
    edges = np.column_stack((left[keep_pairs], right[keep_pairs])).astype(np.int32)
    springs = generator.uniform(0.1, 20.0, size=edges.shape[0])
    extension, dense_hessian, dense_covariance, dense_nullity = _dense_reference(
        coordinates, edges, springs, 310.0
    )
    hessian = network_hessian(coordinates, edges, springs)
    np.testing.assert_allclose(hessian, dense_hessian, rtol=0.0, atol=1.0e-12 * np.abs(dense_hessian).max())
    keep = grounded_coordinates(hessian, 1.0e-10)
    assert coordinates.size - keep.size == dense_nullity
    covariance = network_covariance(coordinates, edges, springs, keep, 310.0)
    scale = np.abs(dense_covariance).max()
    np.testing.assert_allclose(
        edge_covariance(coordinates, edges, covariance),
        extension @ dense_covariance @ extension.T,
        rtol=0.0,
        atol=1.0e-9 * scale,
    )
    np.testing.assert_allclose(
        predicted_edge_variances(coordinates, edges, covariance),
        np.einsum("ei,ij,ej->e", extension, dense_covariance, extension),
        rtol=1.0e-8,
        atol=1.0e-9 * scale,
    )
    # Compare squared RMSF: sqrt amplifies round-off at isolated sites.
    np.testing.assert_allclose(
        np.square(predicted_site_rmsf(covariance, hessian, keep, 310.0)),
        np.maximum(np.diag(dense_covariance).reshape(-1, 3).sum(axis=1), 0.0),
        rtol=0.0,
        atol=1.0e-8 * scale,
    )


def _union_find_components(n_sites, edges):
    """The replaced pure-Python union-find, kept as the labelling reference."""
    parent = list(range(n_sites))

    def root(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for a, b in edges:
        a, b = root(int(a)), root(int(b))
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups = {}
    for item in range(n_sites):
        groups.setdefault(root(item), []).append(item)
    return [groups[key] for key in sorted(groups)]




@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_connected_components_match_union_find_labelling(seed):
    generator = np.random.default_rng(seed)
    n_sites = int(generator.integers(1, 60))
    edges = generator.integers(0, n_sites, size=(int(generator.integers(0, 50)), 2))
    components = connected_components(n_sites, edges)
    assert [component.tolist() for component in components] == _union_find_components(n_sites, edges)
    assert all(component.dtype == np.int32 for component in components)


def _exact_reference(coordinates, edges, distance_std, temperature=310.0):
    """A reference whose rest lengths are the distances of ``coordinates``."""
    displacement = coordinates[edges[:, 0]] - coordinates[edges[:, 1]]
    return HeteroENMReference(
        edges=np.asarray(edges, dtype=np.int32),
        average_structure=np.asarray(coordinates, dtype=np.float64),
        rest_length=np.linalg.norm(displacement, axis=1),
        distance_std=np.asarray(distance_std, dtype=np.float64),
        frame_count=100,
        temperature=temperature,
    )


def _network_variances(coordinates, edges, springs, temperature=310.0):
    return predicted_edge_variances(
        coordinates, edges, _covariance(coordinates, edges, springs, temperature)
    )


def test_edge_covariance_matches_dense_extension_and_spring_sensitivity():
    # Five sites, all ten pairs: more edges than internal modes, so the edge
    # variances are coupled and the sensitivity matrix is dense.
    generator = np.random.default_rng(28547)
    coordinates = generator.uniform(0.0, 8.0, size=(5, 3))
    left, right = np.triu_indices(5, k=1)
    edges = np.column_stack((left, right)).astype(np.int32)
    springs = generator.uniform(0.5, 5.0, size=edges.shape[0])
    kbt = K_B_KCAL_PER_MOL_K * 310.0
    covariance = _covariance(coordinates, edges, springs)
    displacement = coordinates[left] - coordinates[right]
    direction = displacement / np.linalg.norm(displacement, axis=1)[:, None]
    extension = np.zeros((edges.shape[0], coordinates.size))
    rows = np.arange(edges.shape[0])[:, None]
    extension[rows, 3 * left[:, None] + np.arange(3)] = direction
    extension[rows, 3 * right[:, None] + np.arange(3)] = -direction
    g = edge_covariance(coordinates, edges, covariance)
    np.testing.assert_allclose(g, extension @ covariance @ extension.T, rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(
        np.diag(g), predicted_edge_variances(coordinates, edges, covariance), rtol=1.0e-12
    )
    # d var_e / d k_f = -G_ef^2 / kBT at fixed geometry.
    epsilon = 1.0e-4
    numeric = np.empty_like(g)
    for f in range(edges.shape[0]):
        step = np.zeros_like(springs)
        step[f] = epsilon * springs[f]
        numeric[:, f] = (
            _network_variances(coordinates, edges, springs + step)
            - _network_variances(coordinates, edges, springs - step)
        ) / (2.0 * step[f])
    np.testing.assert_allclose(numeric, -np.square(g) / kbt, rtol=1.0e-6, atol=1.0e-9)
    # K^1/2 G K^1/2 / kBT is the projector onto the non-null modes.
    leverage = np.sqrt(springs)[:, None] * g * np.sqrt(springs)[None, :] / kbt
    np.testing.assert_allclose(leverage @ leverage, leverage, atol=1.0e-12)
    np.testing.assert_allclose(np.trace(leverage), 3 * 5 - 6, rtol=1.0e-12)




def test_fitter_recovers_single_spring_variance():
    target_spring = 5.0
    target_std = np.sqrt(K_B_KCAL_PER_MOL_K * 310.0 / target_spring)
    reference = _exact_reference(
        np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), np.array([[0, 1]]), [target_std]
    )
    result = fit_hetero_enm(reference, HeteroENMSettings(fluctuation_tolerance=1.0e-10))
    assert result.termination == "converged" and result.converged
    np.testing.assert_allclose(result.spring_constants, [target_spring], rtol=1.0e-9)
    np.testing.assert_allclose(result.matched_fluctuations, [target_std], rtol=1.0e-9)
    assert result.iterations <= 10
    assert result.underconstrained_sites == (0, 1)
    assert (result.nullity, result.floppy_modes) == (5, 0)




def test_fitter_recovers_coupled_heterogeneous_springs():
    # Six sites, all fifteen pairs (twelve internal modes): every variance
    # depends on every spring. Targets come from known springs on a geometry
    # that realizes the rest lengths, so the fit must return those springs.
    generator = np.random.default_rng(2554)
    coordinates = generator.uniform(0.0, 10.0, size=(6, 3))
    left, right = np.triu_indices(6, k=1)
    edges = np.column_stack((left, right)).astype(np.int32)
    springs = np.exp(generator.uniform(np.log(0.05), np.log(50.0), size=edges.shape[0]))
    target = _network_variances(coordinates, edges, springs)
    result = fit_hetero_enm(
        _exact_reference(coordinates, edges, np.sqrt(target)),
        HeteroENMSettings(fluctuation_tolerance=1.0e-10),
    )
    assert result.converged and not np.any(result.pinned)
    np.testing.assert_allclose(result.spring_constants, springs, rtol=1.0e-7)
    assert result.iterations <= 40




def test_unreachable_variances_pin_springs_at_the_bounds():
    # A rigid triangle has as many edges as internal modes, so each edge is an
    # isolated spring: v_e = kBT / k_e. Targets beyond kBT / k_min and below
    # kBT / k_max pin those springs; the fit is still converged (KKT).
    kbt = K_B_KCAL_PER_MOL_K * 310.0
    settings = HeteroENMSettings(minimum_spring=0.01, maximum_spring=100.0)
    target = np.array([kbt / 5.0, 4.0 * kbt / 0.01, 0.25 * kbt / 100.0])
    coordinates = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.5, 2.5, 0.0]])
    edges = np.array([[0, 1], [0, 2], [1, 2]])
    result = fit_hetero_enm(_exact_reference(coordinates, edges, np.sqrt(target)), settings)
    assert result.converged
    np.testing.assert_allclose(result.spring_constants, [5.0, 0.01, 100.0], rtol=1.0e-6)
    assert result.pinned.tolist() == [0, -1, 1]
    assert (result.pinned_at_minimum, result.pinned_at_maximum) == (1, 1)
    # Pinned edges keep the model's own fluctuation, not the target's.
    np.testing.assert_allclose(
        result.matched_fluctuations, np.sqrt(kbt / result.spring_constants), rtol=1.0e-9
    )
    assert not np.allclose(result.matched_fluctuations[1:], np.sqrt(target[1:]))




def test_fit_reports_why_it_stopped_and_floppy_sites():
    # A bent three-site chain: two edges, one bending mode beyond the six
    # rigid-body modes, and every site has fewer than three edges.
    coordinates = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 1.8, 0.0]])
    edges = np.array([[0, 1], [1, 2]])
    reference = _exact_reference(coordinates, edges, [0.3, 0.05])
    stopped = fit_hetero_enm(reference, HeteroENMSettings(max_iterations=1))
    assert stopped.termination == "max_iterations" and not stopped.converged
    assert stopped.iterations == 1 and len(stopped.mismatch_history) == 2
    result = fit_hetero_enm(reference)
    assert result.converged
    assert (result.nullity, result.floppy_modes) == (7, 1)
    assert result.underconstrained_sites == (0, 1, 2)
    # Straight, the chain has only five rigid-body modes (no spin about its
    # axis) and two bending modes.
    straight = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    result = fit_hetero_enm(_exact_reference(straight, edges, [0.3, 0.05]), HeteroENMSettings(max_iterations=1))
    assert (result.nullity, result.floppy_modes) == (7, 2)




def test_tubulin_dimer_fit_is_unique_and_restarts_in_place():
    # Real frustrated-looking data: a third of the springs end at k_min.
    # At the fixed average structure the problem is convex, so every start
    # reaches the same network.
    reference = load_henm_reference(TUBULIN / "ed_35A_reference.npz")
    fits = [fit_hetero_enm(reference, HeteroENMSettings(initial_spring=k0)) for k0 in (0.2, 2.0, 200.0)]
    assert all(fit.converged for fit in fits)
    assert (fits[1].pinned_at_minimum, fits[1].pinned_at_maximum) == (112, 0)
    for fit in fits[::2]:
        np.testing.assert_array_equal(fit.pinned, fits[1].pinned)
        np.testing.assert_allclose(fit.spring_constants, fits[1].spring_constants, rtol=1.0e-4)
    restarted = fit_hetero_enm(reference, initial_k=fits[1].spring_constants)
    assert restarted.converged and restarted.iterations == 0
    np.testing.assert_array_equal(restarted.spring_constants, fits[1].spring_constants)


def test_one_newton_step_changes_no_spring_by_more_than_the_ratio():
    reference = load_henm_reference(TUBULIN / "ed_35A_reference.npz")
    result = fit_hetero_enm(reference, HeteroENMSettings(max_spring_ratio=1.5, max_iterations=1))
    ratio = np.maximum(result.spring_constants / 2.0, 2.0 / result.spring_constants)
    assert ratio.max() <= 1.5 * (1.0 + 1.0e-12) and ratio.max() > 1.4


def test_tubulin_dimer_fit_without_floppy_modes():
    reference = load_henm_reference(TUBULIN / "ed_50A_reference.npz")
    result = fit_hetero_enm(reference)
    assert result.converged
    assert (result.nullity, result.floppy_modes) == (6, 0)
    assert (result.pinned_at_minimum, result.pinned_at_maximum) == (172, 0)


def _reader_reference(path, trajectory_format, cutoff, n_frames=0):
    reader = MPITrajReader(trajectory_files=[path], trajectory_format=trajectory_format)
    inspection = reader.open_full()
    plan = reader.scan(n_frames=n_frames, inspection_universe=inspection)
    first = np.array(inspection.trajectory[plan.frame_ids[0]].positions, dtype=np.float64)
    state = henm_reference_moments(reader.iter_local(), first, cutoff=cutoff, skin=5.0)
    return plan, finalize_henm_reference(state, cutoff=cutoff, temperature=300.0)


@needs_openmscg_fixtures
def test_lesson06_arps_moments_match_documented_openmscg_regression():
    plan, reference = _reader_reference(FIXTURES / "cg_arps.lammpstrj", "LAMMPSDUMP", 60.0)
    assert len(plan.frame_ids) == 202
    np.testing.assert_array_equal(
        reference.edges + 1,
        [
            [1, 2], [1, 4], [1, 5], [1, 6], [2, 3],
            [2, 6], [3, 6], [3, 7], [4, 6], [6, 7],
        ],
    )
    # OpenMSCG's rest lengths are the mean distances; the average-structure
    # distances are shorter by about the transverse variance over r.
    openmscg_mean_distance = np.array(
        [51.425, 37.703, 42.749, 45.337, 39.179, 48.571, 37.023, 38.097, 44.173, 25.916]
    )
    assert np.all(reference.rest_length <= openmscg_mean_distance + 5.0e-4)
    np.testing.assert_allclose(reference.rest_length, openmscg_mean_distance, atol=0.1)
    np.testing.assert_allclose(
        reference.distance_std,
        [0.550, 0.417, 0.457, 0.417, 0.645, 0.395, 0.372, 0.467, 0.354, 0.277],
        atol=5.0e-4,
    )


@needs_openmscg_fixtures
def test_legacy_three_bead_and_atp_inputs_use_shared_reader():
    cases = [
        (FIXTURES / "3b_cg.lammpstrj", "LAMMPSDUMP", 3, 100),
        (FIXTURES / "atp_cg.trr", "TRR", 12, 5),
    ]
    for path, trajectory_format, n_sites, n_frames in cases:
        _, reference = _reader_reference(path, trajectory_format, 1.0e3, n_frames=n_frames)
        assert reference.frame_count == n_frames
        assert reference.edges.shape == (n_sites * (n_sites - 1) // 2, 2)
        assert np.all(np.isfinite(reference.rest_length))
        assert np.all(np.isfinite(reference.distance_std))
