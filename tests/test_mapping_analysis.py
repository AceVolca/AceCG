from __future__ import annotations

import itertools

import numpy as np
import MDAnalysis as mda
import pytest

from AceCG.analysis.mapping import (
    MappingProblem,
    accumulate_fluctuation_frames,
    ensemble_dynamic_gram,
    evaluate_mapping_objective,
    init_fluctuation_moments,
    pca_dynamic_gram,
)
from AceCG.configs.mapping_config import (
    ContiguousMappingConstraints,
    MappingObjectiveConfig,
    UnrestrictedMappingOptions,
)
from AceCG.solvers.mapping import solve_contiguous_mapping, solve_unrestricted_mapping
from AceCG.topology.cgmap import CGMapSpec
from AceCG.topology.cgmap_builder import build_mapping_from_solution

from repo_assets import OPENMSCG_FIXTURES, needs_openmscg_fixtures


def _problem(features: np.ndarray, *, chains=None, positions=None, objective=None):
    features = np.asarray(features, dtype=np.float64)
    n_items = features.shape[0]
    return MappingProblem(
        dynamic_gram=features @ features.T,
        equilibrium_positions=None if positions is None else np.asarray(positions, dtype=np.float64),
        item_weights=np.ones(n_items),
        chain_ids=np.zeros(n_items, dtype=np.int32) if chains is None else np.asarray(chains),
        residue_ids=np.arange(n_items),
        allowed_site_domains=None,
        objective=objective or MappingObjectiveConfig(),
    )


def _streamed(blocks, *, shift=None, frames_per_update=None, weighting="equal_trajectory"):
    moments = []
    for block in blocks:
        item = init_fluctuation_moments(block[0] if shift is None else shift)
        step = block.shape[0] if frames_per_update is None else frames_per_update
        for start in range(0, block.shape[0], step):
            accumulate_fluctuation_frames(item, block[start : start + step])
        moments.append(item)
    return ensemble_dynamic_gram(moments, ensemble_weighting=weighting)


def test_streamed_gram_matches_centred_features_at_absolute_coordinates():
    # Aligned protein trajectories sit hundreds of Angstrom from the origin
    # with Angstrom-scale fluctuations: the regime where a raw second moment
    # would cancel catastrophically.
    generator = np.random.default_rng(14902)
    structure = generator.uniform(600.0, 900.0, size=(9, 3))
    coordinates = structure + generator.normal(scale=0.8, size=(57, 9, 3))
    centred = coordinates - coordinates.mean(axis=0)
    flattened = centred.transpose(1, 0, 2).reshape(9, -1)
    expected = flattened @ flattened.T / coordinates.shape[0]
    for frames_per_update in (1, 5, 64):
        gram, mean = _streamed((coordinates,), frames_per_update=frames_per_update)
        np.testing.assert_allclose(gram, expected, rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(mean, coordinates.mean(axis=0), rtol=0.0, atol=1.0e-10)
    shifted, _ = _streamed((coordinates,), shift=structure)
    np.testing.assert_allclose(shifted, expected, rtol=1.0e-11, atol=1.0e-11)


def test_streamed_and_full_pca_grams_have_same_objective():
    generator = np.random.default_rng(14902)
    coordinates = generator.normal(size=(40, 7, 3))
    direct, _ = _streamed((coordinates,))
    centered = coordinates - np.mean(coordinates, axis=0, keepdims=True)
    cartesian = centered.reshape(coordinates.shape[0], -1)
    covariance = cartesian.T @ cartesian / coordinates.shape[0]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    pca = pca_dynamic_gram(vectors[:, order], np.maximum(values[order], 0.0))
    labels = np.array([0, 0, 1, 1, 1, 2, 2], dtype=np.int32)

    def objective(gram):
        problem = MappingProblem(
            dynamic_gram=gram,
            equilibrium_positions=None,
            item_weights=np.ones(7),
            chain_ids=np.zeros(7, dtype=np.int32),
            residue_ids=np.arange(7),
            allowed_site_domains=None,
            objective=MappingObjectiveConfig(),
        )
        return evaluate_mapping_objective(problem, labels)["total"]

    np.testing.assert_allclose(objective(direct), objective(pca), rtol=1.0e-11, atol=1.0e-11)


def test_ensemble_gram_centres_each_trajectory_before_equal_weighting():
    base = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.2, 0.0], [1.0, -0.2, 0.0]],
        ]
    )
    shifted = base + np.array([20.0, -7.0, 3.0])[None, None, :]
    combined, mean = _streamed((base, shifted))
    single, _ = _streamed((base,))

    def separation(gram):
        return gram[0, 0] + gram[1, 1] - 2.0 * gram[0, 1]

    np.testing.assert_allclose(separation(combined), separation(single))
    np.testing.assert_allclose(mean, np.mean(np.stack((base, shifted)), axis=(0, 1)))


def test_weighted_scatter_matches_direct_cluster_loop():
    features = np.array([[0.0], [1.0], [4.0], [7.0]])
    problem = MappingProblem(
        dynamic_gram=features @ features.T,
        equilibrium_positions=None,
        item_weights=np.array([1.0, 2.0, 1.0, 3.0]),
        chain_ids=np.zeros(4),
        residue_ids=np.arange(4),
        allowed_site_domains=None,
        objective=MappingObjectiveConfig(),
    )
    labels = np.array([0, 0, 1, 1])
    expected = 0.0
    for indices in (np.array([0, 1]), np.array([2, 3])):
        weights = problem.item_weights[indices]
        mean = np.average(features[indices], axis=0, weights=weights)
        expected += np.sum(weights[:, None] * np.square(features[indices] - mean))
    np.testing.assert_allclose(evaluate_mapping_objective(problem, labels)["total"], expected)


def test_contiguous_dynamic_program_matches_all_small_partitions():
    features = np.array([[0.0], [0.2], [2.0], [2.2], [8.0], [8.1]])
    problem = _problem(features)
    solved = solve_contiguous_mapping(problem, 3)
    candidates = []
    for cuts in itertools.combinations(range(1, len(features)), 2):
        labels = np.empty(len(features), dtype=np.int32)
        starts = (0,) + cuts
        ends = cuts + (len(features),)
        for site, (start, end) in enumerate(zip(starts, ends)):
            labels[start:end] = site
        candidates.append(evaluate_mapping_objective(problem, labels)["total"])
    np.testing.assert_allclose(solved.objective_terms["total"], min(candidates))
    assert [group.tolist() for group in solved.groups] == [[0, 1], [2, 3], [4, 5]]


def test_contiguous_solver_honors_chains_and_cut_constraints():
    features = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    problem = _problem(features, chains=["A", "A", "A", "B", "B", "B"])
    constraints = ContiguousMappingConstraints(required_cuts={"A": (1,)})
    solved = solve_contiguous_mapping(problem, 4, constraints)
    assert all(len(set(problem.chain_ids[group])) == 1 for group in solved.groups)
    assert any(group.tolist() == [0] for group in solved.groups)


def test_multichain_contiguous_solver_matches_exhaustive_site_allocation():
    generator = np.random.default_rng(30755)
    features = generator.normal(size=(7, 2))
    chains = ["A", "A", "A", "A", "B", "B", "B"]
    problem = _problem(features, chains=chains)
    n_sites = 4
    solved = solve_contiguous_mapping(problem, n_sites)
    chain_slices = {"A": range(0, 4), "B": range(4, 7)}
    best = np.inf
    for count_a in range(1, n_sites):
        count_b = n_sites - count_a
        if count_a > 4 or count_b > 3:
            continue
        for cuts_a in itertools.combinations(range(1, 4), count_a - 1):
            for cuts_b in itertools.combinations(range(5, 7), count_b - 1):
                labels = np.empty(7, dtype=np.int32)
                bounds_a = (0,) + cuts_a + (4,)
                bounds_b = (4,) + cuts_b + (7,)
                site = 0
                for start, end in zip(bounds_a[:-1], bounds_a[1:]):
                    labels[start:end] = site
                    site += 1
                for start, end in zip(bounds_b[:-1], bounds_b[1:]):
                    labels[start:end] = site
                    site += 1
                best = min(
                    best, evaluate_mapping_objective(problem, labels)["total"]
                )
    np.testing.assert_allclose(solved.objective_terms["total"], best)


def test_contiguous_solver_keeps_fixed_singletons_alone():
    features = np.array([[0.0], [0.1], [0.2], [0.3], [5.0], [5.1]])
    problem = _problem(features)
    constraints = ContiguousMappingConstraints(fixed_singletons=(2,))
    solved = solve_contiguous_mapping(problem, 3, constraints)
    assert any(group.tolist() == [2] for group in solved.groups)
    labels = solved.labels
    brute = np.inf
    for cuts in itertools.combinations(range(1, 6), 2):
        candidate = np.empty(6, dtype=np.int32)
        starts = (0,) + cuts
        ends = cuts + (6,)
        for site, (start, end) in enumerate(zip(starts, ends)):
            candidate[start:end] = site
        if np.count_nonzero(candidate == candidate[2]) != 1:
            continue
        brute = min(brute, evaluate_mapping_objective(problem, candidate)["total"])
    np.testing.assert_allclose(solved.objective_terms["total"], brute)


def test_second_chain_site_domains_depend_on_first_chain_allocation():
    # Chain B items are banned from middle labels, so their feasibility depends
    # on how many sites chain A consumed. Reusing one chain-B DP across label
    # offsets would wrongly declare the problem infeasible.
    features = np.array([[0.0], [0.1], [10.0], [10.1], [20.0], [20.1], [30.0]])
    chains = np.asarray(["A", "A", "A", "A", "B", "B", "B"])
    allowed = np.ones((7, 4), dtype=bool)
    allowed[4:, 1] = False
    allowed[4:, 2] = False
    problem = MappingProblem(
        dynamic_gram=features @ features.T,
        equilibrium_positions=None,
        item_weights=np.ones(7),
        chain_ids=chains,
        residue_ids=np.arange(7),
        allowed_site_domains=allowed,
        objective=MappingObjectiveConfig(),
    )
    solved = solve_contiguous_mapping(problem, 4)
    assert bool(np.all(allowed[np.arange(7), solved.labels]))
    # Chain B must be one site with the last label, so chain A takes three.
    assert solved.labels[4:].tolist() == [3, 3, 3]
    expected = np.array([0, 0, 1, 2, 3, 3, 3], dtype=np.int32)
    np.testing.assert_allclose(
        solved.objective_terms["total"],
        evaluate_mapping_objective(problem, expected)["total"],
    )


def test_multichain_allowed_site_domains_match_exhaustive_optimum():
    # Two chains force stage-two states with nonzero label offsets, so this
    # exercises the per-offset chain re-solve that offset-free reuse must not
    # replace when site domains are present.
    generator = np.random.default_rng(29405)
    n_sites = 4
    for trial in range(6):
        features = generator.normal(size=(7, 2))
        chains = ["A", "A", "A", "A", "B", "B", "B"]
        allowed = generator.integers(0, 2, size=(7, n_sites)).astype(bool)
        allowed[np.arange(7), generator.integers(0, n_sites, size=7)] = True
        problem = MappingProblem(
            dynamic_gram=features @ features.T,
            equilibrium_positions=None,
            item_weights=np.ones(7),
            chain_ids=np.asarray(chains),
            residue_ids=np.arange(7),
            allowed_site_domains=allowed,
            objective=MappingObjectiveConfig(),
        )
        best = np.inf
        for count_a in range(1, n_sites):
            count_b = n_sites - count_a
            if count_a > 4 or count_b > 3:
                continue
            for cuts_a in itertools.combinations(range(1, 4), count_a - 1):
                for cuts_b in itertools.combinations(range(5, 7), count_b - 1):
                    labels = np.empty(7, dtype=np.int32)
                    bounds_a = (0,) + cuts_a + (4,)
                    bounds_b = (4,) + cuts_b + (7,)
                    site = 0
                    for start, end in zip(bounds_a[:-1], bounds_a[1:]):
                        labels[start:end] = site
                        site += 1
                    for start, end in zip(bounds_b[:-1], bounds_b[1:]):
                        labels[start:end] = site
                        site += 1
                    if not np.all(allowed[np.arange(7), labels]):
                        continue
                    best = min(
                        best, evaluate_mapping_objective(problem, labels)["total"]
                    )
        if not np.isfinite(best):
            with pytest.raises(ValueError):
                solve_contiguous_mapping(problem, n_sites)
            continue
        solved = solve_contiguous_mapping(problem, n_sites)
        assert bool(np.all(allowed[np.arange(7), solved.labels]))
        np.testing.assert_allclose(solved.objective_terms["total"], best)


def test_contiguous_solver_respects_allowed_site_domains():
    features = np.array([[0.0], [0.1], [4.0], [4.1], [8.0], [8.1]])
    allowed = np.ones((6, 3), dtype=bool)
    # Force the middle residues out of the last site so the unconstrained
    # optimum (one site per feature cluster) becomes infeasible only if the
    # solver actually consults the domains.
    allowed[4, 0] = False
    allowed[1, 1] = False
    problem = MappingProblem(
        dynamic_gram=features @ features.T,
        equilibrium_positions=None,
        item_weights=np.ones(6),
        chain_ids=np.zeros(6, dtype=np.int32),
        residue_ids=np.arange(6),
        allowed_site_domains=allowed,
        objective=MappingObjectiveConfig(),
    )
    solved = solve_contiguous_mapping(problem, 3)
    assert bool(np.all(allowed[np.arange(6), solved.labels]))
    brute = np.inf
    for cuts in itertools.combinations(range(1, 6), 2):
        candidate = np.empty(6, dtype=np.int32)
        starts = (0,) + cuts
        ends = cuts + (6,)
        for site, (start, end) in enumerate(zip(starts, ends)):
            candidate[start:end] = site
        if not np.all(allowed[np.arange(6), candidate]):
            continue
        brute = min(brute, evaluate_mapping_objective(problem, candidate)["total"])
    np.testing.assert_allclose(solved.objective_terms["total"], brute)


def test_unrestricted_solver_is_seeded_and_objective_never_increases():
    features = np.array([[0.0], [0.1], [4.0], [4.1], [8.0], [8.1]])
    objective = MappingObjectiveConfig(fragment_weight=0.05)
    problem = _problem(features, objective=objective)
    options = UnrestrictedMappingOptions(
        n_starts=2,
        seeds=(20437, 18098),
        max_lloyd_passes=20,
        max_refinement_passes=10,
    )
    left = solve_unrestricted_mapping(problem, 3, options, np.random.default_rng(25870))
    right = solve_unrestricted_mapping(problem, 3, options, np.random.default_rng(25870))
    np.testing.assert_array_equal(left.labels, right.labels)
    history = np.asarray(left.diagnostics["objective_history"])
    assert np.all(np.diff(history) <= 1.0e-12)
    assert all(group.size > 0 for group in left.groups)
    best = left.objective_terms["total"]
    assert all(
        item["objective"] <= best * 1.01 + options.objective_tolerance
        for item in left.diagnostics["top_solutions"]
    )
    assert all(len(item["labels"]) == problem.n_items for item in left.diagnostics["top_solutions"])


@pytest.mark.parametrize("seed", [20214, 10643, 559, 28328])
def test_incremental_refinement_matches_exact_weighted_objective_and_local_moves(seed):
    # Two feature clusters interleave along each chain. The Lloyd start ignores
    # the fragment term, so it splits the chains and refinement must move items;
    # its incrementally tracked objective must then equal the exact one.
    cluster = np.array([0.0, 5.0, 0.0, 5.0, 0.0, 5.0])
    features = np.column_stack(
        (np.r_[cluster, cluster] + np.linspace(0.0, 0.5, 12), np.linspace(0.0, 1.2, 12) % 0.7)
    )
    positions = np.column_stack((features, np.arange(12, dtype=float) * 0.1))
    problem = MappingProblem(
        dynamic_gram=features @ features.T,
        equilibrium_positions=positions,
        item_weights=np.linspace(0.6, 2.2, 12),
        chain_ids=np.array(["A"] * 6 + ["B"] * 6),
        residue_ids=np.r_[np.arange(1, 7), np.arange(1, 7)],
        allowed_site_domains=None,
        objective=MappingObjectiveConfig(
            dynamic_weight=1.0,
            geometry_weight=0.3,
            fragment_weight=20.0,
            normalization="legacy_pairwise",
        ),
    )
    options = UnrestrictedMappingOptions(seeds=(seed,), max_refinement_passes=20)
    solution = solve_unrestricted_mapping(problem, 3, options, np.random.default_rng(0))
    labels = solution.labels
    diagnostics = solution.diagnostics
    assert diagnostics["accepted_moves"] > 0
    exact = evaluate_mapping_objective(problem, labels)["total"]
    np.testing.assert_allclose(
        diagnostics["objective_history"][-1], exact, rtol=1.0e-12, atol=1.0e-12
    )
    assert diagnostics["local_optimum"]
    for item in range(problem.n_items):
        old_site = int(labels[item])
        if np.count_nonzero(labels == old_site) == 1:
            continue
        for new_site in range(3):
            if new_site == old_site:
                continue
            candidate = labels.copy()
            candidate[item] = new_site
            candidate_value = evaluate_mapping_objective(problem, candidate)["total"]
            assert candidate_value >= exact - options.objective_tolerance


def test_mapping_solution_authors_roundtrippable_yaml_with_full_item_masses():
    universe = mda.Universe.empty(3, n_residues=3, atom_resindex=[0, 1, 2])
    universe.add_TopologyAttr("masses", [10.0, 20.0, 30.0])
    universe.add_TopologyAttr("charges", [0.0, 0.0, 0.0])
    solution = solve_contiguous_mapping(_problem(np.array([[0.0], [0.1], [4.0]])), 2)
    mapping = build_mapping_from_solution(
        universe,
        solution,
        [0, 1, 2],
        x_weight="ones",
        force_policy="sum",
        item_masses=[10.0, 20.0, 30.0],
    )
    spec = CGMapSpec.from_mapping(mapping, n_atoms=3, masses=np.array([10.0, 20.0, 30.0]))
    np.testing.assert_allclose(spec.site_masses_array(), [30.0, 30.0])
    assert spec.n_sites == 2


@pytest.mark.scientific_regression
@needs_openmscg_fixtures
def test_legacy_372_residue_ed_fixture_in_named_pairwise_mode():
    root = OPENMSCG_FIXTURES / "edcg"
    vectors = np.load(root / "edcg_rpc1_pc.npy")
    values = np.load(root / "edcg_rpc1_ev.npy")
    problem = MappingProblem(
        dynamic_gram=pca_dynamic_gram(vectors, values, n_modes=24),
        equilibrium_positions=None,
        item_weights=np.ones(372),
        chain_ids=np.zeros(372, dtype=np.int32),
        residue_ids=np.arange(372),
        allowed_site_domains=None,
        objective=MappingObjectiveConfig(normalization="legacy_pairwise"),
    )
    solved = solve_contiguous_mapping(problem, 10)
    assert [[int(group[0]), int(group[-1])] for group in solved.groups] == [
        [0, 44],
        [45, 89],
        [90, 135],
        [136, 192],
        [193, 238],
        [239, 285],
        [286, 295],
        [296, 321],
        [322, 358],
        [359, 371],
    ]
    np.testing.assert_allclose(solved.objective_terms["total"] / 30.0, 179.92686, atol=1.0)
