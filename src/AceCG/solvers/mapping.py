"""Exact contiguous and seeded unrestricted solvers for ``MappingProblem``."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..analysis.mapping import (
    MappingProblem,
    MappingSolution,
    chain_run_counts,
    evaluate_mapping_objective,
    mapping_groups,
)
from ..configs.mapping_config import ContiguousMappingConstraints, UnrestrictedMappingOptions


def _check_site_count(problem: MappingProblem, n_sites: int) -> None:
    """Where a requested site count meets the problem; ``MappingProblem`` owns the rest."""
    if n_sites < 1 or n_sites > problem.n_items:
        raise ValueError("n_sites must lie between one and the number of items")
    allowed = problem.allowed_site_domains
    if allowed is not None and np.asarray(allowed).shape[1] != n_sites:
        raise ValueError("allowed_site_domains must have exactly n_sites columns")


def solve_contiguous_mapping(
    problem: MappingProblem,
    n_sites: int,
    constraints: Optional[ContiguousMappingConstraints] = None,
) -> MappingSolution:
    """Solve the multi-chain contiguous mapping exactly by dynamic programming."""
    constraints = constraints or ContiguousMappingConstraints()
    _check_site_count(problem, n_sites)
    allowed = problem.allowed_site_domains

    chains = _chain_indices(problem)
    if n_sites < len(chains):
        raise ValueError("a contiguous mapping needs at least one site per chain")
    # Stage one solves each chain exactly for every feasible site count in a
    # single DP pass (the DP table rows are exactly the per-count optima).
    # Stage two allocates the total site count across chains. Site-domain
    # constraints couple a chain's interval costs to its absolute site labels,
    # so only in that case must the chain DP be repeated per label offset.
    states: dict[int, tuple[float, list[list[np.ndarray]]]] = {0: (0.0, [])}
    chain_interval_costs = [
        _interval_cost_matrix(
            problem, _prefix_statistics(problem, indices), int(indices.size)
        )
        for _, indices in chains
    ]
    for chain_position, (chain_id, indices) in enumerate(chains):
        next_states: dict[int, tuple[float, list[list[np.ndarray]]]] = {}
        remaining_chains = len(chains) - chain_position - 1
        offset_free_counts: Optional[dict[int, tuple[float, list[np.ndarray]]]] = None
        for used_sites, (base_cost, prior_groups) in sorted(states.items()):
            max_for_chain = min(int(indices.size), n_sites - used_sites - remaining_chains)
            if max_for_chain < 1:
                continue
            if allowed is None:
                # Ascending used_sites means the first state has the largest
                # feasible count, so one chain DP serves every later state.
                if offset_free_counts is None:
                    offset_free_counts = _solve_one_chain(
                        problem,
                        chain_id,
                        indices,
                        max_for_chain,
                        label_offset=used_sites,
                        constraints=constraints,
                        interval_costs=chain_interval_costs[chain_position],
                    )
                solved_counts = offset_free_counts
            else:
                solved_counts = _solve_one_chain(
                    problem,
                    chain_id,
                    indices,
                    max_for_chain,
                    label_offset=used_sites,
                    constraints=constraints,
                    interval_costs=chain_interval_costs[chain_position],
                )
            for count, (chain_cost, chain_groups) in solved_counts.items():
                # Pruning only: an over-budget count would create a state that
                # can never reach n_sites and dies in a later chain iteration.
                if count > max_for_chain:
                    continue
                new_used = used_sites + count
                candidate = (base_cost + chain_cost, prior_groups + [chain_groups])
                current = next_states.get(new_used)
                if current is None or candidate[0] < current[0] - 1.0e-12:
                    next_states[new_used] = candidate
        states = next_states
    if n_sites not in states:
        raise ValueError("no contiguous mapping satisfies the requested hard constraints")

    _, nested_groups = states[n_sites]
    groups = tuple(group for chain_groups in nested_groups for group in chain_groups)
    labels = np.empty(problem.n_items, dtype=np.int32)
    for site, group in enumerate(groups):
        labels[group] = site
    terms = evaluate_mapping_objective(problem, labels)
    return MappingSolution(
        labels=labels,
        groups=groups,
        objective_terms=terms,
        solver="contiguous_dynamic_programming",
        seed=None,
        diagnostics={
            "exact": True,
            "site_sizes": [int(group.size) for group in groups],
            "chain_run_counts": chain_run_counts(problem, labels, n_sites=n_sites).tolist(),
        },
    )


def _solve_one_chain(
    problem: MappingProblem,
    chain_id: Any,
    indices: np.ndarray,
    max_sites: int,
    *,
    label_offset: int,
    constraints: ContiguousMappingConstraints,
    interval_costs: np.ndarray,
) -> dict[int, tuple[float, list[np.ndarray]]]:
    """Solve one chain exactly for every site count from one to ``max_sites``.

    Row ``k`` of the DP table is the exact optimum for ``k`` sites, so a single
    pass yields the cost and backtracked groups for every feasible count.
    """
    n_items = int(indices.size)
    inf = float("inf")
    dp = np.full((max_sites + 1, n_items + 1), inf, dtype=np.float64)
    back = np.full((max_sites + 1, n_items + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    required = set(_constraint_values(constraints.required_cuts, chain_id))
    forbidden = set(_constraint_values(constraints.forbidden_cuts, chain_id))
    if required & forbidden:
        return {}
    local_of_global = {int(global_id): local for local, global_id in enumerate(indices.tolist())}
    singleton_local = {
        local_of_global[item]
        for item in constraints.fixed_singletons
        if int(item) in local_of_global
    }
    singleton_prefix = np.zeros(n_items + 1, dtype=np.int32)
    if singleton_local:
        singleton_prefix[np.asarray(sorted(singleton_local), dtype=np.int32) + 1] = 1
        singleton_prefix = np.cumsum(singleton_prefix)
    allowed = None if problem.allowed_site_domains is None else np.asarray(problem.allowed_site_domains, dtype=bool)

    for sites_used in range(1, max_sites + 1):
        label = label_offset + sites_used - 1
        disallowed_prefix = None
        if allowed is not None:
            disallowed_prefix = np.r_[
                0,
                np.cumsum(~allowed[indices, label], dtype=np.int32),
            ]
        for end in range(1, n_items + 1):
            if end < n_items and end in forbidden:
                continue
            start_min = max(0, end - (constraints.max_site_size or n_items))
            start_max = end - constraints.min_site_size
            if start_max < start_min:
                continue
            starts = np.arange(start_min, start_max + 1, dtype=np.int32)
            valid = np.isfinite(dp[sites_used - 1, starts])
            if forbidden:
                valid &= (starts == 0) | ~np.isin(starts, tuple(forbidden))
            required_before_end = [cut for cut in required if cut < end]
            if required_before_end:
                valid &= starts >= max(required_before_end)
            singleton_counts = singleton_prefix[end] - singleton_prefix[starts]
            valid &= (singleton_counts == 0) | (
                (singleton_counts == 1) & ((end - starts) == 1)
            )
            if disallowed_prefix is not None:
                valid &= (disallowed_prefix[end] - disallowed_prefix[starts]) == 0
            if not np.any(valid):
                continue
            candidate_starts = starts[valid]
            candidate_costs = (
                dp[sites_used - 1, candidate_starts]
                + interval_costs[candidate_starts, end]
            )
            best_position = int(np.argmin(candidate_costs))
            dp[sites_used, end] = float(candidate_costs[best_position])
            back[sites_used, end] = int(candidate_starts[best_position])
    solutions: dict[int, tuple[float, list[np.ndarray]]] = {}
    for count in range(1, max_sites + 1):
        if not np.isfinite(dp[count, n_items]):
            continue
        groups: list[np.ndarray] = []
        end = n_items
        for sites_used in range(count, 0, -1):
            start = int(back[sites_used, end])
            groups.append(indices[start:end].astype(np.int32, copy=True))
            end = start
        groups.reverse()
        solutions[count] = (float(dp[count, n_items]), groups)
    return solutions


def solve_unrestricted_mapping(
    problem: MappingProblem,
    n_sites: int,
    options: Optional[UnrestrictedMappingOptions],
    rng: np.random.Generator,
) -> MappingSolution:
    """Return the best-found unrestricted mapping from deterministic starts."""
    options = options or UnrestrictedMappingOptions()
    _check_site_count(problem, n_sites)
    allowed = (
        np.ones((problem.n_items, n_sites), dtype=bool)
        if problem.allowed_site_domains is None
        else np.asarray(problem.allowed_site_domains, dtype=bool)
    )
    if options.seeds:
        seeds = tuple(int(seed) for seed in options.seeds)
    else:
        seeds = tuple(
            int(seed)
            for seed in rng.integers(0, np.iinfo(np.uint32).max, size=options.n_starts)
        )

    kernel = _lloyd_kernel(problem)
    geometry_gram = None
    if problem.equilibrium_positions is not None:
        geometry = np.asarray(problem.equilibrium_positions, dtype=np.float64)
        geometry_gram = geometry @ geometry.T
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        run_rng = np.random.default_rng(seed)
        labels, lloyd_passes = _lloyd_initialization(
            problem,
            n_sites,
            allowed,
            run_rng,
            options,
            kernel,
        )
        labels, refinement_passes, accepted_moves, history, local_optimum = _refine_labels(
            problem,
            labels,
            allowed,
            options,
            geometry_gram=geometry_gram,
        )
        terms = evaluate_mapping_objective(problem, labels)
        runs.append(
            {
                "labels": labels.copy(),
                "seed": seed,
                "terms": terms,
                "lloyd_passes": lloyd_passes,
                "refinement_passes": refinement_passes,
                "accepted_moves": accepted_moves,
                "history": history,
                "local_optimum": local_optimum,
            }
        )
    runs.sort(key=lambda run: (float(run["terms"]["total"]), int(run["seed"])))
    best = runs[0]
    best_objective = float(best["terms"]["total"])
    retention_limit = best_objective + max(
        abs(best_objective) * options.retain_relative_objective,
        options.objective_tolerance,
    )
    top = [
        run for run in runs
        if float(run["terms"]["total"]) <= retention_limit
    ][: options.retain_top]
    agreements = [
        _partition_agreement(best["labels"], candidate["labels"])
        for candidate in top
    ]
    labels = np.asarray(best["labels"], dtype=np.int32)
    groups = mapping_groups(labels, n_sites=n_sites)
    diagnostics = {
        "exact": False,
        "local_optimum": bool(best["local_optimum"]),
        "lloyd_passes": int(best["lloyd_passes"]),
        "refinement_passes": int(best["refinement_passes"]),
        "accepted_moves": int(best["accepted_moves"]),
        "objective_history": [float(value) for value in best["history"]],
        "site_sizes": [int(group.size) for group in groups],
        "chain_run_counts": chain_run_counts(problem, labels, n_sites=n_sites).tolist(),
        "top_solutions": [
            {
                "seed": int(candidate["seed"]),
                "objective": float(candidate["terms"]["total"]),
                "agreement_with_best": float(agreement),
                "labels": np.asarray(candidate["labels"], dtype=np.int32).tolist(),
                "groups": [
                    group.tolist()
                    for group in mapping_groups(candidate["labels"], n_sites=n_sites)
                ],
            }
            for candidate, agreement in zip(top, agreements)
        ],
        "retained_relative_objective": float(options.retain_relative_objective),
    }
    return MappingSolution(
        labels=labels,
        groups=groups,
        objective_terms=best["terms"],
        solver="unrestricted_seeded_multistart",
        seed=int(best["seed"]),
        diagnostics=diagnostics,
    )


def _lloyd_initialization(
    problem: MappingProblem,
    n_sites: int,
    allowed: np.ndarray,
    rng: np.random.Generator,
    options: UnrestrictedMappingOptions,
    kernel: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Seeded k-means++ plus weighted Lloyd passes in the Lloyd-feature kernel.

    A centre is a weighted combination of items, held as one coefficient row,
    so every item-to-centre distance follows from ``kernel`` alone.
    """
    n_items = kernel.shape[0]
    norms = np.diag(kernel).copy()
    first = int(rng.integers(0, n_items))
    chosen = [first]
    nearest = np.maximum(norms + kernel[first, first] - 2.0 * kernel[:, first], 0.0)
    for _site in range(1, n_sites):
        probabilities = nearest.copy()
        probabilities[np.asarray(chosen, dtype=np.int32)] = 0.0
        total = float(np.sum(probabilities))
        if total <= 0.0:
            candidate = next(index for index in range(n_items) if index not in chosen)
        else:
            candidate = int(rng.choice(n_items, p=probabilities / total))
        chosen.append(candidate)
        nearest = np.minimum(
            nearest,
            np.maximum(norms + kernel[candidate, candidate] - 2.0 * kernel[:, candidate], 0.0),
        )

    coefficients = np.zeros((n_sites, n_items), dtype=np.float64)
    coefficients[np.arange(n_sites), chosen] = 1.0
    distances = _centre_distances(kernel, norms, coefficients)
    labels = _repair_empty_sites(
        _assign_to_centres(distances, allowed), distances, allowed, n_sites
    )
    weights = np.asarray(problem.item_weights, dtype=np.float64)
    for pass_index in range(options.max_lloyd_passes):
        old = labels.copy()
        coefficients = np.zeros((n_sites, n_items), dtype=np.float64)
        coefficients[labels, np.arange(n_items)] = weights
        coefficients /= np.sum(coefficients, axis=1, keepdims=True)
        distances = _centre_distances(kernel, norms, coefficients)
        labels = _repair_empty_sites(
            _assign_to_centres(distances, allowed), distances, allowed, n_sites
        )
        if np.array_equal(labels, old):
            return labels, pass_index + 1
    return labels, options.max_lloyd_passes


def _refine_labels(
    problem: MappingProblem,
    labels: np.ndarray,
    allowed: np.ndarray,
    options: UnrestrictedMappingOptions,
    *,
    geometry_gram: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int, int, list[float], bool]:
    labels = np.asarray(labels, dtype=np.int32).copy()
    current = float(evaluate_mapping_objective(problem, labels)["total"])
    history = [current]
    accepted = 0
    n_sites = allowed.shape[1]
    weights = np.asarray(problem.item_weights, dtype=np.float64)
    dynamic_gram = np.asarray(problem.dynamic_gram, dtype=np.float64)
    if geometry_gram is None and problem.equilibrium_positions is not None:
        geometry = np.asarray(problem.equilibrium_positions, dtype=np.float64)
        geometry_gram = geometry @ geometry.T
    sizes = np.bincount(labels, minlength=n_sites).astype(np.int32)
    weight_sums = np.bincount(labels, weights=weights, minlength=n_sites)
    dynamic_squares, dynamic_norms, dynamic_cross = _cluster_gram_statistics(
        labels, weights, dynamic_gram, n_sites
    )
    if geometry_gram is None:
        geometry_squares = None
        geometry_norms = None
        geometry_cross = None
    else:
        geometry_squares, geometry_norms, geometry_cross = _cluster_gram_statistics(
            labels, weights, geometry_gram, n_sites
        )
    runs = chain_run_counts(problem, labels, n_sites=n_sites)
    previous, following = _chain_neighbors(problem)
    fragment_cost = _fragment_cost(runs)
    for pass_index in range(options.max_refinement_passes):
        moved = False
        for item in range(problem.n_items):
            old_site = int(labels[item])
            if sizes[old_site] <= 1:
                continue
            best_site = old_site
            best_value = current
            best_runs = runs
            best_fragment_cost = fragment_cost
            item_weight = float(weights[item])
            dynamic_square = item_weight * float(dynamic_gram[item, item])
            old_dynamic_norm_after = (
                dynamic_norms[old_site]
                - 2.0 * item_weight * dynamic_cross[item, old_site]
                + item_weight * item_weight * dynamic_gram[item, item]
            )
            old_dynamic_before = _cluster_statistic_cost(
                weight_sums[old_site],
                dynamic_squares[old_site],
                dynamic_norms[old_site],
                problem.objective.normalization,
            )
            old_dynamic_after = _cluster_statistic_cost(
                weight_sums[old_site] - item_weight,
                dynamic_squares[old_site] - dynamic_square,
                old_dynamic_norm_after,
                problem.objective.normalization,
            )
            if geometry_gram is not None:
                geometry_square = item_weight * float(geometry_gram[item, item])
                old_geometry_norm_after = (
                    geometry_norms[old_site]
                    - 2.0 * item_weight * geometry_cross[item, old_site]
                    + item_weight * item_weight * geometry_gram[item, item]
                )
                old_geometry_before = _cluster_statistic_cost(
                    weight_sums[old_site],
                    geometry_squares[old_site],
                    geometry_norms[old_site],
                    problem.objective.normalization,
                )
                old_geometry_after = _cluster_statistic_cost(
                    weight_sums[old_site] - item_weight,
                    geometry_squares[old_site] - geometry_square,
                    old_geometry_norm_after,
                    problem.objective.normalization,
                )
            for new_site in range(n_sites):
                if new_site == old_site or not allowed[item, new_site]:
                    continue
                new_dynamic_norm_after = (
                    dynamic_norms[new_site]
                    + 2.0 * item_weight * dynamic_cross[item, new_site]
                    + item_weight * item_weight * dynamic_gram[item, item]
                )
                new_dynamic_before = _cluster_statistic_cost(
                    weight_sums[new_site],
                    dynamic_squares[new_site],
                    dynamic_norms[new_site],
                    problem.objective.normalization,
                )
                new_dynamic_after = _cluster_statistic_cost(
                    weight_sums[new_site] + item_weight,
                    dynamic_squares[new_site] + dynamic_square,
                    new_dynamic_norm_after,
                    problem.objective.normalization,
                )
                delta = problem.objective.dynamic_weight * (
                    old_dynamic_after
                    + new_dynamic_after
                    - old_dynamic_before
                    - new_dynamic_before
                )
                if geometry_gram is not None:
                    new_geometry_norm_after = (
                        geometry_norms[new_site]
                        + 2.0 * item_weight * geometry_cross[item, new_site]
                        + item_weight * item_weight * geometry_gram[item, item]
                    )
                    new_geometry_before = _cluster_statistic_cost(
                        weight_sums[new_site],
                        geometry_squares[new_site],
                        geometry_norms[new_site],
                        problem.objective.normalization,
                    )
                    new_geometry_after = _cluster_statistic_cost(
                        weight_sums[new_site] + item_weight,
                        geometry_squares[new_site] + geometry_square,
                        new_geometry_norm_after,
                        problem.objective.normalization,
                    )
                    delta += problem.objective.geometry_weight * (
                        old_geometry_after
                        + new_geometry_after
                        - old_geometry_before
                        - new_geometry_before
                    )
                candidate_runs = _runs_after_move(
                    runs,
                    labels,
                    item,
                    old_site,
                    new_site,
                    previous,
                    following,
                )
                candidate_fragment_cost = _fragment_cost(candidate_runs)
                delta += problem.objective.fragment_weight * (
                    candidate_fragment_cost - fragment_cost
                )
                value = current + delta
                if value < best_value - options.objective_tolerance:
                    best_value = value
                    best_site = new_site
                    best_runs = candidate_runs
                    best_fragment_cost = candidate_fragment_cost
            if best_site != old_site:
                new_dynamic_norm_after = (
                    dynamic_norms[best_site]
                    + 2.0 * item_weight * dynamic_cross[item, best_site]
                    + item_weight * item_weight * dynamic_gram[item, item]
                )
                if geometry_gram is not None:
                    new_geometry_norm_after = (
                        geometry_norms[best_site]
                        + 2.0 * item_weight * geometry_cross[item, best_site]
                        + item_weight * item_weight * geometry_gram[item, item]
                    )
                labels[item] = best_site
                sizes[old_site] -= 1
                sizes[best_site] += 1
                weight_sums[old_site] -= item_weight
                weight_sums[best_site] += item_weight
                dynamic_squares[old_site] -= dynamic_square
                dynamic_squares[best_site] += dynamic_square
                dynamic_norms[old_site] = old_dynamic_norm_after
                dynamic_norms[best_site] = new_dynamic_norm_after
                dynamic_update = item_weight * dynamic_gram[:, item]
                dynamic_cross[:, old_site] -= dynamic_update
                dynamic_cross[:, best_site] += dynamic_update
                if geometry_gram is not None:
                    geometry_squares[old_site] -= geometry_square
                    geometry_squares[best_site] += geometry_square
                    geometry_norms[old_site] = old_geometry_norm_after
                    geometry_norms[best_site] = new_geometry_norm_after
                    geometry_update = item_weight * geometry_gram[:, item]
                    geometry_cross[:, old_site] -= geometry_update
                    geometry_cross[:, best_site] += geometry_update
                runs = best_runs
                fragment_cost = best_fragment_cost
                current = best_value
                history.append(current)
                accepted += 1
                moved = True
        if not moved:
            return labels, pass_index + 1, accepted, history, True
    return labels, options.max_refinement_passes, accepted, history, False


def _cluster_gram_statistics(
    labels: np.ndarray,
    weights: np.ndarray,
    gram: np.ndarray,
    n_sites: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    membership = np.zeros((labels.size, n_sites), dtype=np.float64)
    membership[np.arange(labels.size), labels] = weights
    cross = gram @ membership
    norm_sums = np.einsum("ik,ik->k", membership, cross)
    square_sums = np.bincount(
        labels,
        weights=weights * np.diag(gram),
        minlength=n_sites,
    )
    return square_sums, norm_sums, cross


def _cluster_statistic_cost(
    weight_sum: float,
    square_sum: float,
    vector_norm: float,
    normalization: str,
) -> float:
    scatter = max(
        float(square_sum) - float(vector_norm) / float(weight_sum),
        0.0,
    )
    if normalization == "legacy_pairwise":
        scatter *= float(weight_sum)
    return scatter


def _chain_neighbors(problem: MappingProblem) -> tuple[np.ndarray, np.ndarray]:
    previous = np.full(problem.n_items, -1, dtype=np.int32)
    following = np.full(problem.n_items, -1, dtype=np.int32)
    for _, indices in _chain_indices(problem):
        previous[indices[1:]] = indices[:-1]
        following[indices[:-1]] = indices[1:]
    return previous, following


def _runs_after_move(
    runs: np.ndarray,
    labels: np.ndarray,
    item: int,
    old_site: int,
    new_site: int,
    previous: np.ndarray,
    following: np.ndarray,
) -> np.ndarray:
    candidate = runs.copy()
    prior = int(previous[item])
    next_item = int(following[item])
    if prior < 0 or int(labels[prior]) != old_site:
        candidate[old_site] -= 1
    if prior < 0 or int(labels[prior]) != new_site:
        candidate[new_site] += 1
    if next_item >= 0:
        next_site = int(labels[next_item])
        if next_site != old_site:
            candidate[next_site] -= 1
        if next_site != new_site:
            candidate[next_site] += 1
    return candidate


def _fragment_cost(runs: np.ndarray) -> float:
    return float(np.sum(np.square(np.maximum(np.asarray(runs) - 1, 0))))


def _lloyd_kernel(problem: MappingProblem) -> np.ndarray:
    """Inner products of the Lloyd features: weighted dynamic plus geometry Grams."""
    kernel = np.zeros((problem.n_items, problem.n_items), dtype=np.float64)
    if problem.objective.dynamic_weight > 0.0:
        kernel += problem.objective.dynamic_weight * np.asarray(
            problem.dynamic_gram, dtype=np.float64
        )
    if problem.equilibrium_positions is not None and problem.objective.geometry_weight > 0.0:
        positions = np.asarray(problem.equilibrium_positions, dtype=np.float64)
        kernel += problem.objective.geometry_weight * (positions @ positions.T)
    return kernel


def _centre_distances(
    kernel: np.ndarray, norms: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Squared distances ``(n_items, n_sites)`` from items to coefficient-row centres."""
    cross = kernel @ coefficients.T
    centre_norms = np.einsum("ki,ik->k", coefficients, cross)
    return norms[:, None] + centre_norms[None, :] - 2.0 * cross


def _assign_to_centres(distances: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    masked = np.maximum(distances, 0.0)
    masked[~allowed] = np.inf
    return np.argmin(masked, axis=1).astype(np.int32)


def _repair_empty_sites(
    labels: np.ndarray,
    distances: np.ndarray,
    allowed: np.ndarray,
    n_sites: int,
) -> np.ndarray:
    labels = labels.copy()
    for empty_site in [site for site in range(n_sites) if not np.any(labels == site)]:
        sizes = np.bincount(labels, minlength=n_sites)
        candidates = np.flatnonzero((sizes[labels] > 1) & allowed[:, empty_site])
        if candidates.size == 0:
            raise ValueError(f"cannot repair empty site {empty_site} under domain constraints")
        current_distance = distances[candidates, labels[candidates]]
        donor = int(candidates[int(np.argmax(current_distance))])
        labels[donor] = empty_site
    return labels


def _partition_agreement(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2:
        return 1.0
    row, col = np.triu_indices(left.size, k=1)
    return float(np.mean((left[row] == left[col]) == (right[row] == right[col])))


def _chain_indices(problem: MappingProblem) -> list[tuple[Any, np.ndarray]]:
    chains = list(dict.fromkeys(np.asarray(problem.chain_ids).tolist()))
    residues = np.asarray(problem.residue_ids)
    result = []
    for chain in chains:
        indices = np.flatnonzero(np.asarray(problem.chain_ids) == chain)
        order = np.argsort(residues[indices], kind="stable")
        result.append((chain, indices[order].astype(np.int32)))
    return result


def _constraint_values(mapping: Mapping[Any, Sequence[int]], chain_id: Any) -> tuple[int, ...]:
    if chain_id in mapping:
        return tuple(int(value) for value in mapping[chain_id])
    text = str(chain_id)
    if text in mapping:
        return tuple(int(value) for value in mapping[text])
    return ()


def _prefix_statistics(problem: MappingProblem, indices: np.ndarray) -> tuple[Any, ...]:
    weights = np.asarray(problem.item_weights, dtype=np.float64)[indices]
    dynamic_gram = np.asarray(problem.dynamic_gram, dtype=np.float64)[np.ix_(indices, indices)]
    weight_prefix = np.r_[0.0, np.cumsum(weights)]
    dynamic_square = np.r_[0.0, np.cumsum(weights * np.diag(dynamic_gram))]
    dynamic_integral = _weighted_gram_integral(dynamic_gram, weights)
    if problem.equilibrium_positions is None:
        geometry_square = None
        geometry_integral = None
    else:
        geometry = np.asarray(problem.equilibrium_positions, dtype=np.float64)[indices]
        geometry_square = np.r_[
            0.0,
            np.cumsum(weights * np.einsum("ij,ij->i", geometry, geometry)),
        ]
        geometry_integral = _weighted_gram_integral(geometry @ geometry.T, weights)
    return (
        weight_prefix,
        dynamic_square,
        dynamic_integral,
        geometry_square,
        geometry_integral,
    )


def _weighted_gram_integral(gram: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Summed-area table of ``w_i w_j G_ij``; ``gram`` is a scratch copy and is overwritten."""
    gram *= weights[:, None]
    gram *= weights[None, :]
    integral = np.pad(gram, ((1, 0), (1, 0)))
    np.cumsum(integral, axis=0, out=integral)
    np.cumsum(integral, axis=1, out=integral)
    return integral


def _interval_cost_matrix(
    problem: MappingProblem,
    statistics: tuple[Any, ...],
    n_items: int,
) -> np.ndarray:
    """Vectorize all non-empty interval scatter costs for one chain."""
    (
        weight_prefix,
        dynamic_square,
        dynamic_integral,
        geometry_square,
        geometry_integral,
    ) = statistics
    costs = np.full((n_items + 1, n_items + 1), np.inf, dtype=np.float64)
    for end in range(1, n_items + 1):
        starts = np.arange(end, dtype=np.int32)
        weights = weight_prefix[end] - weight_prefix[starts]
        vector_norms = (
            dynamic_integral[end, end]
            - dynamic_integral[starts, end]
            - dynamic_integral[end, starts]
            + dynamic_integral[starts, starts]
        )
        dynamic = dynamic_square[end] - dynamic_square[starts]
        dynamic -= vector_norms / weights
        dynamic = np.maximum(dynamic, 0.0)
        geometry = np.zeros(end, dtype=np.float64)
        if geometry_integral is not None:
            vector_norms = (
                geometry_integral[end, end]
                - geometry_integral[starts, end]
                - geometry_integral[end, starts]
                + geometry_integral[starts, starts]
            )
            geometry = geometry_square[end] - geometry_square[starts]
            geometry -= vector_norms / weights
            geometry = np.maximum(geometry, 0.0)
        if problem.objective.normalization == "legacy_pairwise":
            dynamic *= weights
            geometry *= weights
        costs[starts, end] = (
            problem.objective.dynamic_weight * dynamic
            + problem.objective.geometry_weight * geometry
        )
    return costs


__all__ = [
    "solve_contiguous_mapping",
    "solve_unrestricted_mapping",
]
