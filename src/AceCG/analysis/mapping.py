"""Shared scientific representation and objective for ED-CG and KMC-CG.

The two methods differ only in their feasible assignments. This module owns the
fluctuation statistics and the objective so the exact contiguous solver and the
unrestricted multistart solver cannot drift into different definitions.

Every objective term is a weighted within-site scatter, and a scatter needs
only inner products between items. The dynamic term is therefore carried as
the ``(n_items, n_items)`` Gram matrix of fluctuation features

    G_ij = sum_e w_e < (x_i - <x_i>_e) . (x_j - <x_j>_e) >_e

over independently centred ensembles ``e`` with weights ``w_e``. It is
accumulated frame by frame from shifted first and second moments, so memory is
independent of trajectory length, or formed from retained PCA modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..configs.mapping_config import MappingObjectiveConfig


@dataclass(frozen=True)
class MappingProblem:
    """The immutable scientific problem consumed by both mapping solvers."""

    dynamic_gram: np.ndarray
    equilibrium_positions: Optional[np.ndarray]
    item_weights: np.ndarray
    chain_ids: np.ndarray
    residue_ids: np.ndarray
    allowed_site_domains: Optional[np.ndarray]
    objective: MappingObjectiveConfig

    def __post_init__(self) -> None:
        gram = np.asarray(self.dynamic_gram)
        if gram.ndim != 2 or gram.shape[0] == 0 or gram.shape[0] != gram.shape[1]:
            raise ValueError("dynamic_gram must have shape (n_items, n_items)")
        n_items = gram.shape[0]
        weights = np.asarray(self.item_weights)
        if weights.shape != (n_items,) or np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("item_weights must be finite, positive, and one per item")
        for name, values in (("chain_ids", self.chain_ids), ("residue_ids", self.residue_ids)):
            if np.asarray(values).shape != (n_items,):
                raise ValueError(f"{name} must contain one value per mapped item")
        if self.equilibrium_positions is not None:
            positions = np.asarray(self.equilibrium_positions)
            if positions.shape != (n_items, 3) or np.any(~np.isfinite(positions)):
                raise ValueError("equilibrium_positions must have shape (n_items, 3)")
        if np.any(~np.isfinite(gram)):
            raise ValueError("dynamic_gram contains non-finite values")
        if self.allowed_site_domains is not None:
            allowed = np.asarray(self.allowed_site_domains)
            if allowed.ndim != 2 or allowed.shape[0] != n_items:
                raise ValueError(
                    "allowed_site_domains must have shape (n_items, n_candidate_sites)"
                )
            if not np.all(np.any(allowed, axis=1)):
                raise ValueError("every mapped item must be allowed in at least one site")

    @property
    def n_items(self) -> int:
        return int(np.asarray(self.dynamic_gram).shape[0])


@dataclass(frozen=True)
class MappingSolution:
    """An optimized assignment, its objective terms, and solver diagnostics."""

    labels: np.ndarray
    groups: Tuple[np.ndarray, ...]
    objective_terms: Mapping[str, float]
    solver: str
    seed: Optional[int]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


# ─── Fluctuation statistics ───────────────────────────────────────────


@dataclass
class FluctuationMoments:
    """Shifted first and second moments of one ensemble's item positions.

    Frames enter as displacements ``d_t = x_t - shift`` from one fixed frame,
    which keeps the second moment free of the cancellation a raw ``sum x x^T``
    suffers at absolute coordinates of hundreds of Angstrom.
    """

    shift: np.ndarray
    frame_count: int
    displacement_sum: np.ndarray
    gram_sum: np.ndarray


def init_fluctuation_moments(shift: np.ndarray) -> FluctuationMoments:
    """Empty moments for items displaced from ``shift`` (shape ``(n_items, 3)``)."""
    reference = np.array(shift, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[0] == 0 or reference.shape[1] != 3:
        raise ValueError("the fluctuation shift must have shape (n_items, 3)")
    n_items = reference.shape[0]
    return FluctuationMoments(
        shift=reference,
        frame_count=0,
        displacement_sum=np.zeros((n_items, 3), dtype=np.float64),
        gram_sum=np.zeros((n_items, n_items), dtype=np.float64),
    )


def accumulate_fluctuation_frames(moments: FluctuationMoments, positions: np.ndarray) -> None:
    """Add a block of frames shaped ``(n_frames, n_items, 3)``.

    One block is one matrix product, so callers should hand over many frames
    at a time rather than one.
    """
    displacement = np.asarray(positions, dtype=np.float64) - moments.shift
    if displacement.ndim != 3 or displacement.shape[1:] != moments.shift.shape:
        raise ValueError(
            f"fluctuation frames have shape {displacement.shape}; expected "
            f"(n_frames, {moments.shift.shape[0]}, 3)"
        )
    flattened = displacement.transpose(1, 0, 2).reshape(moments.shift.shape[0], -1)
    moments.gram_sum += flattened @ flattened.T
    moments.displacement_sum += displacement.sum(axis=0)
    moments.frame_count += int(displacement.shape[0])


def reduce_fluctuation_moments(
    moments: FluctuationMoments, comm: Optional[Any]
) -> FluctuationMoments:
    """Sum rank-local moments over an MPI communicator, in place."""
    if comm is None or int(comm.Get_size()) == 1:
        return moments
    from mpi4py import MPI

    comm.Allreduce(MPI.IN_PLACE, moments.gram_sum, op=MPI.SUM)
    comm.Allreduce(MPI.IN_PLACE, moments.displacement_sum, op=MPI.SUM)
    moments.frame_count = int(comm.allreduce(moments.frame_count, op=MPI.SUM))
    return moments


def ensemble_dynamic_gram(
    moments: Sequence[FluctuationMoments],
    *,
    ensemble_weighting: str = "equal_trajectory",
) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic Gram matrix and equilibrium positions of independently centred ensembles.

    ``equal_trajectory`` gives every ensemble the same covariance weight;
    ``equal_frame`` weights each by its frame count. Each ensemble is centred
    on its own mean, so between-ensemble mean differences never enter the
    fluctuation objective.
    """
    if not moments or any(item.frame_count < 1 for item in moments):
        raise ValueError("every mapping ensemble needs at least one frame")
    counts = np.asarray([item.frame_count for item in moments], dtype=np.float64)
    weights = {
        "equal_trajectory": np.full(counts.size, 1.0 / counts.size),
        "equal_frame": counts / np.sum(counts),
    }[ensemble_weighting]
    n_items = moments[0].shift.shape[0]
    gram = np.zeros((n_items, n_items), dtype=np.float64)
    equilibrium = np.zeros((n_items, 3), dtype=np.float64)
    for item, weight in zip(moments, weights):
        mean_displacement = item.displacement_sum / item.frame_count
        gram += weight * (
            item.gram_sum / item.frame_count - mean_displacement @ mean_displacement.T
        )
        equilibrium += weight * (item.shift + mean_displacement)
    return gram, equilibrium


def pca_dynamic_gram(
    eigenvectors: np.ndarray,
    eigenvalues: np.ndarray,
    *,
    n_modes: Optional[int] = None,
) -> np.ndarray:
    """Dynamic Gram matrix of retained Cartesian PCA modes."""
    vectors = np.asarray(eigenvectors, dtype=np.float64)
    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    if vectors.ndim != 2 or vectors.shape[0] % 3 != 0:
        raise ValueError("eigenvectors must have shape (3*n_items, n_modes_total)")
    if vectors.shape[1] != values.size:
        raise ValueError("eigenvector columns and eigenvalue count do not match")
    modes = values.size if n_modes is None or int(n_modes) <= 0 else min(int(n_modes), values.size)
    retained = values[:modes]
    if np.any(~np.isfinite(retained)) or np.any(retained < 0.0):
        raise ValueError("retained eigenvalues must be finite and non-negative")
    block = vectors[:, :modes].reshape(vectors.shape[0] // 3, 3, modes)
    factor = (block * np.sqrt(retained)[None, None, :]).transpose(0, 2, 1).reshape(
        block.shape[0], 3 * modes
    )
    return factor @ factor.T


# ─── Objective ────────────────────────────────────────────────────────


def mapping_groups(labels: Sequence[int], n_sites: Optional[int] = None) -> Tuple[np.ndarray, ...]:
    """Convert labels to deterministic item-index groups."""
    label_array = np.asarray(labels, dtype=np.int32)
    if label_array.ndim != 1 or label_array.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if np.any(label_array < 0):
        raise ValueError("mapping labels must be non-negative")
    if n_sites is None:
        n_sites = int(np.max(label_array)) + 1
    groups = tuple(np.flatnonzero(label_array == site).astype(np.int32) for site in range(int(n_sites)))
    if any(group.size == 0 for group in groups):
        raise ValueError("every mapping site must contain at least one item")
    return groups


def evaluate_mapping_objective(
    problem: MappingProblem,
    labels: Sequence[int],
) -> dict[str, float]:
    """Evaluate all named terms of the common objective.

    Site-domain feasibility is the solvers' constraint, not part of the
    objective, so it is not re-checked here.
    """
    label_array = np.asarray(labels, dtype=np.int32)
    if label_array.shape != (problem.n_items,):
        raise ValueError("labels must contain one site id per mapped item")
    groups = mapping_groups(label_array)
    weights = np.asarray(problem.item_weights, dtype=np.float64)
    gram = np.asarray(problem.dynamic_gram, dtype=np.float64)
    dynamic_raw = _cluster_scatter(
        (gram[np.ix_(group, group)] for group in groups),
        groups,
        weights,
        problem.objective.normalization,
    )
    geometry_raw = 0.0
    if problem.equilibrium_positions is not None:
        positions = np.asarray(problem.equilibrium_positions, dtype=np.float64)
        geometry_raw = _cluster_scatter(
            (positions[group] @ positions[group].T for group in groups),
            groups,
            weights,
            problem.objective.normalization,
        )
    runs = chain_run_counts(problem, label_array, n_sites=len(groups))
    fragment_raw = float(np.sum(np.square(np.maximum(runs - 1, 0))))
    dynamic = problem.objective.dynamic_weight * dynamic_raw
    geometry = problem.objective.geometry_weight * geometry_raw
    fragment = problem.objective.fragment_weight * fragment_raw
    return {
        "dynamic_raw": float(dynamic_raw),
        "geometry_raw": float(geometry_raw),
        "fragment_raw": float(fragment_raw),
        "dynamic": float(dynamic),
        "geometry": float(geometry),
        "fragment": float(fragment),
        "total": float(dynamic + geometry + fragment),
    }


def chain_run_counts(
    problem: MappingProblem,
    labels: Sequence[int],
    *,
    n_sites: Optional[int] = None,
) -> np.ndarray:
    """Count chain-contiguous residue runs belonging to every site."""
    label_array = np.asarray(labels, dtype=np.int32)
    if n_sites is None:
        n_sites = int(np.max(label_array)) + 1
    runs = np.zeros(int(n_sites), dtype=np.int32)
    chains = np.asarray(problem.chain_ids)
    residues = np.asarray(problem.residue_ids)
    for chain in _stable_unique(chains):
        indices = np.flatnonzero(chains == chain)
        order = np.argsort(residues[indices], kind="stable")
        ordered_labels = label_array[indices[order]]
        if ordered_labels.size == 0:
            continue
        starts = np.r_[True, ordered_labels[1:] != ordered_labels[:-1]]
        np.add.at(runs, ordered_labels[starts], 1)
    return runs


def _cluster_scatter(
    gram_blocks: Iterable[np.ndarray],
    groups: Tuple[np.ndarray, ...],
    all_weights: np.ndarray,
    normalization: str,
) -> float:
    """Sum of weighted within-site scatters from each site's Gram block."""
    total = 0.0
    for group, block in zip(groups, gram_blocks):
        weights = all_weights[group]
        weight_sum = float(np.sum(weights))
        square_sum = float(np.dot(weights, np.diag(block)))
        scatter = square_sum - float(weights @ block @ weights) / weight_sum
        if normalization == "legacy_pairwise":
            scatter *= weight_sum
        total += max(scatter, 0.0)
    return float(total)


def _stable_unique(values: np.ndarray) -> list[Any]:
    return list(dict.fromkeys(np.asarray(values).tolist()))


__all__ = [
    "FluctuationMoments",
    "MappingProblem",
    "MappingSolution",
    "accumulate_fluctuation_frames",
    "chain_run_counts",
    "ensemble_dynamic_gram",
    "evaluate_mapping_objective",
    "init_fluctuation_moments",
    "mapping_groups",
    "pca_dynamic_gram",
    "reduce_fluctuation_moments",
]
