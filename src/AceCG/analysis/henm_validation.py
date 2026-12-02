"""Component-aligned RMSF metrics for HeteroENM candidate selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from ..compute.henm import rigid_align


@dataclass(frozen=True)
class HeteroENMValidationMetrics:
    pearson: float
    nrmse: float
    replica_nrmse: float
    reference_rmsf: np.ndarray
    model_rmsf: np.ndarray
    replica_rmsf: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class HeteroENMSelection:
    selected_cutoff: Optional[float]
    passing_cutoffs: tuple[float, ...]
    extension_candidates: tuple[float, ...]
    metrics: Mapping[float, HeteroENMValidationMetrics]


# Frames per batched Kabsch alignment: one (block, 3, 3) SVD per component.
_FRAMES_PER_BLOCK = 256


def component_aligned_rmsf(
    frames: Iterable[np.ndarray],
    components: Sequence[np.ndarray],
) -> np.ndarray:
    """Rigidly align every component to its first-frame geometry, then RMSF.

    ``frames`` yields ``(n_sites, 3)`` positions and is consumed once, in
    blocks: memory is one block of frames plus per-site sums of the aligned
    displacement from the first frame, whatever the trajectory length.
    """
    stream = iter(frames)
    reference = np.array(next(stream), dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("RMSF frames must have shape (n_sites, 3)")
    normalized = _validate_components(components, reference.shape[0])
    displacement_sum = np.zeros_like(reference)
    square_sum = np.zeros(reference.shape[0], dtype=np.float64)
    block = np.empty((_FRAMES_PER_BLOCK,) + reference.shape, dtype=np.float64)
    block[0] = reference
    filled = 1
    n_frames = 0
    for positions in stream:
        if filled == _FRAMES_PER_BLOCK:
            _accumulate_aligned(block, reference, normalized, displacement_sum, square_sum)
            n_frames += filled
            filled = 0
        block[filled] = positions
        filled += 1
    _accumulate_aligned(block[:filled], reference, normalized, displacement_sum, square_sum)
    n_frames += filled
    if n_frames < 2:
        raise ValueError("RMSF validation requires at least two frames")
    mean = displacement_sum / n_frames
    return np.sqrt(np.maximum(square_sum / n_frames - np.sum(np.square(mean), axis=1), 0.0))


def evaluate_henm_rmsf(
    reference_rmsf: np.ndarray,
    replica_rmsf: Sequence[np.ndarray],
) -> HeteroENMValidationMetrics:
    """Compare a mapped reference RMSF profile to independent replica profiles."""
    if not replica_rmsf:
        raise ValueError("HeteroENM validation requires at least one replica")
    reference = np.asarray(reference_rmsf, dtype=np.float64)
    replicas = tuple(np.asarray(values, dtype=np.float64) for values in replica_rmsf)
    model = np.mean(np.vstack(replicas), axis=0)
    scale = float(np.sqrt(np.mean(np.square(reference))))
    if scale <= 0.0:
        raise ValueError("reference RMSF has zero normalization scale")
    nrmse = float(np.sqrt(np.mean(np.square(model - reference))) / scale)
    if np.std(reference) <= 0.0 or np.std(model) <= 0.0:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(reference, model)[0, 1])
    model_scale = float(np.sqrt(np.mean(np.square(model))))
    if model_scale <= 0.0:
        replica_nrmse = float("inf")
    else:
        replica_nrmse = max(
            float(np.sqrt(np.mean(np.square(replica - model))) / model_scale)
            for replica in replicas
        )
    return HeteroENMValidationMetrics(
        pearson=pearson,
        nrmse=nrmse,
        replica_nrmse=replica_nrmse,
        reference_rmsf=reference,
        model_rmsf=model,
        replica_rmsf=replicas,
    )


# Acceptance gates of the replica RMSF validation.
PEARSON_MIN = 0.90
NRMSE_MAX = 0.20
REPLICA_NRMSE_MAX = 0.10


def select_henm_cutoff(
    metrics: Mapping[float, HeteroENMValidationMetrics],
    *,
    pearson_min: float = PEARSON_MIN,
    nrmse_max: float = NRMSE_MAX,
    replica_nrmse_max: float = REPLICA_NRMSE_MAX,
) -> HeteroENMSelection:
    """Select the smallest passing cutoff or the best two to extend."""
    if not metrics:
        raise ValueError("cutoff selection requires at least one candidate")
    ordered = tuple(sorted(float(value) for value in metrics))
    passing = tuple(
        cutoff
        for cutoff in ordered
        if np.isfinite(metrics[cutoff].pearson)
        and metrics[cutoff].pearson >= pearson_min
        and metrics[cutoff].nrmse <= nrmse_max
        and metrics[cutoff].replica_nrmse <= replica_nrmse_max
    )
    selected = passing[0] if passing else None
    extension = ()
    if selected is None:
        extension = tuple(
            sorted(ordered, key=lambda cutoff: (metrics[cutoff].nrmse, cutoff))[:2]
        )
    return HeteroENMSelection(
        selected_cutoff=selected,
        passing_cutoffs=passing,
        extension_candidates=extension,
        metrics=dict(metrics),
    )


def _validate_components(
    components: Sequence[np.ndarray], n_sites: int
) -> tuple[np.ndarray, ...]:
    normalized = tuple(np.asarray(item, dtype=np.int64).reshape(-1) for item in components)
    if not normalized or any(item.size == 0 for item in normalized):
        raise ValueError("components must be non-empty")
    joined = np.concatenate(normalized)
    if np.any(joined < 0) or np.any(joined >= n_sites):
        raise ValueError("component contains a site index outside the trajectory")
    if not np.array_equal(np.sort(joined), np.arange(n_sites, dtype=np.int64)):
        raise ValueError("components must partition every site exactly once")
    return normalized


def _accumulate_aligned(
    block: np.ndarray,
    reference: np.ndarray,
    components: Sequence[np.ndarray],
    displacement_sum: np.ndarray,
    square_sum: np.ndarray,
) -> None:
    for component in components:
        target = reference[component]
        displacement = rigid_align(block[:, component], target) - target
        displacement_sum[component] += displacement.sum(axis=0)
        square_sum[component] += np.square(displacement).sum(axis=(0, 2))


__all__ = [
    "HeteroENMSelection",
    "HeteroENMValidationMetrics",
    "component_aligned_rmsf",
    "evaluate_henm_rmsf",
    "select_henm_cutoff",
]

