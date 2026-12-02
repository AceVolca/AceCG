"""Stream ED/KMC fluctuation moments through the shared trajectory spine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis import align

from ..analysis.mapping import (
    FluctuationMoments,
    accumulate_fluctuation_frames,
    init_fluctuation_moments,
    reduce_fluctuation_moments,
)
from .trajectory import MPITrajReader


# Frames per moment update: one (n_items, 3 * block) matrix product each.
_FRAMES_PER_BLOCK = 64


def accumulate_trajectory_moments(
    *,
    topology: Path,
    trajectory: Path,
    atom_indices: np.ndarray,
    frame_start: int,
    frame_stop: Optional[int],
    frame_stride: int,
    alignment_selection: Optional[str],
    comm: Optional[Any] = None,
) -> FluctuationMoments:
    """Accumulate one ensemble trajectory's fluctuation moments over MPI ranks.

    The first selected frame is the displacement shift and, when
    ``alignment_selection`` is given, the rigid-alignment reference of every
    frame. Memory is one block of frames plus the ``(n_items, n_items)`` moment.
    """
    reader = MPITrajReader(
        trajectory_files=[str(trajectory)], topology=str(topology), comm=comm
    )
    inspection = reader.open_full() if reader.rank == 0 else None
    plan = reader.scan(
        start=frame_start,
        end=frame_stop,
        every=frame_stride,
        inspection_universe=inspection,
    )
    # Every rank reads the same reference frame itself, so there is no
    # root-only stage whose failure would need broadcasting.
    reference = reader.open_full()
    reference.trajectory[plan.frame_ids[0]]
    indices = np.asarray(atom_indices, dtype=np.int64)
    moments = init_fluctuation_moments(reference.atoms.positions[indices])
    mobile = None if alignment_selection is None else mda.Universe(str(topology))

    block = np.empty((_FRAMES_PER_BLOCK, indices.size, 3), dtype=np.float64)
    filled = 0
    for frame in reader.iter_local():
        positions = frame.positions
        if mobile is not None:
            mobile.atoms.positions = positions
            align.alignto(mobile, reference, select=alignment_selection, weights=None)
            positions = mobile.atoms.positions
        block[filled] = positions[indices]
        filled += 1
        if filled == _FRAMES_PER_BLOCK:
            accumulate_fluctuation_frames(moments, block)
            filled = 0
    if filled:
        accumulate_fluctuation_frames(moments, block[:filled])
    return reduce_fluctuation_moments(moments, comm)


__all__ = ["accumulate_trajectory_moments"]
