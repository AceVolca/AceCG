"""HeteroENM: fit heterogeneous elastic networks to a CG trajectory (``acg-henm``).

A one-shot trajectory analysis like TrajMap and VP growth, not a
:class:`~AceCG.workflows.base.BaseWorkflow` subclass. Every rank reads its
frames once into the distance moments of the candidate pairs near a reference
frame and keeps them in memory for the iterated (Procrustes) average
structure; the reduction leaves both on every rank. The cutoffs are then dealt
round-robin over the ranks, each rank fits its
share, and rank 0 exports every network as an ordinary AceCG Forcefield: a
LAMMPS data file with one atom type per site and one bond type per edge, plus a
harmonic bond include. Each ``cutoff_<c>A/`` also holds ``reference.npz`` (edges,
average structure, rest lengths, reference fluctuations) and ``result.npz``
(springs, matched fluctuations, site RMSF, pins, and the fit's termination,
iterations, seconds, nullity and floppy modes). The replica-MD input script
belongs to ``scripts/run_henm_replicas.py``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np

from ..compute.henm import (
    HeteroENMMomentState,
    finalize_henm_reference,
    henm_reference_moments,
    load_henm_reference,
    save_henm_reference,
)
from ..configs.henm_config import HeteroENMWorkflowConfig, parse_henm_file
from ..io.coordinates_writers import write_lammps_data, write_lammps_harmonic_bonds
from ..io.logger import ScreenLogger, get_screen_logger
from ..io.trajectory import MPITrajReader, broadcast_root_outcome, raise_if_rank_failed
from ..solvers.henm import HeteroENMResult, fit_hetero_enm, hetero_enm_forcefield
from .base import _run_transformation_cli


# Vacuum margin around the average structure in the exported LAMMPS box.
_BOX_PADDING_ANGSTROM = 20.0
# Fit iterations between progress lines.
_LOG_EVERY = 10


class HeteroENMWorkflow:
    def __init__(self, config: HeteroENMWorkflowConfig, *, comm: Optional[Any] = None) -> None:
        self.config = config
        self.comm = comm

    def run(self) -> dict[float, HeteroENMResult]:
        cfg = self.config
        comm = self.comm
        rank = 0 if comm is None else int(comm.Get_rank())
        size = 1 if comm is None else int(comm.Get_size())
        logger = get_screen_logger("henm", start_time=time.monotonic())
        base_dir = cfg.path.parent if cfg.path is not None else Path.cwd()
        output_dir = (base_dir / cfg.output.output_dir).resolve()
        if output_dir.exists() and any(output_dir.iterdir()) and not cfg.output.overwrite:
            raise FileExistsError(f"HeteroENM output directory is not empty: {output_dir}")
        reader = MPITrajReader(
            trajectory_files=[str((base_dir / value).resolve()) for value in cfg.input.trajectory_files],
            topology=(
                None
                if cfg.input.topology is None
                else str((base_dir / cfg.input.topology).resolve())
            ),
            trajectory_format=cfg.input.trajectory_format,
            topology_format=cfg.input.topology_format,
            comm=comm,
        )
        inspection = None
        outcome = None
        if rank == 0:
            try:
                inspection = reader.open_full()
                masses = (
                    np.asarray(inspection.atoms.masses, dtype=np.float64)
                    if cfg.input.topology is not None
                    else np.full(inspection.atoms.n_atoms, cfg.output.default_mass)
                )
                if np.any(masses <= 0.0):
                    raise ValueError(
                        "HeteroENM needs a positive mass per site; the topology has "
                        f"{int(np.count_nonzero(masses <= 0.0))} non-positive masses"
                    )
                outcome = (int(masses.size), None)
            except Exception as exc:
                outcome = (None, exc)
        n_sites = broadcast_root_outcome(outcome, comm=comm)
        plan = reader.scan(
            start=cfg.input.start,
            every=cfg.input.every,
            n_frames=cfg.input.n_frames,
            inspection_universe=inspection,
        )
        reference_frame = (
            plan.frame_ids[0] if cfg.input.reference_frame is None else cfg.input.reference_frame
        )
        outcome = None
        if rank == 0:
            try:
                outcome = (
                    np.array(inspection.trajectory[reference_frame].positions, dtype=np.float64),
                    None,
                )
            except Exception as exc:
                outcome = (None, exc)
        reference = broadcast_root_outcome(outcome, comm=comm)
        start = time.monotonic()
        state = henm_reference_moments(
            reader.iter_local(),
            reference,
            cutoff=max(cfg.input.cutoffs),
            skin=cfg.input.skin,
            comm=comm,
        )
        reader.close()
        if rank == 0:
            logger.info(
                "%d frames, %d sites, %d candidate pairs within %g A of frame %d: "
                "reference pass %.1f s, average structure after %d alignment sweeps; "
                "%d cutoffs over %d ranks",
                state.frame_count, n_sites, state.pairs.shape[0],
                max(cfg.input.cutoffs) + cfg.input.skin, reference_frame,
                time.monotonic() - start, state.alignment_sweeps, len(cfg.input.cutoffs), size,
            )

        fits: dict[float, _Fit] = {}
        error = None
        try:
            for cutoff in cfg.input.cutoffs[rank::size]:
                fits[cutoff] = self._fit_cutoff(state, cutoff, base_dir, logger, rank if size > 1 else None)
        except Exception as exc:
            error = exc
        raise_if_rank_failed(error, comm=comm)
        shares = [fits] if size == 1 else comm.gather(fits, root=0)

        outcome = None
        if rank == 0:
            try:
                fits = {cutoff: fit for share in shares for cutoff, fit in share.items()}
                fits = {cutoff: fits[cutoff] for cutoff in cfg.input.cutoffs}
                self._export(fits, masses, output_dir)
                logger.info("wrote %d networks to %s", len(fits), output_dir)
                outcome = ({cutoff: fit.result for cutoff, fit in fits.items()}, None)
            except Exception as exc:
                outcome = (None, exc)
        return broadcast_root_outcome(outcome, comm=comm)

    def _fit_cutoff(
        self,
        state: HeteroENMMomentState,
        cutoff: float,
        base_dir: Path,
        logger: ScreenLogger,
        rank: Optional[int],
    ) -> _Fit:
        """Fit one cutoff, timed."""
        cfg = self.config
        reference = finalize_henm_reference(state, cutoff=cutoff, temperature=cfg.input.temperature)
        initial_k = _load_restart_springs(
            base_dir=base_dir,
            restart_root=cfg.output.restart_root,
            cutoff=cutoff,
            expected_edges=reference.edges,
        )
        logger.info("cutoff %g A: %d edges", cutoff, reference.edges.shape[0], rank=rank)

        def progress(iteration: int, mismatch: float, pinned: np.ndarray) -> None:
            if iteration % _LOG_EVERY == 0:
                logger.info(
                    "cutoff %g A: iteration %d, free-edge variance mismatch %.2e, pinned %d low / %d high",
                    cutoff, iteration, mismatch,
                    int(np.count_nonzero(pinned < 0)), int(np.count_nonzero(pinned > 0)),
                    rank=rank,
                )

        start = time.monotonic()
        result = fit_hetero_enm(
            reference,
            cfg.fit,
            initial_k=initial_k,
            progress=progress,
        )
        seconds = time.monotonic() - start
        _log_fit(logger, cutoff, result, seconds, cfg.fit.fluctuation_tolerance, rank)
        return _Fit(result, seconds)

    def _export(self, fits: dict[float, _Fit], masses: np.ndarray, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for cutoff, (result, seconds) in fits.items():
            cutoff_dir = output_dir / f"cutoff_{cutoff:g}A"
            cutoff_dir.mkdir(parents=True, exist_ok=True)
            save_henm_reference(result.reference, cutoff_dir / "reference.npz")
            np.savez(
                cutoff_dir / "result.npz",
                spring_constants=result.spring_constants,
                matched_fluctuations=result.matched_fluctuations,
                predicted_site_rmsf=result.predicted_site_rmsf,
                pinned=result.pinned,
                mismatch_history=np.asarray(result.mismatch_history),
                termination=np.asarray(result.termination),
                iterations=np.asarray(result.iterations),
                seconds=np.asarray(seconds),
                nullity=np.asarray(result.nullity),
                floppy_modes=np.asarray(result.floppy_modes),
            )
            _write_lammps_network(result, masses, cutoff_dir)


class _Fit(NamedTuple):
    result: HeteroENMResult
    seconds: float


def _load_restart_springs(
    *,
    base_dir: Path,
    restart_root: Optional[str],
    cutoff: float,
    expected_edges: np.ndarray,
) -> Optional[np.ndarray]:
    """Springs of a previous fit of the same cutoff graph."""
    if restart_root is None:
        return None
    folder = (base_dir / restart_root).resolve() / f"cutoff_{cutoff:g}A"
    if not np.array_equal(load_henm_reference(folder / "reference.npz").edges, expected_edges):
        raise ValueError(
            f"HeteroENM restart edges in {folder} do not match the current cutoff graph"
        )
    with np.load(folder / "result.npz", allow_pickle=False) as data:
        return np.asarray(data["spring_constants"], dtype=np.float64)


def _log_fit(
    logger: ScreenLogger,
    cutoff: float,
    result: HeteroENMResult,
    seconds: float,
    tolerance: float,
    rank: Optional[int],
) -> None:
    """One line per fitted cutoff; a fit that did not converge is a warning."""
    rigid = result.nullity - result.floppy_modes
    line = (
        f"cutoff {cutoff:g} A: {result.termination} after {result.iterations} iterations "
        f"({seconds:.1f} s), free-edge variance mismatch {result.mismatch_history[-1]:.2e}; "
        f"{result.reference.edges.shape[0]} edges, pinned {result.pinned_at_minimum} at minimum_spring / "
        f"{result.pinned_at_maximum} at maximum_spring; nullity {result.nullity} = "
        f"{rigid} rigid + {result.floppy_modes} floppy"
    )
    if result.underconstrained_sites:
        line += "; sites with < 3 edges (atom ids): " + " ".join(
            str(site + 1) for site in result.underconstrained_sites
        )
    if result.converged:
        logger.info(line, rank=rank)
    else:
        logger.warning(f"NOT CONVERGED (tolerance {tolerance:g}): {line}", rank=rank)


def _write_lammps_network(
    result: HeteroENMResult, masses: np.ndarray, output_dir: Path
) -> None:
    """Export one fitted network as ``henm.data`` plus ``henm.settings``."""
    forcefield = hetero_enm_forcefield(result)
    edges = result.reference.edges
    site_types = [f"CG{site + 1}" for site in range(masses.size)]
    write_lammps_data(
        output_dir / "henm.data",
        "AceCG HeteroENM",
        result.reference.average_structure,
        [{"resid": 1, "bead_type": name} for name in site_types],
        {name: index for index, name in enumerate(site_types, start=1)},
        dict(zip(site_types, masses.tolist())),
        bonds=edges,
        bond_type_ids=np.arange(1, edges.shape[0] + 1),
        box_padding=_BOX_PADDING_ANGSTROM,
    )
    write_lammps_harmonic_bonds(output_dir / "henm.settings", forcefield, list(forcefield))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-henm`` entry point."""
    _run_transformation_cli(
        HeteroENMWorkflow,
        parse_henm_file,
        prog="acg-henm",
        description="Fit a heterogeneous elastic network from a whole CG trajectory.",
        argv=argv,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["HeteroENMWorkflow", "main"]
