"""ED-CG / KMC-CG mapping optimization (``acg-mapopt``).

A one-shot trajectory analysis like TrajMap and VP growth, not a
:class:`~AceCG.workflows.base.BaseWorkflow` subclass. Every rank streams its
share of each ensemble into fluctuation moments; rank 0 then solves the shared
objective and writes the solution plus an OpenMSCG-format mapping YAML.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import MDAnalysis as mda
import numpy as np

from ..analysis.mapping import (
    MappingProblem,
    MappingSolution,
    ensemble_dynamic_gram,
    pca_dynamic_gram,
)
from ..configs.mapping_config import MappingWorkflowConfig, parse_mapping_file
from ..io.mapping_features import accumulate_trajectory_moments
from ..io.trajectory import broadcast_root_outcome
from ..solvers.mapping import solve_contiguous_mapping, solve_unrestricted_mapping
from ..topology.cgmap_builder import build_mapping_from_solution, write_mapping_yaml
from .base import _run_transformation_cli


class MappingWorkflow:
    """Build one mapping problem, solve it, and write the solution files."""

    def __init__(self, config: MappingWorkflowConfig, *, comm: Optional[Any] = None) -> None:
        self.config = config
        self.comm = comm

    def run(self) -> MappingSolution:
        cfg = self.config
        base_dir = cfg.path.parent if cfg.path is not None else Path.cwd()
        output_dir = (base_dir / cfg.output.output_dir).resolve()
        if output_dir.exists() and any(output_dir.iterdir()) and not cfg.output.overwrite:
            raise FileExistsError(f"mapping output directory is not empty: {output_dir}")

        problem, reference, frames = self._build_problem(base_dir)
        outcome = None
        if self.comm is None or int(self.comm.Get_rank()) == 0:
            try:
                outcome = (self._solve_and_write(problem, reference, frames, output_dir), None)
            except Exception as exc:
                outcome = (None, exc)
        return broadcast_root_outcome(outcome, comm=self.comm)

    def _build_problem(self, base_dir: Path) -> tuple[MappingProblem, Any, int]:
        """Return the problem, the reference selection, and the frame count."""
        cfg = self.config
        topology_paths = [(base_dir / value).resolve() for value in cfg.input.topology_files]
        selections = [
            mda.Universe(str(path)).select_atoms(cfg.input.selection)
            for path in topology_paths
        ]
        reference = selections[0]
        if reference.n_atoms == 0:
            raise ValueError(f"mapping selection is empty: {cfg.input.selection!r}")
        for index, selection in enumerate(selections[1:], start=1):
            if selection.n_atoms != reference.n_atoms:
                raise ValueError("mapping ensemble selections have different item counts")
            if not np.array_equal(selection.resids, reference.resids) or not np.array_equal(
                selection.resnames, reference.resnames
            ):
                raise ValueError(f"mapping ensemble topology {index} has different residue identity")

        if cfg.input.representation == "pca":
            gram = pca_dynamic_gram(
                np.load((base_dir / str(cfg.input.pca_eigenvectors)).resolve()),
                np.load((base_dir / str(cfg.input.pca_eigenvalues)).resolve()),
                n_modes=cfg.input.pca_modes,
            )
            equilibrium = np.asarray(reference.positions, dtype=np.float64).copy()
            frames = 0
        else:
            moments = [
                accumulate_trajectory_moments(
                    topology=topology,
                    trajectory=(base_dir / trajectory).resolve(),
                    atom_indices=selection.indices,
                    frame_start=cfg.input.frame_start,
                    frame_stop=cfg.input.frame_stop,
                    frame_stride=cfg.input.frame_stride,
                    alignment_selection=(
                        None if cfg.input.already_aligned else cfg.input.alignment_selection
                    ),
                    comm=self.comm,
                )
                for topology, trajectory, selection in zip(
                    topology_paths, cfg.input.trajectory_files, selections
                )
            ]
            gram, equilibrium = ensemble_dynamic_gram(
                moments, ensemble_weighting=cfg.input.ensemble_weighting
            )
            frames = sum(item.frame_count for item in moments)

        if hasattr(reference, "segids") and any(str(value) for value in reference.segids):
            chain_ids = np.asarray(reference.segids, dtype=object)
        elif hasattr(reference, "chainIDs"):
            chain_ids = np.asarray(reference.chainIDs, dtype=object)
        else:
            chain_ids = np.zeros(reference.n_atoms, dtype=np.int32)
        problem = MappingProblem(
            dynamic_gram=gram,
            equilibrium_positions=equilibrium,
            item_weights=(
                np.asarray(reference.masses, dtype=np.float64)
                if cfg.input.item_weighting == "mass"
                else np.ones(reference.n_atoms, dtype=np.float64)
            ),
            chain_ids=chain_ids,
            residue_ids=np.asarray(reference.resids),
            allowed_site_domains=None,
            objective=cfg.objective,
        )
        return problem, reference, frames

    def _solve_and_write(
        self,
        problem: MappingProblem,
        reference: Any,
        frames: int,
        output_dir: Path,
    ) -> MappingSolution:
        cfg = self.config
        if cfg.solver.method == "contiguous":
            solution = solve_contiguous_mapping(
                problem, cfg.solver.n_sites, cfg.solver.contiguous
            )
        else:
            solution = solve_unrestricted_mapping(
                problem,
                cfg.solver.n_sites,
                cfg.solver.unrestricted,
                np.random.default_rng(cfg.solver.unrestricted.seeds[0]),
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "solver": solution.solver,
            "seed": solution.seed,
            "frames": int(frames),
            "labels": np.asarray(solution.labels, dtype=np.int32).tolist(),
            "groups": [np.asarray(group, dtype=np.int32).tolist() for group in solution.groups],
            "objective_terms": {key: float(value) for key, value in solution.objective_terms.items()},
            "diagnostics": dict(solution.diagnostics),
        }
        (output_dir / cfg.output.result_name).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        mapping = build_mapping_from_solution(
            reference.universe,
            solution,
            [int(index) for index in reference.indices],
            site_prefix=cfg.output.site_prefix,
            x_weight=cfg.output.coordinate_policy,
            force_policy=cfg.output.force_policy,
            item_masses=[float(np.sum(atom.residue.atoms.masses)) for atom in reference],
        )
        write_mapping_yaml(mapping, output_dir / cfg.output.mapping_yaml_name)
        return solution


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-mapopt`` entry point."""
    _run_transformation_cli(
        MappingWorkflow,
        parse_mapping_file,
        prog="acg-mapopt",
        description="Optimize a contiguous ED-CG or unrestricted KMC-CG mapping.",
        argv=argv,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["MappingWorkflow", "main"]
