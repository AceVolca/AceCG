#!/usr/bin/env python3
"""Evaluate a completed HeteroENM cutoff sweep and record its gate decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from AceCG.analysis.henm_validation import (
    NRMSE_MAX,
    PEARSON_MIN,
    REPLICA_NRMSE_MAX,
    component_aligned_rmsf,
    evaluate_henm_rmsf,
    select_henm_cutoff,
)
from AceCG.compute.henm import connected_components, load_henm_reference
from AceCG.io.trajectory import MPITrajReader


def _rmsf(paths, topology, trajectory_format, components, **universe_kwargs):
    """Component-aligned RMSF of one trajectory, streamed frame by frame."""
    reader = MPITrajReader(
        trajectory_files=[str(path) for path in paths],
        topology=str(topology),
        trajectory_format=trajectory_format,
        universe_kwargs=universe_kwargs,
        strategy="auto",
    )
    reader.scan(inspection_universe=reader.open_full())
    return component_aligned_rmsf(
        (frame.positions for frame in reader.iter_local()), components
    )


def replica_rmsf(path, topology, components):
    """RMSF of one replica dump, read as the unwrapped ``xu yu zu`` columns.

    Wrapped ``x y z`` coordinates break a network that crosses the box
    boundary, so a dump without unwrapped columns is refused.
    """
    return _rmsf(
        [path], topology, "LAMMPSDUMP", components, lammps_coordinate_convention="unwrapped"
    )


def _same_partition(left, right):
    return len(left) == len(right) and all(
        np.array_equal(a, b) for a, b in zip(left, right)
    )


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--reference", action="append", type=Path, required=True)
    parser.add_argument("--reference-topology", type=Path, required=True)
    parser.add_argument("--henm-root", type=Path, required=True)
    parser.add_argument(
        "--replica-pattern",
        default="cutoff_{cutoff:g}A/replica_*/production.lammpstrj",
    )
    parser.add_argument("--cutoffs", nargs="+", type=float, required=True)
    parser.add_argument("--reference-format", default="XTC")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metrics = {}
    # The reference trajectory is re-read only when the component partition
    # changes between cutoffs; larger cutoffs usually leave it unchanged.
    reference_components = None
    for cutoff in sorted(set(args.cutoffs)):
        candidate_dir = args.henm_root / f"cutoff_{cutoff:g}A"
        network = load_henm_reference(candidate_dir / "reference.npz")
        components = connected_components(network.n_sites, network.edges)
        isolated = [int(component[0]) for component in components if component.size == 1]
        if isolated:
            raise ValueError(
                f"cutoff {cutoff:g} has isolated sites (zero-based): {isolated}"
            )
        pattern = args.replica_pattern.format(cutoff=cutoff)
        replicas = sorted(args.henm_root.glob(pattern))
        if len(replicas) < 3:
            raise FileNotFoundError(
                f"cutoff {cutoff:g} has {len(replicas)} replica trajectories; expected 3"
            )
        if reference_components is None or not _same_partition(reference_components, components):
            reference_rmsf = _rmsf(
                args.reference, args.reference_topology, args.reference_format, components
            )
            reference_components = components
        metrics[cutoff] = evaluate_henm_rmsf(
            reference_rmsf,
            [replica_rmsf(path, candidate_dir / "henm.data", components) for path in replicas],
        )
    selection = select_henm_cutoff(metrics)
    payload = {
        "normalization": "RMSE divided by RMS target RMSF",
        "replica_metric": "maximum replica-to-replica-mean NRMSE",
        "gates": {
            "pearson_min": PEARSON_MIN,
            "nrmse_max": NRMSE_MAX,
            "replica_nrmse_max": REPLICA_NRMSE_MAX,
        },
        "selected_cutoff": selection.selected_cutoff,
        "passing_cutoffs": list(selection.passing_cutoffs),
        "extension_candidates": list(selection.extension_candidates),
        "status": "passed" if selection.selected_cutoff is not None else "extend_best_two",
        "candidates": {
            str(cutoff): {
                "pearson": item.pearson,
                "nrmse": item.nrmse,
                "replica_nrmse": item.replica_nrmse,
                "reference_rmsf": item.reference_rmsf.tolist(),
                "model_rmsf": item.model_rmsf.tolist(),
                "replica_rmsf": [value.tolist() for value in item.replica_rmsf],
            }
            for cutoff, item in sorted(metrics.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
