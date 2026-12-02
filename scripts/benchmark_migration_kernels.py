#!/usr/bin/env python3
"""Reproducible, non-gating benchmarks for migrated scientific kernels."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import resource
import sys
import sysconfig
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy

from AceCG.analysis.boltzmann import boltzmann_mean_force
from AceCG.analysis.mapping import MappingProblem
from AceCG.analysis.rdf import DistributionResult
from AceCG.compute.henm import (
    accumulate_henm_frame,
    grounded_coordinates,
    init_henm_moments,
    network_covariance,
    network_hessian,
    predicted_edge_variances,
)
from AceCG.configs.mapping_config import MappingObjectiveConfig, UnrestrictedMappingOptions
from AceCG.solvers.mapping import solve_contiguous_mapping, solve_unrestricted_mapping
from AceCG.topology.types import InteractionKey


def _mapping_problem(n_items: int, n_features: int) -> MappingProblem:
    item = np.arange(n_items, dtype=np.float64)[:, None]
    feature = np.arange(n_features, dtype=np.float64)[None, :]
    values = np.sin(0.013 * item * (feature + 1.0)) + np.cos(
        0.021 * (item + 1.0) * (feature + 0.5)
    )
    positions = np.column_stack(
        (np.sin(item[:, 0] * 0.05), np.cos(item[:, 0] * 0.05), item[:, 0] * 0.01)
    )
    return MappingProblem(
        dynamic_gram=values @ values.T,
        equilibrium_positions=positions,
        item_weights=np.ones(n_items),
        chain_ids=np.zeros(n_items, dtype=np.int32),
        residue_ids=np.arange(n_items, dtype=np.int32),
        allowed_site_domains=None,
        objective=MappingObjectiveConfig(dynamic_weight=1.0, geometry_weight=0.05),
    )


def _contiguous_case(n_items: int) -> dict[str, object]:
    n_sites = min(20, max(2, n_items // 32))
    solution = solve_contiguous_mapping(_mapping_problem(n_items, 18), n_sites)
    return {
        "items": n_items,
        "sites": n_sites,
        "objective": solution.objective_terms["total"],
        "finite": bool(np.isfinite(solution.objective_terms["total"])),
    }


def _unrestricted_case(n_features: int) -> dict[str, object]:
    options = UnrestrictedMappingOptions(
        n_starts=2,
        seeds=(30755, 29405),
        max_lloyd_passes=5,
        max_refinement_passes=2,
        retain_top=2,
    )
    solution = solve_unrestricted_mapping(
        _mapping_problem(375, n_features),
        20,
        options,
        np.random.default_rng(30755),
    )
    return {
        "items": 375,
        "features": n_features,
        "starts": 2,
        "objective": solution.objective_terms["total"],
        "finite": bool(np.isfinite(solution.objective_terms["total"])),
    }


def _henm_case(n_sites: int) -> dict[str, object]:
    theta = np.arange(n_sites, dtype=np.float64) * 0.37
    coordinates = np.column_stack(
        (8.0 * np.cos(theta), 8.0 * np.sin(theta), 0.2 * theta)
    )
    left = np.repeat(np.arange(n_sites, dtype=np.int32), 2)
    right = np.column_stack(
        ((np.arange(n_sites) + 1) % n_sites, (np.arange(n_sites) + 2) % n_sites)
    ).reshape(-1)
    edges = np.column_stack((left, right)).astype(np.int32)
    springs = np.full(edges.shape[0], 2.0)
    keep = grounded_coordinates(network_hessian(coordinates, edges, springs), 1.0e-10)
    nullity = coordinates.size - keep.size
    covariance = network_covariance(coordinates, edges, springs, keep, 310.0)
    variance = predicted_edge_variances(coordinates, edges, covariance)
    return {
        "sites": n_sites,
        "edges": int(edges.shape[0]),
        "nullity": nullity,
        "finite": bool(np.all(np.isfinite(covariance)) and np.all(np.isfinite(variance))),
    }


def _henm_moments_case(n_sites: int, n_frames: int) -> dict[str, object]:
    left, right = np.triu_indices(n_sites, k=1)
    pairs = np.column_stack((left, right))
    state = init_henm_moments(pairs, np.zeros(left.size))
    for frame in range(n_frames):
        theta = np.arange(n_sites, dtype=np.float64) * 0.37 + 0.01 * frame
        positions = np.column_stack(
            (8.0 * np.cos(theta), 8.0 * np.sin(theta), 0.2 * theta)
        )
        accumulate_henm_frame(state, positions)
    return {
        "sites": n_sites,
        "frames": n_frames,
        "finite": bool(
            np.all(np.isfinite(state.shifted_sum))
            and np.all(np.isfinite(state.shifted_square_sum))
        ),
    }


def _ib_case(n_bins: int) -> dict[str, object]:
    key = InteractionKey.pair("A", "A")
    x = np.linspace(2.375, 7.0, n_bins)
    dx = x[1] - x[0]
    values = 1.0 + 0.2 * np.exp(-np.square((x - 3.4) / 0.5))
    target = DistributionResult(
        key=key,
        x=x,
        values=values,
        counts=np.full(n_bins, 100.0),
        edges=np.concatenate(([x[0] - 0.5 * dx], x + 0.5 * dx)),
        mode="rdf",
        variable="distance",
        n_frames=100,
        weight_sum=100.0,
        meta={"units": "angstrom"},
    )
    _, force = boltzmann_mean_force(target, temperature=298.15)
    return {"bins": n_bins, "finite": bool(np.all(np.isfinite(force)))}


def _measure(function, *args) -> dict[str, object]:
    tracemalloc.start()
    started = time.perf_counter()
    result = function(*args)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "elapsed_seconds": elapsed,
        "peak_traced_bytes": peak,
        "result": result,
    }


def _metadata() -> dict[str, object]:
    with contextlib.redirect_stdout(io.StringIO()) as capture:
        np.__config__.show()
    cpu_lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    cpu_model = next(
        line.split(":", 1)[1].strip()
        for line in cpu_lines
        if line.lower().startswith("model name")
    )
    from mpi4py import MPI

    return {
        "hostname": platform.node(),
        "cpu_model": cpu_model,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blas_configuration": capture.getvalue(),
        "mpi": MPI.Get_library_version().strip(),
        "compiler": sysconfig.get_config_var("CC"),
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--profile", choices=("quick", "full"), default="quick")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contiguous_sizes = (128, 256) if args.profile == "quick" else (512, 1024, 2048)
    henm_sizes = (40,) if args.profile == "quick" else (40, 100, 300)
    ib_sizes = (93,) if args.profile == "quick" else (93, 1042)
    unrestricted_features = 600 if args.profile == "quick" else 3000
    cases = {
        "mapping_contiguous": {
            str(size): _measure(_contiguous_case, size) for size in contiguous_sizes
        },
        "mapping_unrestricted": _measure(
            _unrestricted_case, unrestricted_features
        ),
        "henm_dense": {str(size): _measure(_henm_case, size) for size in henm_sizes},
        "henm_moments": {
            str(size): _measure(_henm_moments_case, size, 20) for size in henm_sizes
        },
        "inverse_boltzmann": {
            str(size): _measure(_ib_case, size) for size in ib_sizes
        },
    }
    payload = {
        "schema_version": "acecg.migration_benchmark.v1",
        "profile": args.profile,
        "timings_are_acceptance_gates": False,
        "metadata": _metadata(),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
