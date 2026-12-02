from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import MDAnalysis as mda
import pytest
import numpy as np
import yaml

from AceCG.configs.mapping_config import parse_mapping_text
from AceCG.compute.cgmap import CGMapper
from AceCG.topology.cgmap import CGMapSpec
from AceCG.topology.cgmap_builder import combine_mappings
from AceCG.workflows.mapping import MappingWorkflow, main


def _write_four_residue_trajectory(tmp_path):
    topology = tmp_path / "protein.pdb"
    trajectory = tmp_path / "protein.xtc"
    topology.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  GLY A   2       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  SER A   3       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  CA  THR A   4       5.000   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    universe = mda.Universe(str(topology))
    frames = (
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        np.array([[0.0, 0.1, 0.0], [1.0, -0.1, 0.0], [4.0, 0.2, 0.0], [5.0, -0.2, 0.0]]),
        np.array([[0.0, -0.1, 0.0], [1.0, 0.1, 0.0], [4.0, -0.2, 0.0], [5.0, 0.2, 0.0]]),
    )
    with mda.Writer(str(trajectory), n_atoms=4) as writer:
        for positions in frames:
            universe.atoms.positions = positions
            writer.write(universe.atoms)
    return topology, trajectory


def test_mapping_workflow_reads_shared_spine_and_authors_compilable_yaml(tmp_path):
    topology, trajectory = _write_four_residue_trajectory(tmp_path)
    output = tmp_path / "mapping"
    config = parse_mapping_text(
        f"""
[mapping_input]
topology_files = ["{topology}"]
trajectory_files = ["{trajectory}"]
selection = protein and name CA
already_aligned = true

[mapping_solver]
method = contiguous
n_sites = 2

[mapping_output]
output_dir = {output}
coordinate_policy = ones
force_policy = none
"""
    )
    solution = MappingWorkflow(config).run()
    assert len(solution.groups) == 2
    result = json.loads((output / "mapping_result.json").read_text(encoding="utf-8"))
    assert result["frames"] == 3
    assert result["groups"] == [[0, 1, 2], [3]]
    mapping = yaml.safe_load((output / "mapping.yaml").read_text(encoding="utf-8"))
    spec = CGMapSpec.from_mapping(mapping, n_atoms=4)
    assert spec.n_sites == 2


def test_rigidly_moved_frames_are_aligned_back_before_accumulation(tmp_path):
    # Two three-residue blocks with distinct collective motions: the mapping
    # solution is the two blocks whether or not the frames also tumble.
    topology = tmp_path / "six.pdb"
    topology.write_text(
        "".join(
            f"ATOM  {index + 1:5d}  CA  ALA A{index + 1:4d}    "
            f"{4.0 * index:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
            for index in range(6)
        )
        + "END\n",
        encoding="utf-8",
    )
    universe = mda.Universe(str(topology))
    generator = np.random.default_rng(29405)
    rest = universe.atoms.positions.astype(np.float64).copy()
    still, tumbling = tmp_path / "still.xtc", tmp_path / "tumbling.xtc"
    with mda.Writer(str(still), n_atoms=6) as plain, mda.Writer(str(tumbling), n_atoms=6) as moved:
        for _ in range(12):
            frame = rest.copy()
            frame[:3, 1] += generator.normal(scale=1.0)
            frame[3:, 2] += generator.normal(scale=1.0)
            universe.atoms.positions = frame
            plain.write(universe.atoms)
            angle = generator.uniform(0.0, 2.0 * np.pi)
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
            )
            universe.atoms.positions = frame @ rotation.T + generator.uniform(-40.0, 40.0, size=3)
            moved.write(universe.atoms)

    def solve(trajectory_path, output):
        config = parse_mapping_text(
            f"""
[mapping_input]
topology_files = ["{topology}"]
trajectory_files = ["{trajectory_path}"]
selection = protein and name CA
already_aligned = false
alignment_selection = all

[mapping_solver]
method = contiguous
n_sites = 2

[mapping_output]
output_dir = {output}
force_policy = none
"""
        )
        return MappingWorkflow(config).run()

    reference = solve(still, tmp_path / "still")
    realigned = solve(tumbling, tmp_path / "tumbling")
    assert [group.tolist() for group in reference.groups] == [[0, 1, 2], [3, 4, 5]]
    assert [group.tolist() for group in realigned.groups] == [[0, 1, 2], [3, 4, 5]]
    np.testing.assert_allclose(
        realigned.objective_terms["dynamic_raw"],
        reference.objective_terms["dynamic_raw"],
        rtol=1.0e-3,
    )


def test_cli_overrides_reach_the_mapping_config(tmp_path):
    topology, trajectory = _write_four_residue_trajectory(tmp_path)
    config = tmp_path / "mapping.acg"
    config.write_text(
        f"""
[mapping_input]
topology_files = ["{topology}"]
trajectory_files = ["{trajectory}"]

[mapping_solver]
method = contiguous
n_sites = 2

[mapping_output]
output_dir = out
force_policy = none
""",
        encoding="utf-8",
    )
    assert main([str(config), "--no-mpi", "--solver.n_sites", "3"]) == 0
    result = json.loads((tmp_path / "out" / "mapping_result.json").read_text(encoding="utf-8"))
    assert len(result["groups"]) == 3


def test_subunit_maps_combine_into_one_complex_map_at_atom_offsets(tmp_path):
    topology, trajectory = _write_four_residue_trajectory(tmp_path)
    maps = []
    for name, sites in (("first", 2), ("second", 3)):
        output = tmp_path / name
        MappingWorkflow(
            parse_mapping_text(
                f"""
[mapping_input]
topology_files = ["{topology}"]
trajectory_files = ["{trajectory}"]

[mapping_solver]
method = contiguous
n_sites = {sites}

[mapping_output]
output_dir = {output}
site_prefix = {name.upper()}_
force_policy = none
"""
            )
        ).run()
        maps.append(yaml.safe_load((output / "mapping.yaml").read_text(encoding="utf-8")))

    # The complex holds four padding atoms and then both four-atom subunits.
    combined = combine_mappings([(maps[0], 4), (maps[1], 8)])
    spec = CGMapSpec.from_mapping(combined, n_atoms=12, masses=np.full(12, 12.0))
    parts = [CGMapSpec.from_mapping(item, n_atoms=4, masses=np.full(4, 12.0)) for item in maps]
    assert (spec.n_sites, spec.n_mol) == (5, 2)
    np.testing.assert_allclose(
        spec.site_masses_array(),
        np.concatenate([part.site_masses_array() for part in parts]),
    )
    positions = np.random.default_rng(5349).normal(size=(12, 3))
    mapped = CGMapper(spec, unwrap="none", wrap=False).map_frame(positions).positions
    expected = np.concatenate(
        [
            CGMapper(part, unwrap="none", wrap=False).map_frame(positions[start : start + 4]).positions
            for part, start in zip(parts, (4, 8))
        ]
    )
    np.testing.assert_allclose(mapped, expected, rtol=0.0, atol=1.0e-12)


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="MPI launcher is unavailable")
def test_mpi_ranks_reduce_to_the_serial_mapping(tmp_path):
    pytest.importorskip("mpi4py")
    topology, trajectory = _write_four_residue_trajectory(tmp_path)
    for name, launch in (("serial", ["--no-mpi"]), ("mpi", [])):
        config = tmp_path / f"{name}.acg"
        config.write_text(
            f"""
[mapping_input]
topology_files = ["{topology}", "{topology}"]
trajectory_files = ["{trajectory}", "{trajectory}"]

[mapping_solver]
method = unrestricted
n_sites = 2
n_starts = 2
seeds = [30755, 29405]

[mapping_output]
output_dir = {name}
force_policy = none
""",
            encoding="utf-8",
        )
        command = [sys.executable, "-m", "AceCG.workflows.mapping", str(config), *launch]
        if name == "mpi":
            command = ["mpirun", "-n", "2", *command]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
        assert completed.returncode == 0, completed.stderr
    serial = json.loads((tmp_path / "serial" / "mapping_result.json").read_text(encoding="utf-8"))
    mpi = json.loads((tmp_path / "mpi" / "mapping_result.json").read_text(encoding="utf-8"))
    assert mpi["labels"] == serial["labels"]
    assert mpi["frames"] == serial["frames"] == 6
    for term, value in serial["objective_terms"].items():
        assert mpi["objective_terms"][term] == pytest.approx(value, rel=1.0e-12, abs=1.0e-14)
