import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

import AceCG.workflows.henm as henm_workflow
from AceCG.configs.henm_config import parse_henm_text
from AceCG.solvers.henm import fit_hetero_enm
from AceCG.workflows.henm import HeteroENMWorkflow, main


def _replica_runner():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_henm_replicas.py"
    spec = importlib.util.spec_from_file_location("run_henm_replicas", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_henm_config_and_small_xyz_workflow(tmp_path, capsys, monkeypatch):
    trajectory = tmp_path / "two.xyz"
    trajectory.write_text(
        """2
frame 0
X 0.0 0.0 0.0
X 1.0 0.0 0.0
2
frame 1
X 0.0 0.0 0.0
X 1.1 0.0 0.0
2
frame 2
X 0.0 0.0 0.0
X 0.9 0.0 0.0
2
frame 3
X 0.0 0.0 0.0
X 1.05 0.0 0.0
""",
        encoding="utf-8",
    )
    output = tmp_path / "henm"
    config = parse_henm_text(
        f"""
[henm_input]
trajectory_files = ["{trajectory}"]
trajectory_format = XYZ
temperature = 305.0
cutoffs = [2.0]

[henm_fit]
initial_spring = 2.0
minimum_spring = 0.002
maximum_spring = 2000.0
max_iterations = 5

[henm_output]
output_dir = {output}
default_mass = 12.0
"""
    )
    result = HeteroENMWorkflow(config).run()[2.0]
    assert result.reference.edges.shape == (1, 2)
    candidate = output / "cutoff_2A"
    # LAMMPS harmonic bonds use E = K (r - r0)^2, so K is half the network spring.
    settings = (candidate / "henm.settings").read_text(encoding="utf-8").splitlines()
    assert settings == [
        "bond_style harmonic",
        f"bond_coeff 1 {result.spring_constants[0] / 2.0:.12g} {result.reference.rest_length[0]:.12g}",
    ]
    universe = mda.Universe(str(candidate / "henm.data"))
    assert universe.atoms.n_atoms == 2
    assert len(universe.bonds) == 1
    np.testing.assert_allclose(universe.atoms.masses, [12.0, 12.0])
    np.testing.assert_allclose(
        universe.atoms.positions, result.reference.average_structure, rtol=0.0, atol=1.0e-5
    )
    runner = _replica_runner()
    replica_script = runner._replica_input(candidate)
    assert "langevin 305 305" in replica_script
    assert "velocity all create 305" in replica_script
    assert "group component_1 id 1 2" in replica_script
    # Unwrapped dump columns; the protocol step counts unless overridden.
    assert "dump production all custom 500 production.lammpstrj id type xu yu zu" in replica_script
    assert "run 100000\n" in replica_script and "run 1000000\n" in replica_script
    smoke = runner._replica_input(candidate, equilibration_steps=1000, production_steps=5000)
    assert "run 1000\n" in smoke and "run 5000\n" in smoke
    assert henm_workflow.load_henm_reference(candidate / "reference.npz").frame_count == 4
    with np.load(candidate / "result.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["spring_constants"], result.spring_constants)
        assert str(saved["termination"]) == result.termination
        assert (int(saved["iterations"]), int(saved["nullity"]), int(saved["floppy_modes"])) == (5, 5, 0)
    log = capsys.readouterr().out
    assert "4 frames, 2 sites, 1 candidate pairs within 17 A of frame 0" in log
    assert "1 cutoffs over 1 ranks" in log
    assert "cutoff 2 A: 1 edges" in log
    assert "nullity 5 = 5 rigid + 0 floppy; sites with < 3 edges (atom ids): 1 2" in log
    # Five Newton steps from 2 do not reach the ~110 spring: the fit stops on
    # max_iterations and says so.
    assert result.termination == "max_iterations"
    assert "WARNING" in log and "NOT CONVERGED" in log and "max_iterations after 5 iterations" in log

    restart_output = tmp_path / "henm_restart"
    restart_config = parse_henm_text(
        f"""
[henm_input]
trajectory_files = ["{trajectory}"]
trajectory_format = XYZ
temperature = 305.0
cutoffs = [2.0]

[henm_fit]
initial_spring = 2.0
minimum_spring = 0.002
maximum_spring = 2000.0
max_iterations = 1

[henm_output]
output_dir = {restart_output}
restart_root = {output}
default_mass = 12.0
"""
    )
    seen = {}

    def spy(reference, settings, **restart):
        seen.update(restart)
        return fit_hetero_enm(reference, settings, **restart)

    monkeypatch.setattr(henm_workflow, "fit_hetero_enm", spy)
    restarted = HeteroENMWorkflow(restart_config).run()[2.0]
    # The restart continues from the saved springs.
    np.testing.assert_array_equal(seen["initial_k"], result.spring_constants)
    assert restarted.mismatch_history[0] == pytest.approx(result.mismatch_history[-1], rel=1.0e-9)


def test_cli_overrides_reach_the_henm_config(tmp_path, capsys):
    trajectory = tmp_path / "three.xyz"
    trajectory.write_text(
        "".join(
            f"3\nframe {index}\nX 0.0 0.0 0.0\nX {1.0 + shift:.3f} 0.0 0.0\nX 0.0 {1.0 - shift:.3f} 0.0\n"
            for index, shift in enumerate((0.0, 0.1, -0.1, 0.05))
        ),
        encoding="utf-8",
    )
    config = tmp_path / "henm.acg"
    config.write_text(
        f"""
[henm_input]
trajectory_files = ["{trajectory}"]
trajectory_format = XYZ
cutoffs = [2.0]

[henm_fit]
max_iterations = 5

[henm_output]
output_dir = out
""",
        encoding="utf-8",
    )
    assert main([str(config), "--no-mpi", "--input.cutoffs", "[1.2]", "--input.start", "1"]) == 0
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["cutoff_1.2A"]
    reference = henm_workflow.load_henm_reference(tmp_path / "out" / "cutoff_1.2A" / "reference.npz")
    assert (reference.edges.shape[0], reference.frame_count) == (2, 3)
    # The reference frame defaults to the first selected frame.
    assert "3 frames, 3 sites, 3 candidate pairs within 16.2 A of frame 1" in capsys.readouterr().out
    # Overrides are validated like the file.
    with pytest.raises(Exception, match="skin must be positive"):
        main([str(config), "--no-mpi", "--input.skin", "-5"])


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="MPI launcher is unavailable")
def test_mpi_ranks_reduce_to_the_serial_network(tmp_path):
    pytest.importorskip("mpi4py")
    trajectory = tmp_path / "three.xyz"
    trajectory.write_text(
        "".join(
            f"3\nframe {index}\nX 0.0 0.0 0.0\nX {1.0 + shift:.3f} 0.0 0.0\nX 0.0 {1.0 - shift:.3f} 0.0\n"
            for index, shift in enumerate((0.0, 0.1, -0.1, 0.05, -0.02))
        ),
        encoding="utf-8",
    )
    for name, launch in (("serial", ["--no-mpi"]), ("mpi", [])):
        config = tmp_path / f"{name}.acg"
        config.write_text(
            f"""
[henm_input]
trajectory_files = ["{trajectory}"]
trajectory_format = XYZ
cutoffs = [1.2, 2.0]

[henm_fit]
max_iterations = 5

[henm_output]
output_dir = {name}
""",
            encoding="utf-8",
        )
        command = [sys.executable, "-m", "AceCG.workflows.henm", str(config), *launch]
        if name == "mpi":
            command = ["mpirun", "-n", "2", *command]
        env = dict(os.environ)
        # The ranks import the AceCG under test, not necessarily this checkout's.
        env["PYTHONPATH"] = str(Path(henm_workflow.__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
        assert completed.returncode == 0, completed.stderr
        if name == "mpi":
            # Rank 0 fits 1.2 A and rank 1 fits 2.0 A, each cutoff once.
            assert completed.stdout.count("cutoff 1.2 A: 2 edges") == 1
            assert completed.stdout.count("cutoff 2 A: 3 edges") == 1
            assert "rank=1" in completed.stdout.split("cutoff 2 A: 3 edges")[0].rsplit("\n", 1)[-1]
    for cutoff in ("1.2", "2"):
        with np.load(tmp_path / "serial" / f"cutoff_{cutoff}A" / "reference.npz") as serial, np.load(
            tmp_path / "mpi" / f"cutoff_{cutoff}A" / "reference.npz"
        ) as mpi:
            for name in ("edges", "rest_length", "distance_std", "average_structure"):
                np.testing.assert_allclose(mpi[name], serial[name], rtol=1.0e-12, atol=1.0e-14)
        assert (tmp_path / "mpi" / f"cutoff_{cutoff}A" / "henm.settings").read_text() == (
            tmp_path / "serial" / f"cutoff_{cutoff}A" / "henm.settings"
        ).read_text()


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="MPI launcher is unavailable")
def test_a_read_error_on_one_rank_stops_every_rank(tmp_path):
    # Rank 1 reads the last two frames, the last with a short atom line; rank
    # 0 must not wait for it in the moment reduction.
    lines = []
    for step in range(4):
        rows = ["1 1 0.0 0.0 0.0", f"2 1 {1.0 + 0.05 * step:.3f} 0.0 0.0", "3 1 0.0 1.0 0.0"]
        if step == 3:
            rows[2] = "3 1 0.0"
        lines += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", "3",
                  "ITEM: BOX BOUNDS pp pp pp", "-50 50", "-50 50", "-50 50", "ITEM: ATOMS id type x y z", *rows]
    trajectory = tmp_path / "broken.lammpstrj"
    trajectory.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = tmp_path / "henm.acg"
    config.write_text(
        f"""
[henm_input]
trajectory_files = ["{trajectory}"]
trajectory_format = LAMMPSDUMP
cutoffs = [2.0]

[henm_output]
output_dir = out
""",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(henm_workflow.__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        ["mpirun", "-n", "2", sys.executable, "-m", "AceCG.workflows.henm", str(config)],
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert completed.returncode != 0
    assert "atom line 3 of frame 3" in completed.stderr
