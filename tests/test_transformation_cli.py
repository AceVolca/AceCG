"""The shared CLI runner of the trajectory transformations (trajmap, vpgrower, mapopt, henm)."""

import pytest

from AceCG.workflows.base import _run_transformation_cli


def test_transformation_cli_refuses_a_parallel_launch_without_mpi(monkeypatch):
    class _Never:
        def __init__(self, *args, **kwargs):
            raise AssertionError("workflow must not start")

    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "4")
    with pytest.raises(RuntimeError, match="independent serial"):
        _run_transformation_cli(
            _Never, lambda path: object(), prog="acg-test", description="", argv=["x.acg"]
        )
