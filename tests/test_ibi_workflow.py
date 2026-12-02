"""IB and IBI workflows on the Forcefield-centric sampling spine.

The sampler/scheduler doubles emulate a dilute gas, where the sampled RDF of
the current forcefield is exactly ``exp(-beta U(r))``. IBI with any damping
then contracts towards the target potential, which makes convergence,
checkpoint resume, and the IB fit testable without LAMMPS.
"""

import copy
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from AceCG.analysis.rdf import DistributionResult
from AceCG.configs.parser import parse_acg_file
from AceCG.potentials.bspline import BSplinePotential
from AceCG.topology.forcefield import Forcefield
from AceCG.topology.types import InteractionKey
from AceCG.units import K_B_KCAL_PER_MOL_K
from AceCG.workflows.base import BaseWorkflow
from AceCG.workflows.ibi import IBIWorkflow, IBWorkflow
from AceCG.workflows.sampling import SamplingWorkflow

from repo_assets import needs_pipeline_data

TEMPERATURE = 300.0
BETA = 1.0 / (K_B_KCAL_PER_MOL_K * TEMPERATURE)
KEY = InteractionKey.pair("A", "A")
EDGES = np.linspace(3.0, 9.0, 61)
X = 0.5 * (EDGES[:-1] + EDGES[1:])


def _bspline(coefficients):
    return BSplinePotential(
        "A", "A",
        knots=BSplinePotential.clamped_uniform_knots(2.5, 9.0, 16, 3),
        coefficients=np.asarray(coefficients, dtype=float),
        degree=3,
        cutoff=9.0,
    )


TARGET_POTENTIAL = _bspline(0.4 * np.sin(np.linspace(0.0, 3.0, 16)) * np.linspace(1.0, 0.0, 16))


def _rdf(potential) -> DistributionResult:
    return DistributionResult(
        key=KEY,
        x=X.copy(),
        values=np.exp(-BETA * potential.value(X)),
        counts=np.full(X.size, 100.0),
        edges=EDGES.copy(),
        mode="rdf",
        variable="distance",
        n_frames=10,
        weight_sum=10.0,
        meta={"units": "angstrom"},
    )


class _Sampler:
    def __init__(self):
        self.epochs = 0

    def init_epoch(self, *, iteration_index, epoch_dir, n_runs=1):
        run_dir = Path(epoch_dir) / "run_0000"
        run_dir.mkdir(parents=True, exist_ok=True)
        plan = SimpleNamespace(
            run_dir=run_dir,
            input_script_path=run_dir / "in.lmp",
            trajectory_path=run_dir / "dump.lammpstrj",
            trajectory_format=None,
        )
        return SimpleNamespace(replica_plans=[plan])

    def clean_epoch(self, state):
        self.epochs += 1

    def state_dict(self):
        return {"epochs": self.epochs}

    def load_state_dict(self, state):
        self.epochs = int(state["epochs"])


class _DiluteGasScheduler:
    """Writes the dilute-gas RDF of the staged forcefield as the post result."""

    def __init__(self):
        self.steps = []

    def run_iteration(self, xz_tasks, zbx_tasks, *, iter_dir=None):
        (task,) = xz_tasks
        self.steps.append(task.post_spec["steps"][0])
        with open(task.post_spec["forcefield_path"], "rb") as handle:
            forcefield = pickle.load(handle)
        with open(Path(task.run_dir) / "result.pkl", "wb") as handle:
            pickle.dump({KEY: _rdf(forcefield[KEY][0])}, handle)
        return SimpleNamespace(xz_ok=True)

    def state_dict(self):
        return {"steps": len(self.steps)}

    def load_state_dict(self, state):
        assert state["steps"] >= 0


def _config(tmp_path, *, method, n_epochs=1, start=0, tolerance=1e-4, lr=0.5, cache=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    target_path = tmp_path / "target.pkl"
    with open(target_path, "wb") as handle:
        pickle.dump({KEY: _rdf(TARGET_POTENTIAL)}, handle)
    cache_line = f"all_atom_data_path = {target_path}" if cache else ""
    (tmp_path / "ff.settings").write_text("# tables are read by a test double\n", encoding="utf-8")
    path = tmp_path / f"{method}_{start}.acg"
    path.write_text(
        f"""
[system]
topology_file = cg.data
forcefield_path = ff.settings
pair_style = table
table_fit = bspline
type_names = {{1: "A"}}
cutoff = 9.0

[training]
method = {method}
temperature = {TEMPERATURE}
lr = {lr}
n_epochs = {n_epochs}
start_epoch = {start}
seed = 2076
output_dir = {tmp_path / "run"}

[sampling]
input = in.lmp
engine_command = lmp

[aa_ref]
trajectory_files = ["aa.lammpstrj"]
ref_type_names = {{1: "A"}}
every = 2
{cache_line}

[ibi]
pair_r_min = 3.0
r_max = 9.0
nbins_pair = 60
inner_repulsive_force = 30.0
consecutive_iterations = 2
weighted_rms_tolerance = {tolerance}
update_rms_tolerance = {tolerance}
""",
        encoding="utf-8",
    )
    return parse_acg_file(path)


@pytest.fixture
def sampling_doubles(monkeypatch):
    initial = Forcefield({KEY: [_bspline(np.zeros(16))]})
    monkeypatch.setattr(BaseWorkflow, "_build_topology", lambda self: None)
    monkeypatch.setattr(BaseWorkflow, "_build_forcefield", lambda self: copy.deepcopy(initial))
    monkeypatch.setattr(
        BaseWorkflow,
        "_build_resource_pool",
        lambda self, sim_cmd=None: SimpleNamespace(hosts=[SimpleNamespace(n_cpus=1)]),
    )
    monkeypatch.setattr(SamplingWorkflow, "_build_scheduler", lambda self: _DiluteGasScheduler())
    monkeypatch.setattr(SamplingWorkflow, "_build_sampler", lambda self: _Sampler())
    monkeypatch.setattr(
        BaseWorkflow,
        "_write_lammps_forcefield_bundle",
        lambda self, ff_dir, **kwargs: Path(ff_dir).mkdir(parents=True, exist_ok=True),
    )


def test_ibi_converges_to_the_dilute_gas_target(tmp_path, sampling_doubles):
    workflow = IBIWorkflow(_config(tmp_path, method="ibi", n_epochs=60))
    result = workflow.run()

    assert result["status"] == "converged"
    assert result["history"][-1]["consecutive_converged"] == 2
    step = workflow.scheduler.steps[0]
    assert step["step_mode"] == "rdf" and step["interaction_keys"] == [KEY.label()]
    fitted = workflow.forcefield[KEY][0]
    np.testing.assert_allclose(fitted.force(X), TARGET_POTENTIAL.force(X), atol=2e-3)
    assert (tmp_path / "run" / "final_ff" / "forcefield_snapshot.pkl").exists()


def test_ibi_resume_matches_the_uninterrupted_run(tmp_path, sampling_doubles):
    straight = IBIWorkflow(_config(tmp_path / "a", method="ibi", n_epochs=4, tolerance=0.0))
    straight_result = straight.run()

    first = IBIWorkflow(_config(tmp_path / "b", method="ibi", n_epochs=2, tolerance=0.0))
    first.run()
    resumed = IBIWorkflow(_config(tmp_path / "b", method="ibi", n_epochs=4, start=2, tolerance=0.0))
    resumed_result = resumed.run()

    np.testing.assert_array_equal(resumed.forcefield.param_array(), straight.forcefield.param_array())
    assert [r["epoch"] for r in resumed_result["history"]] == [0, 1, 2, 3]
    assert resumed_result["history"] == straight_result["history"]
    assert resumed.sampler.epochs == 4


def test_ib_computes_target_distributions_on_the_distributed_post(
    tmp_path, sampling_doubles, monkeypatch
):
    specs = []

    def _fake_run_post(spec, pool, *, run_dir, python_exe=None):
        specs.append(spec)
        with open(spec["steps"][0]["output_file"], "wb") as handle:
            pickle.dump({KEY: _rdf(TARGET_POTENTIAL)}, handle)

    monkeypatch.setattr("AceCG.workflows.base.run_post", _fake_run_post)
    workflow = IBWorkflow(_config(tmp_path, method="ib", cache=False))
    result = workflow.run()

    (spec,) = specs
    assert spec["steps"][0]["step_mode"] == "rdf"
    assert spec["steps"][0]["interaction_keys"] == [KEY.label()]
    assert spec["every"] == 2
    assert result["interactions"] == [KEY.label()]
    fitted = workflow.forcefield[KEY][0]
    sampled = (X > 3.3) & (X < 8.7)
    np.testing.assert_allclose(
        fitted.force(X[sampled]), TARGET_POTENTIAL.force(X[sampled]), atol=0.02
    )
    core = fitted.force(np.linspace(2.5, 2.9, 9))
    assert np.all(np.diff(core) < 0.0) and core[0] > 25.0


@needs_pipeline_data
def test_water_ib_ibi_pipeline_configs_pin_scientific_contracts():
    ROOT = Path(__file__).resolve().parents[1]
    water = ROOT / "configs" / "pipelines" / "water_1site"
    ib = parse_acg_file(water / "ib.acg")
    # The IBI stage starts from the IB output bundle; parse it against the template.
    ibi = parse_acg_file(
        water / "ibi.acg",
        overrides={"system__forcefield_path": str(ROOT / "data" / "water_1site" / "lammps" / "water.settings")},
    )
    for config in (ib, ibi):
        assert config.training.temperature == 298.15
        assert config.system.table_fit == "bspline"
        assert (config.ibi.pair_r_min, config.ibi.r_max, config.ibi.nbins_pair) == (2.375, 7.0, 93)
    assert ib.training.method == "ib" and ib.ibi.inner_repulsive_force == 75.0
    assert ibi.training.method == "ibi"
    assert ibi.training.lr == 0.2 and ibi.training.n_epochs == 50
    assert ibi.ibi.taper_bins == 10 and ibi.ibi.consecutive_iterations == 3
    assert ibi.aa_ref.all_atom_data_path.endswith("results/ib/aa_precompute/aa_distributions.pkl")


def test_ibi_histograms_target_and_sampled_ensembles_identically(
    tmp_path, sampling_doubles, monkeypatch
):
    target_steps = []

    def _fake_run_post(spec, pool, *, run_dir, python_exe=None):
        target_steps.append(dict(spec["steps"][0]))
        with open(spec["steps"][0]["output_file"], "wb") as handle:
            pickle.dump({KEY: _rdf(TARGET_POTENTIAL)}, handle)

    monkeypatch.setattr("AceCG.workflows.base.run_post", _fake_run_post)
    workflow = IBIWorkflow(_config(tmp_path, method="ibi", n_epochs=1, cache=False, lr=0.3))
    workflow.run()

    (target_step,) = target_steps
    sampled_step = dict(workflow.scheduler.steps[0])
    assert target_step.pop("output_file").endswith("aa_distributions.pkl")
    assert sampled_step.pop("output_file") == "result.pkl"
    assert sampled_step == target_step
    assert workflow.trainer.optimizer.lr == pytest.approx(0.3)
