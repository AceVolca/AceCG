from __future__ import annotations

import os
import random
import re
import subprocess
import sys
from pathlib import Path


from AceCG.io.logger import ScalarLog
from AceCG.samplers.base import BaseSampler, InitConfigRecord

from repo_assets import needs_pipeline_data

pytestmark = needs_pipeline_data

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "materialize_dppc_forcefield.py"


def _run(*args: object) -> None:
    subprocess.run(
        [sys.executable, str(SCRIPT), *(str(value) for value in args)],
        cwd=ROOT,
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_dppc_system_directories_stage_and_select_the_sampled_forcefield(tmp_path):
    pipeline = ROOT / "configs" / "pipelines" / "dppc_10site"
    lammps = ROOT / "data" / "dppc_10site" / "lammps"
    template = pipeline / "real.settings.template"
    fm_tables = tmp_path / "fm"
    fm_tables.mkdir()
    for name in sorted(set(re.findall(r"(\S+\.table)", template.read_text(encoding="utf-8")))):
        (fm_tables / name).write_text("FM table\n", encoding="utf-8")
    rem_system = tmp_path / "rem_system"
    _run(
        "init-rem", "--tables", fm_tables, "--template", template,
        "--lammps-input", lammps / "in.rem.lmp", "--output", rem_system,
    )
    assert (rem_system / "system.settings").read_text() == template.read_text()
    # The LAMMPS input includes system.settings beside it, so the sampler can stage it.
    cg_data = tmp_path / "cg.data"
    cg_data.write_text("LAMMPS data placeholder\n", encoding="utf-8")
    sampler = BaseSampler(
        sim_input=rem_system / "in.rem.lmp", sim_backend="lammps",
        init_config_pool=[InitConfigRecord(path=cg_data)], replay_mode="off",
        rng=random.Random(0),
    )
    (plan,) = sampler.init_epoch(
        iteration_index=0, epoch_dir=tmp_path / "epoch", n_runs=1
    ).replica_plans
    assert (plan.run_dir / "system.settings").exists()
    assert (plan.run_dir / "start.data").exists()

    training = tmp_path / "training"
    scalars = ScalarLog(training / "scalars.tsv")
    training.mkdir()
    for epoch, gradient in ((0, 0.8), (1, 0.2), (2, 0.2)):
        sampled = training / f"iter_{epoch:04d}" / "ff"
        sampled.mkdir(parents=True)
        (sampled / "real.table").write_text(f"sampled epoch {epoch}\n", encoding="utf-8")
        (sampled / "workflow_checkpoint.pkl").write_text("post-update state\n", encoding="utf-8")
        scalars.add_scalar("REM/grad_norm", gradient, epoch)
    baseline = tmp_path / "baseline"
    _run("select-rem", "--training-root", training, "--output", baseline)
    assert (baseline / "selection.txt").read_text(encoding="utf-8").startswith("epoch 1 ")
    assert (baseline / "real.table").read_text(encoding="utf-8") == "sampled epoch 1\n"
    assert not (baseline / "workflow_checkpoint.pkl").exists()

    latent = tmp_path / "latent"
    latent.mkdir()
    (latent / "vp.table").write_text("VP table\n", encoding="utf-8")
    (latent / "latent.settings").write_text("VP settings\n", encoding="utf-8")
    cdrem_system = tmp_path / "cdrem_system"
    _run(
        "init-cdrem", "--baseline", baseline, "--latent", latent,
        "--template", pipeline / "combined.settings.template",
        "--lammps-input", lammps / "in.cdrem.xz.lmp", lammps / "in.cdrem.zbx.lmp",
        "--output", cdrem_system,
    )
    for name in ("real.table", "vp.table", "latent.settings", "system.settings",
                 "in.cdrem.xz.lmp", "in.cdrem.zbx.lmp"):
        assert (cdrem_system / name).exists()
