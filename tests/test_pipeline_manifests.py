from __future__ import annotations

import os
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
import yaml

from AceCG.configs.henm_config import parse_henm_file
from AceCG.configs.mapping_config import parse_mapping_file
from AceCG.configs.trajmap_config import parse_trajmap_file

from repo_assets import needs_pipeline_data

pytestmark = needs_pipeline_data

ROOT = Path(__file__).resolve().parents[1]
MT = ROOT / "configs" / "pipelines" / "mt_14pf_dimer"


def test_catalog_and_pipeline_manifests_resolve_stable_files():
    catalog = yaml.safe_load((ROOT / "data" / "catalog.yaml").read_text(encoding="utf-8"))
    assert set(catalog["systems"]) == {"mt_14pf_aa", "water_1site", "dppc_10site"}
    for entry in catalog["systems"].values():
        manifest = ROOT / entry["manifest"]
        pipeline = ROOT / entry["pipeline"]
        assert manifest.is_file()
        assert pipeline.is_file()
        payload = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
        stage_ids = [stage["id"] for stage in payload["stages"]]
        assert len(stage_ids) == len(set(stage_ids))
        assert stage_ids[0] == "validate_sources"


def test_mt_pipeline_configs_pin_scientific_contracts():
    for subunit, monomers in (("beta", ("gdp_g01", "gdp_m01")), ("alpha", ("gdp_g02", "gdp_m02"))):
        ed = parse_mapping_file(MT / f"ed_{subunit}.acg")
        kmc = parse_mapping_file(MT / f"kmc_{subunit}.acg")
        for config in (ed, kmc):
            assert [Path(path).stem for path in config.input.trajectory_files] == list(monomers)
            assert all("monomer_aligned" in path for path in config.input.trajectory_files)
            assert config.input.selection == "protein and name CA"
            assert config.solver.n_sites == 20
        assert ed.solver.method == "contiguous"
        assert kmc.solver.method == "unrestricted"
        assert len(kmc.solver.unrestricted.seeds) == 32
        assert kmc.solver.unrestricted.retain_top == 5
        assert kmc.solver.unrestricted.retain_relative_objective == 0.01
    for solver in ("ed", "kmc"):
        trajmap = parse_trajmap_file(MT / f"trajmap_{solver}.acg")
        assert [Path(path).name for path in trajmap.aa.trajectory_files] == [
            "GDP_1dimer_md_avgfit_traj.xtc"
        ]
        # The fitted trajectory is already whole and its box is stale.
        assert trajmap.run.unwrap == "none"
        assert Path(trajmap.mapping.map_file).parts[-3:] == (solver, "dimer", "mapping.yaml")
        henm = parse_henm_file(MT / f"henm_{solver}.acg")
        assert henm.input.trajectory_files == (
            str(Path(trajmap.run.output_dir) / trajmap.run.trajectory_name),
        )
        assert henm.input.cutoffs == (25.0, 30.0, 35.0, 40.0, 45.0, 50.0)
        assert henm.input.temperature == 310.0


def test_mt_dimer_atom_offsets_match_the_dimer_topology():
    pipeline = yaml.safe_load((MT / "pipeline.yaml").read_text(encoding="utf-8"))
    dimer = mda.Universe(
        str(ROOT / "data" / "mt_14pf_aa" / "trajectories" / "dimer" / "GDP_1dimer_md_avgfit_topo.pdb")
    )
    protein = dimer.select_atoms("protein")
    starts = [0, *(int(i) + 1 for i in np.flatnonzero(np.diff(protein.indices) > 1))]
    offsets = [int(protein.indices[i]) for i in starts]
    assert offsets == [
        pipeline["subunits"][name]["dimer_atom_offset"] for name in ("beta", "alpha")
    ]
    stage = next(stage for stage in pipeline["stages"] if stage["id"] == "dimer_mapping")
    assert f"alpha/mapping.yaml'), {pipeline['subunits']['alpha']['dimer_atom_offset']})" in stage["command"]


# The large trajectories are relative links into RCC project storage.
RCC_PROJECT_STORAGE = Path("/project2/gavoth")


def _large_data_links() -> list[Path]:
    return [
        *(ROOT / "data" / "mt_14pf_aa" / "trajectories" / "monomer_raw").glob("*.xtc"),
        *(ROOT / "data" / "mt_14pf_aa" / "trajectories" / "monomer_aligned").glob("*.xtc"),
        ROOT / "data" / "water_1site" / "trajectories" / "reference.lammpstrj",
        ROOT / "data" / "dppc_10site" / "aa" / "NVT.tpr",
        ROOT / "data" / "dppc_10site" / "aa" / "NVT.trr",
    ]


def test_large_data_links_are_relative_and_lesson04_is_absent():
    links = _large_data_links()
    assert len(links) == 11
    for path in links:
        assert path.is_symlink()
        assert not os.path.isabs(os.readlink(path))
    assert not (ROOT / "tests" / "test_data" / "openmscg" / "tutorials" / "lesson-04").exists()


@pytest.mark.skipif(
    not RCC_PROJECT_STORAGE.is_dir(), reason="RCC project storage is not mounted"
)
def test_large_data_links_resolve_on_rcc():
    for path in _large_data_links():
        assert path.exists(), path
