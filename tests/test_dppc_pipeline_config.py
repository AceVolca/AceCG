from pathlib import Path

from AceCG.configs.parser import parse_acg_file
from AceCG.configs.trajmap_config import parse_trajmap_file
from AceCG.configs.vp_growth_config import parse_vp_growth_file
from AceCG.io.tables import interaction_table_stem
from AceCG.topology.cgmap import load_cgmap_spec

from repo_assets import needs_pipeline_data

pytestmark = needs_pipeline_data

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "configs" / "pipelines" / "dppc_10site"


def test_dppc_mapping_and_fm_inventory_is_exact():
    spec = load_cgmap_spec(ROOT / "data" / "dppc_10site" / "mapping" / "dppc_10site.yaml")
    assert spec.n_sites == 46080
    assert spec.n_mol == 4608
    assert spec.n_types == 7
    assert spec.type_names == ("NC3", "PO4", "GL1", "GL2", "C1", "C2", "C3")
    assert len(spec.bond_type_keys or ()) == 7
    assert len(spec.angle_type_keys or ()) == 7
    assert len(spec.dihedral_type_keys or ()) == 4

    config = parse_acg_file(PIPELINE / "fm.acg")
    groups = config.training.fm_specs
    assert (
        len(groups.pair_specs),
        len(groups.bond_specs),
        len(groups.angle_specs),
        len(groups.dihedral_specs),
    ) == (28, 7, 7, 4)
    assert sum(item.model_size for item in groups.flattened()) == 1068

    settings = (PIPELINE / "real.settings.template").read_text(encoding="utf-8")
    for item in groups.flattened():
        stem = interaction_table_stem(item.style, item.types)
        assert f"{stem}.table" in settings
        assert stem in settings


def test_dppc_trajmap_and_vp_contracts_parse():
    trajmap = parse_trajmap_file(PIPELINE / "trajmap_forcemap.acg")
    assert trajmap.aa.n_frames == 2001
    assert trajmap.aa.include_forces is True
    assert trajmap.force_mapping.method == "optimal_linear"
    assert trajmap.force_mapping.scope == "per_template"
    assert trajmap.force_mapping.backend == "compare"
    assert trajmap.force_mapping.constraints == "h-bonds"

    growth = parse_vp_growth_file(PIPELINE / "vp_growth.acg")
    assert growth.vp.vp_names == ("VP",)
    assert growth.vp.bonds[0].pot_style == "asymmetric_harmonic"
    assert growth.vp.bonds[0].pot_kwargs["k_inner"] == 5.0
    assert growth.vp.bonds[0].pot_kwargs["k_outer"] == 2.0
    assert growth.vp.default_pair is not None
    assert growth.vp.default_pair.pot_style == "quadratic_repulsion"
    assert growth.vp.default_pair.pot_kwargs["A"] == 2.0
    assert growth.vp.default_pair.pot_kwargs["cutoff"] == 4.0
    assert growth.vp.dihedrals[0].pot_style == "table/cut"
    assert growth.vp.dihedrals[0].pot_kwargs["theta_on"] == 170.0
    assert growth.vp.dihedrals[0].pot_kwargs["theta_off"] == 180.0
    assert growth.vp.clash_min_distance == 1.0
    assert growth.vp.clash_max_passes == 12

