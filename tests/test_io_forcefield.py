"""Tests for AceCG.io.forcefield WriteLmpFF and ReadLmpFF (§15.4 item A3).

Scope: Tests focus on file-format mechanics (WriteLmpFF round-trip and
ReadLmpFF table parsing). ReadLmpFF with table style is tested with a
real BSpline fit.
"""

import pytest
import numpy as np
from pathlib import Path
from types import SimpleNamespace

import AceCG.io.forcefield as forcefield_io
from AceCG.fitters import BSplineConfig, BSplineTableFitter
from AceCG.io.forcefield import ReadLmpFF, ReadLmpFFBounds, ReadLmpFFMask, WriteLmpFF
from AceCG.io.tables import (
    integrate_force_to_potential,
    parse_lammps_table,
    read_lammps_table_section,
)
from AceCG.potentials.bspline import BSplinePotential
from AceCG.potentials.harmonic import HarmonicPotential
from AceCG.topology.forcefield import Forcefield
from AceCG.topology.types import InteractionKey

# Fitters self-register on import.  ReadLmpFF requires the desired fitter
# to be registered before it is called.  Import here to register bspline.
import AceCG.fitters.fit_bspline  # noqa: F401 (side-effect: registers "bspline")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_pair_table(path: Path, k: float = 10.0, r0: float = 3.0, n: int = 50) -> None:
    """Write a harmonic pair table file."""
    r = np.linspace(1.0, 5.0, n)
    V = 0.5 * k * (r - r0) ** 2
    F = -k * (r - r0)
    with open(path, "w") as f:
        f.write("# Synthetic harmonic pair table for testing\n")
        f.write("PAIR_AB\n")
        f.write(f"N {n} R {r[0]:.6f} {r[-1]:.6f}\n\n")
        for i, (ri, vi, fi) in enumerate(zip(r, V, F), start=1):
            f.write(f"{i:6d}  {ri:16.8f}  {vi:16.8e}  {fi:16.8e}\n")


def _write_settings_file(path: Path, table_file_name: str, table_name: str = "PAIR_AB") -> None:
    """Write a minimal LAMMPS-style settings file referencing a single table pair.

    For non-hybrid table pair_style, the pair_coeff format is:
      pair_coeff TYPE1 TYPE2 <table_file> <table_keyword>
    (no "table" keyword in the pair_coeff line itself).
    """
    with open(path, "w") as f:
        f.write("# Synthetic LAMMPS settings file\n")
        f.write(f"pair_coeff A B {table_file_name} {table_name}\n")


def _write_numeric_pair_settings_file(
    path: Path,
    table_file_name: str,
    typ1: str,
    typ2: str,
    table_name: str = "PAIR_AB",
) -> None:
    with open(path, "w") as f:
        f.write("# Synthetic LAMMPS settings file\n")
        f.write(f"pair_coeff {typ1} {typ2} {table_file_name} {table_name}\n")


def _make_maskable_forcefield() -> Forcefield:
    knots = BSplinePotential.clamped_uniform_knots(1.0, 5.0, n_coeff=8, degree=3)
    pair_pot = BSplinePotential(
        "A",
        "B",
        knots=knots,
        coefficients=np.zeros(8, dtype=float),
        degree=3,
        cutoff=5.0,
    )
    bond_pot = HarmonicPotential("1", "1", k=10.0, r0=2.0)
    return Forcefield(
        {
            InteractionKey.pair("A", "B"): [pair_pot],
            InteractionKey(style="bond", types=("1",)): [bond_pot],
        }
    )


def _make_alias_bonded_forcefield():
    bond_key = InteractionKey.bond("HG", "VP")
    angle_key = InteractionKey.angle("MG", "HG", "VP")
    return (
        Forcefield(
            {
                bond_key: [HarmonicPotential("HG", "VP", k=10.0, r0=2.0)],
                angle_key: [
                    HarmonicPotential(
                        "MG",
                        "VP",
                        k=20.0,
                        r0=120.0,
                        typ3="HG",
                        scale=(np.pi / 180.0) ** 2,
                    )
                ],
            }
        ),
        bond_key,
        angle_key,
    )


def _make_alias_bonded_topology(bond_key, angle_key):
    return SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={3: bond_key},
        angle_type_id_to_key={6: angle_key},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={bond_key: 3, angle_key: 6},
    )


def _materialize_mask_from_spec(spec, forcefield: Forcefield) -> np.ndarray:
    return forcefield.apply_mask_spec(spec)


def _materialize_bounds_from_spec(spec, forcefield: Forcefield):
    return forcefield.apply_bounds_spec(spec, clamp=False)


EMPTY_TOPOLOGY_ARRAYS = SimpleNamespace(
    atom_type_code_to_name={},
    bond_type_id_to_key={},
    angle_type_id_to_key={},
    dihedral_type_id_to_key={},
    key_to_bonded_type_id={},
)


def _write_settings_file_with_bonded(
    path: Path,
    table_file_name: str,
    table_name: str = "PAIR_AB",
) -> None:
    """Write a minimal settings file with pair, bond, and angle coefficients."""
    with open(path, "w") as f:
        f.write("# Synthetic LAMMPS settings file\n")
        f.write(f"pair_coeff A B {table_file_name} {table_name}\n")
        f.write("bond_coeff 1 harmonic 10.0 2.0\n")
        f.write("angle_coeff 2 harmonic 20.0 120.0\n")


def _write_bond_table(path: Path, k: float = 10.0, r0: float = 2.0, n: int = 80) -> None:
    r = np.linspace(1.0, 3.0, n)
    V = 0.5 * k * (r - r0) ** 2
    F = -k * (r - r0)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Synthetic bond table for testing\n")
        f.write("BOND_AB\n")
        f.write(f"N {n} EQ {r0:.6f}\n\n")
        for i, (ri, vi, fi) in enumerate(zip(r, V, F), start=1):
            f.write(f"{i:6d}  {ri:16.8f}  {vi:16.8e}  {fi:16.8e}\n")


def _write_bond_settings_file(path: Path, table_file_name: str, table_name: str = "BOND_AB") -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Synthetic bonded settings file\n")
        f.write(f"bond_coeff 1 table {table_file_name} {table_name}\n")


# ---------------------------------------------------------------------------
# WriteLmpFF tests
# ---------------------------------------------------------------------------

@pytest.fixture
def ff_setup(tmp_path):
    """Set up settings file, table file, and HarmonicPotential."""
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0)
    _write_settings_file(settings_file, "AB_pair.table", "PAIR_AB")

    pot = HarmonicPotential("A", "B", k=10.0, r0=3.0)
    return {
        "tmp_path": tmp_path,
        "table_file": table_file,
        "settings_file": settings_file,
        "pot": pot,
    }


def test_writelmpff_creates_output(ff_setup):
    new_settings = ff_setup["tmp_path"] / "settings_new.lmp"
    WriteLmpFF(
        str(ff_setup["settings_file"]),
        str(new_settings),
        {InteractionKey.pair("A", "B"): [ff_setup["pot"]]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )
    assert new_settings.exists()


def test_writelmpff_output_has_pair_coeff(ff_setup):
    new_settings = ff_setup["tmp_path"] / "settings_new.lmp"
    WriteLmpFF(
        str(ff_setup["settings_file"]),
        str(new_settings),
        {InteractionKey.pair("A", "B"): [ff_setup["pot"]]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )
    content = new_settings.read_text()
    assert "pair_coeff" in content
    assert "A" in content
    assert "B" in content


def test_writelmpff_updates_table_file(ff_setup):
    """After WriteLmpFF, the table file should contain potential values matching the potential."""
    k, r0 = 10.0, 3.0
    pot = ff_setup["pot"]
    WriteLmpFF(
        str(ff_setup["settings_file"]),
        str(ff_setup["tmp_path"] / "settings_new.lmp"),
        {InteractionKey.pair("A", "B"): [pot]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )
    # Re-parse the (updated) table file
    r, V, F = parse_lammps_table(str(ff_setup["table_file"]))
    V_expected = pot.value(r)
    F_expected = pot.force(r)
    assert np.allclose(V, V_expected, atol=1e-6)
    assert np.allclose(F, F_expected, atol=1e-6)


def test_writelmpff_r_grid_preserved(ff_setup):
    """WriteLmpFF should preserve the r-grid from the original table."""
    r_orig, _, _ = parse_lammps_table(str(ff_setup["table_file"]))
    WriteLmpFF(
        str(ff_setup["settings_file"]),
        str(ff_setup["tmp_path"] / "settings_new.lmp"),
        {InteractionKey.pair("A", "B"): [ff_setup["pot"]]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )
    r_new, _, _ = parse_lammps_table(str(ff_setup["table_file"]))
    assert np.allclose(r_orig, r_new, atol=1e-8)


def test_writelmpff_updates_one_section_and_caps_it_in_one_pass(tmp_path):
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    table_path = source_dir / "shared.table"
    table_path.write_text(
        "# ACECG-TABLE owner=sibling\n"
        "SIBLING\nN 2 R 1.0 2.0\n1 1.0 7.0 8.0\n2 2.0 9.0 10.0\n"
        "# ACECG-TABLE owner=target\n"
        "TARGET\nN 3 R 1.0 3.0\n1 1.0 0.0 0.0\n"
        "2 2.0 0.0 0.0\n3 3.0 0.0 0.0\n",
        encoding="utf-8",
    )
    settings = source_dir / "settings.lmp"
    settings.write_text(
        "pair_coeff A B shared.table TARGET\n",
        encoding="utf-8",
    )
    potential = HarmonicPotential("A", "B", k=20.0, r0=2.0)
    potential._acecg_max_force = 5.0

    WriteLmpFF(
        str(settings),
        str(output_dir / "settings.lmp"),
        {InteractionKey.pair("A", "B"): [potential]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    output_table = output_dir / "shared.table"
    sibling = read_lammps_table_section(output_table, table_name="SIBLING")
    target = read_lammps_table_section(output_table, table_name="TARGET")
    expected_force = np.clip(potential.force(target.x), -5.0, 5.0)
    np.testing.assert_array_equal(sibling.x, [1.0, 2.0])
    np.testing.assert_array_equal(sibling.potential, [7.0, 9.0])
    np.testing.assert_array_equal(sibling.force, [8.0, 10.0])
    assert sibling.metadata == {"owner": "sibling"}
    assert target.metadata == {"owner": "target"}
    np.testing.assert_allclose(target.force, expected_force)
    np.testing.assert_allclose(
        target.potential,
        integrate_force_to_potential(target.x, expected_force),
    )
    text = output_table.read_text(encoding="utf-8")
    assert text.index("SIBLING") < text.index("TARGET")


def test_writelmpff_updates_two_keywords_in_one_table(tmp_path):
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    shared_table = source_dir / "shared.table"
    shared_table.write_text(
        "FIRST\nN 2 R 1.0 2.0\n1 1.0 0.0 0.0\n2 2.0 0.0 0.0\n"
        "SECOND\nN 2 R 1.0 2.0\n1 1.0 0.0 0.0\n2 2.0 0.0 0.0\n",
        encoding="utf-8",
    )
    settings = source_dir / "settings.lmp"
    settings.write_text(
        "pair_coeff A B shared.table FIRST\n"
        "pair_coeff A C shared.table SECOND\n",
        encoding="utf-8",
    )
    first_potential = HarmonicPotential("A", "B", k=8.0, r0=1.5)
    second_potential = HarmonicPotential("A", "C", k=12.0, r0=1.25)

    WriteLmpFF(
        str(settings),
        str(output_dir / "settings.lmp"),
        {
            InteractionKey.pair("A", "B"): [first_potential],
            InteractionKey.pair("A", "C"): [second_potential],
        },
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    output_table = output_dir / "shared.table"
    first = read_lammps_table_section(output_table, table_name="FIRST")
    second = read_lammps_table_section(output_table, table_name="SECOND")
    np.testing.assert_allclose(first.potential, first_potential.value(first.x))
    np.testing.assert_allclose(first.force, first_potential.force(first.x))
    np.testing.assert_allclose(second.potential, second_potential.value(second.x))
    np.testing.assert_allclose(second.force, second_potential.force(second.x))
    text = output_table.read_text(encoding="utf-8")
    assert text.index("FIRST") < text.index("SECOND")


def test_writelmpff_stages_every_file_before_publishing(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    _write_pair_table(source_dir / "a.table", k=8.0, r0=2.0)
    _write_pair_table(source_dir / "b.table", k=9.0, r0=3.0)
    settings = source_dir / "settings.lmp"
    settings.write_text(
        "pair_coeff A B a.table PAIR_AB\n"
        "pair_coeff A C b.table PAIR_AB\n",
        encoding="utf-8",
    )
    output_settings = output_dir / "settings.lmp"
    output_settings.write_text("old settings\n", encoding="utf-8")
    (output_dir / "a.table").write_text("old a\n", encoding="utf-8")
    (output_dir / "b.table").write_text("old b\n", encoding="utf-8")
    original_serializer = forcefield_io._write_lammps_table_sections
    calls = 0

    def fail_second_stage(path, sections, *, comment=None):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("stage failure")
        return original_serializer(path, sections, comment=comment)

    monkeypatch.setattr(
        forcefield_io,
        "_write_lammps_table_sections",
        fail_second_stage,
    )
    forcefield = {
        InteractionKey.pair("A", "B"): [
            HarmonicPotential("A", "B", k=10.0, r0=2.5)
        ],
        InteractionKey.pair("A", "C"): [
            HarmonicPotential("A", "C", k=11.0, r0=3.5)
        ],
    }

    with pytest.raises(RuntimeError, match="stage failure"):
        WriteLmpFF(
            str(settings),
            str(output_settings),
            forcefield,
            "table",
            topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
        )

    assert output_settings.read_text(encoding="utf-8") == "old settings\n"
    assert (output_dir / "a.table").read_text(encoding="utf-8") == "old a\n"
    assert (output_dir / "b.table").read_text(encoding="utf-8") == "old b\n"
    assert not list(output_dir.glob(".*.acecg-stage"))


def test_writelmpff_publishes_settings_last(ff_setup, monkeypatch):
    output_dir = ff_setup["tmp_path"] / "published"
    output_settings = output_dir / "settings_new.lmp"
    replaced = []
    original_replace = forcefield_io.os.replace

    def record_replace(source, destination):
        replaced.append(Path(destination))
        return original_replace(source, destination)

    monkeypatch.setattr(forcefield_io.os, "replace", record_replace)
    WriteLmpFF(
        str(ff_setup["settings_file"]),
        str(output_settings),
        {InteractionKey.pair("A", "B"): [ff_setup["pot"]]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    assert replaced[-1] == output_settings.resolve()
    assert all(path != output_settings.resolve() for path in replaced[:-1])


# ---------------------------------------------------------------------------
# ReadLmpFF tests — table style with BSpline fitter
# ---------------------------------------------------------------------------

@pytest.fixture
def ff_readlmpff_setup(tmp_path):
    """Set up a settings file and table for ReadLmpFF."""
    k, r0, n = 10.0, 3.0, 100
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings.lmp"
    _write_pair_table(table_file, k=k, r0=r0, n=n)
    _write_settings_file(settings_file, "AB_pair.table", "PAIR_AB")
    return {"settings_file": settings_file}


def test_readlmpff_returns_canonical_pair_forcefield(ff_readlmpff_setup):
    result = ReadLmpFF(
        str(ff_readlmpff_setup["settings_file"]),
        "table",
        table_fit="bspline",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    assert isinstance(result, Forcefield)
    assert len(result) >= 1
    assert InteractionKey.pair("A", "B") in result
    for key, pots in result.items():
        assert isinstance(key, InteractionKey), f"Expected InteractionKey, got {type(key)}"
        assert key.style == "pair"
        assert isinstance(key.types, tuple)
        assert all(isinstance(type_name, str) for type_name in key.types)
        for pot in (pots if isinstance(pots, list) else [pots]):
            assert pot.n_params() > 0


def test_readlmpff_reads_bonded_terms_into_single_forcefield(tmp_path):
    """ReadLmpFF must return bonded terms in the canonical unified container."""
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_bonded.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=80)
    _write_settings_file_with_bonded(settings_file, "AB_pair.table", "PAIR_AB")

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    assert isinstance(result, Forcefield)
    assert InteractionKey.pair("A", "B") in result
    assert InteractionKey(style="bond", types=("1",)) in result
    assert InteractionKey(style="angle", types=("2",)) in result


def test_readlmpff_translates_bonded_type_ids_via_topology_arrays(tmp_path):
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_bonded.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=80)
    _write_settings_file_with_bonded(settings_file, "AB_pair.table", "PAIR_AB")

    topology_arrays = SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={0: InteractionKey.bond("A", "B")},
        angle_type_id_to_key={1: InteractionKey.angle("A", "A", "B")},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={
            InteractionKey.bond("A", "B"): 0,
            InteractionKey.angle("A", "A", "B"): 1,
        },
    )

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        topology_arrays=topology_arrays,
    )

    assert InteractionKey.bond("A", "B") in result
    assert InteractionKey.angle("A", "A", "B") in result


@pytest.mark.parametrize(
    "bonded, writer, table_name",
    [
        (False, _write_pair_table, "PAIR_AB"),
        (True, _write_bond_table, "BOND_AB"),
    ],
)
def test_bspline_table_fitter_config_propagates_bonded_flag(tmp_path, bonded, writer, table_name):
    table_file = tmp_path / ("pair.table" if not bonded else "bond.table")
    writer(table_file)
    fitter = BSplineTableFitter(BSplineConfig(n_coeffs=8, degree=3, bonded=bonded))
    pot = fitter.fit(str(table_file), typ1="A", typ2="B")
    assert isinstance(pot, BSplinePotential)
    assert pot.bonded is bonded


def test_readlmpff_bspline_bond_table_uses_minimum_gauge(tmp_path):
    table_file = tmp_path / "AB_bond.table"
    settings_file = tmp_path / "settings_bond_table.lmp"
    _write_bond_table(table_file, k=10.0, r0=2.0, n=120)
    _write_bond_settings_file(settings_file, "AB_bond.table", "BOND_AB")

    topology_arrays = SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={0: InteractionKey.bond("A", "B")},
        angle_type_id_to_key={},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={InteractionKey.bond("A", "B"): 0},
    )

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        topology_arrays=topology_arrays,
    )

    pot = result[InteractionKey.bond("A", "B")][0]
    assert isinstance(pot, BSplinePotential)
    assert pot.bonded is True


def test_readlmpff_bspline_bond_table_ignores_cutoff_anchor(tmp_path):
    table_file = tmp_path / "AB_bond.table"
    settings_file = tmp_path / "settings_bond_table.lmp"
    output_settings = tmp_path / "roundtrip" / "settings_bond_table.lmp"
    _write_bond_table(table_file, k=10.0, r0=2.0, n=120)
    _write_bond_settings_file(settings_file, "AB_bond.table", "BOND_AB")

    topology_arrays = SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={0: InteractionKey.bond("A", "B")},
        angle_type_id_to_key={},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={InteractionKey.bond("A", "B"): 0},
    )

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        table_fit_overrides={"n_coeffs": 8, "anchor_to_cutoff": True},
        topology_arrays=topology_arrays,
    )
    WriteLmpFF(
        str(settings_file),
        str(output_settings),
        result,
        "table",
        topology_arrays=topology_arrays,
    )

    _, _, force = parse_lammps_table(str(output_settings.parent / "AB_bond.table"))
    assert force[-1] < -8.0


def test_readlmpff_table_fit_overrides_set_basis_size_per_interaction_style(tmp_path):
    """Common fitter options apply to every style; nested ones only to theirs."""
    _write_pair_table(tmp_path / "AB_pair.table", k=10.0, r0=3.0, n=100)
    _write_bond_table(tmp_path / "AB_bond.table", k=10.0, r0=2.0, n=120)
    settings_file = tmp_path / "settings.lmp"
    settings_file.write_text(
        "pair_coeff A B AB_pair.table PAIR_AB\n"
        "bond_coeff 1 table AB_bond.table BOND_AB\n",
        encoding="utf-8",
    )
    topology_arrays = SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={0: InteractionKey.bond("A", "B")},
        angle_type_id_to_key={},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={InteractionKey.bond("A", "B"): 0},
    )

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        table_fit_overrides={
            "degree": 3,
            "pair": {"n_coeffs": 14},
            "bond": {"n_coeffs": 9},
        },
        topology_arrays=topology_arrays,
    )

    pair = result[InteractionKey.pair("A", "B")][0]
    bond = result[InteractionKey.bond("A", "B")][0]
    assert isinstance(pair, BSplinePotential) and isinstance(bond, BSplinePotential)
    assert (pair.degree, pair.n_params()) == (3, 14)
    assert (bond.degree, bond.n_params()) == (3, 9)


def test_readlmpff_translates_numeric_pair_codes_with_gaps(tmp_path):
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_numeric_pair.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=80)
    _write_numeric_pair_settings_file(settings_file, "AB_pair.table", "2", "4", "PAIR_AB")

    topology_arrays = SimpleNamespace(
        atom_type_code_to_name={2: "2", 4: "4"},
        bond_type_id_to_key={},
        angle_type_id_to_key={},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={},
    )

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        topology_arrays=topology_arrays,
    )

    assert InteractionKey.pair("2", "4") in result


def test_readlmpff_ignores_non_command_pair_coeff_substrings(tmp_path):
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_substring.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=80)
    settings_file.write_text(
        "# pair_coeff A B AB_pair.table PAIR_AB\n"
        "not_pair_coeff A B AB_pair.table PAIR_AB\n",
        encoding="utf-8",
    )

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    assert len(result) == 0


def test_readlmpff_reads_coefficients_from_included_lammps_file(tmp_path):
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_include.lmp"
    coeff_file = tmp_path / "coeffs.in"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=80)
    coeff_file.write_text(
        "pair_coeff A B & # split command\n"
        "  AB_pair.table PAIR_AB # trailing comment\n",
        encoding="utf-8",
    )
    settings_file.write_text("include coeffs.in\n", encoding="utf-8")

    result = ReadLmpFF(
        str(settings_file),
        "table",
        table_fit="bspline",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    assert InteractionKey.pair("A", "B") in result


# ---------------------------------------------------------------------------
# WriteLmpFF — InteractionKey-keyed container
# ---------------------------------------------------------------------------

def test_writelmpff_with_interactionkey_keyed_container(ff_setup):
    """WriteLmpFF must update tables when given an InteractionKey-keyed dict."""
    from AceCG.topology.types import InteractionKey

    ik = InteractionKey.pair("A", "B")
    pot = ff_setup["pot"]
    new_settings = ff_setup["tmp_path"] / "settings_ik.lmp"
    WriteLmpFF(
        str(ff_setup["settings_file"]),
        str(new_settings),
        {ik: [pot]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )
    assert new_settings.exists()
    # Verify table was updated with correct values
    r, V, F = parse_lammps_table(str(ff_setup["table_file"]))
    assert np.allclose(V, pot.value(r), atol=1e-6)
    assert np.allclose(F, pot.force(r), atol=1e-6)


def test_writelmpff_ignores_non_command_pair_coeff_substrings(tmp_path):
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_substring.lmp"
    output_file = tmp_path / "settings_substring_new.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=50)
    r_before, V_before, F_before = parse_lammps_table(table_file)
    settings_file.write_text(
        "not_pair_coeff A B AB_pair.table PAIR_AB\n",
        encoding="utf-8",
    )
    pot = HarmonicPotential("A", "B", k=18.0, r0=3.4)

    WriteLmpFF(
        str(settings_file),
        str(output_file),
        {InteractionKey.pair("A", "B"): [pot]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    r_after, V_after, F_after = parse_lammps_table(table_file)
    assert output_file.read_text(encoding="utf-8") == settings_file.read_text(encoding="utf-8")
    assert np.allclose(r_after, r_before)
    assert np.allclose(V_after, V_before)
    assert np.allclose(F_after, F_before)


def test_writelmpff_updates_harmonic_bond_coeff_from_unified_forcefield(tmp_path):
    """WriteLmpFF must update bonded coefficients from the same forcefield dict."""
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_bonded.lmp"
    output_file = tmp_path / "settings_bonded_new.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=50)
    _write_settings_file_with_bonded(settings_file, "AB_pair.table", "PAIR_AB")

    pair_pot = HarmonicPotential("A", "B", k=10.0, r0=3.0)
    bond_pot = HarmonicPotential("1", "1", k=15.0, r0=2.5)

    WriteLmpFF(
        str(settings_file),
        str(output_file),
        {
            InteractionKey.pair("A", "B"): [pair_pot],
            InteractionKey(style="bond", types=("1",)): [bond_pot],
        },
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    content = output_file.read_text()
    bond_line = next(line for line in content.splitlines() if line.startswith("bond_coeff"))
    assert "15" in bond_line
    assert "2.5" in bond_line


def test_writelmpff_translates_canonical_keys_via_topology_arrays(tmp_path):
    """WriteLmpFF must translate canonical keys via topology_arrays type-id maps."""
    table_file = tmp_path / "AB_pair.table"
    settings_file = tmp_path / "settings_bonded.lmp"
    output_file = tmp_path / "settings_bonded_new.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=50)
    _write_settings_file_with_bonded(settings_file, "AB_pair.table", "PAIR_AB")

    pair_pot = HarmonicPotential("A", "B", k=10.0, r0=3.0)
    bond_pot = HarmonicPotential("A", "B", k=15.0, r0=2.5)
    angle_pot = HarmonicPotential("A", "A", k=30.0, r0=135.0, scale=(np.pi / 180.0) ** 2)
    topology_arrays = SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={0: InteractionKey.bond("A", "B")},
        angle_type_id_to_key={1: InteractionKey.angle("A", "A", "B")},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={
            InteractionKey.bond("A", "B"): 0,
            InteractionKey.angle("A", "A", "B"): 1,
        },
    )

    WriteLmpFF(
        str(settings_file),
        str(output_file),
        {
            InteractionKey.pair("A", "B"): [pair_pot],
            InteractionKey.bond("A", "B"): [bond_pot],
            InteractionKey.angle("A", "A", "B"): [angle_pot],
        },
        "table",
        topology_arrays=topology_arrays,
    )

    content = output_file.read_text().splitlines()
    bond_line = next(line for line in content if line.startswith("bond_coeff"))
    angle_line = next(line for line in content if line.startswith("angle_coeff"))
    assert "15" in bond_line
    assert "2.5" in bond_line
    assert "30" in angle_line
    assert "135" in angle_line


def test_readlmpffmask_parses_table_ranges_and_parametric_bools(tmp_path):
    mask_file = tmp_path / "mask.settings"
    mask_file.write_text(
        "\n".join(
            [
                "pair_coeff A B table mask 0:2,-1:",
                "bond_coeff 1 harmonic yes no",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    forcefield = _make_maskable_forcefield()
    topology = SimpleNamespace(
        atom_type_code_to_name={},
        bond_type_id_to_key={0: InteractionKey(style="bond", types=("1",))},
        angle_type_id_to_key={},
        dihedral_type_id_to_key={},
        key_to_bonded_type_id={},
    )
    spec = ReadLmpFFMask(str(mask_file), "table", topology_arrays=topology)
    mask = _materialize_mask_from_spec(spec, forcefield)

    assert mask.shape == (10,)
    assert mask.tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        False,
    ]

    assert spec.entries == (
        (InteractionKey.pair("A", "B"), "table", ("mask", "0:2,-1:")),
        (InteractionKey(style="bond", types=("1",)), "harmonic", ("yes", "no")),
    )


def test_readlmpffmask_defaults_to_all_active_for_plain_settings_file(tmp_path):
    table_dir = tmp_path / "tables"
    table_dir.mkdir()
    table_file = table_dir / "AB_pair.table"
    settings_file = tmp_path / "settings.lmp"
    _write_pair_table(table_file, k=10.0, r0=3.0, n=50)
    _write_settings_file(settings_file, "tables/AB_pair.table", "PAIR_AB")

    forcefield = _make_maskable_forcefield()
    spec = ReadLmpFFMask(str(settings_file), "table", topology_arrays=EMPTY_TOPOLOGY_ARRAYS)
    mask = _materialize_mask_from_spec(spec, forcefield)

    assert np.all(mask)


def test_readlmpffmask_raises_for_unknown_interaction(tmp_path):
    mask_file = tmp_path / "mask.settings"
    mask_file.write_text("bond_coeff 99 harmonic yes no\n", encoding="utf-8")

    with pytest.raises(KeyError):
        ReadLmpFFMask(str(mask_file), "table", topology_arrays=EMPTY_TOPOLOGY_ARRAYS)


def test_readlmpffmask_resolves_bonded_type_ids_via_topology_arrays(tmp_path):
    mask_file = tmp_path / "mask.settings"
    mask_file.write_text(
        "bond_coeff 4 harmonic no no\n"
        "angle_coeff 7 harmonic yes no\n",
        encoding="utf-8",
    )
    forcefield, bond_key, angle_key = _make_alias_bonded_forcefield()
    topology = _make_alias_bonded_topology(bond_key, angle_key)

    spec = ReadLmpFFMask(str(mask_file), "table", topology_arrays=topology)
    mask = _materialize_mask_from_spec(spec, forcefield)

    assert spec.entries == (
        (bond_key, "harmonic", ("no", "no")),
        (angle_key, "harmonic", ("yes", "no")),
    )
    assert mask.tolist() == [False, False, True, False]


def test_readlmpffbounds_resolves_bonded_type_ids_via_topology_arrays(tmp_path):
    bounds_file = tmp_path / "bounds.settings"
    bounds_file.write_text(
        "bond_coeff 4 harmonic lb 1.0 none ub 30.0 3.0\n"
        "angle_coeff 7 harmonic lb 0.0 90.0 ub 60.0 150.0\n",
        encoding="utf-8",
    )
    forcefield, bond_key, angle_key = _make_alias_bonded_forcefield()
    topology = _make_alias_bonded_topology(bond_key, angle_key)

    spec = ReadLmpFFBounds(str(bounds_file), "table", topology_arrays=topology)
    lb, ub = _materialize_bounds_from_spec(spec, forcefield)

    assert np.isneginf(lb[1])
    np.testing.assert_allclose(lb[[0, 2, 3]], [1.0, 0.0, 90.0])
    np.testing.assert_allclose(ub, [30.0, 3.0, 60.0, 150.0])


def test_writelmpff_writes_updated_tables_under_new_output_tree(tmp_path):
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    table_relpath = "tables/AB_pair.table"
    source_table = source_dir / table_relpath
    source_table.parent.mkdir(parents=True)
    settings_file = source_dir / "settings.lmp"

    _write_pair_table(source_table, k=10.0, r0=3.0, n=50)
    r_before, V_before, F_before = parse_lammps_table(source_table)
    _write_settings_file(settings_file, table_relpath, "PAIR_AB")

    pot = HarmonicPotential("A", "B", k=12.0, r0=3.2)
    output_settings = output_dir / "settings_new.lmp"
    WriteLmpFF(
        str(settings_file),
        str(output_settings),
        {InteractionKey.pair("A", "B"): [pot]},
        "table",
        topology_arrays=EMPTY_TOPOLOGY_ARRAYS,
    )

    output_table = output_dir / table_relpath
    assert output_settings.exists()
    assert output_table.exists()

    r_out, V_out, F_out = parse_lammps_table(output_table)
    assert np.allclose(V_out, pot.value(r_out), atol=1e-6)
    assert np.allclose(F_out, pot.force(r_out), atol=1e-6)

    r_after, V_after, F_after = parse_lammps_table(source_table)
    assert np.allclose(r_after, r_before, atol=1e-8)
    assert np.allclose(V_after, V_before, atol=1e-8)
    assert np.allclose(F_after, F_before, atol=1e-8)
