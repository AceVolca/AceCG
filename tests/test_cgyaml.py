"""``acg-cgyaml`` against OpenMSCG's own ``cgyaml``, plus its own contracts.

The parity tests run both tools on the three OpenMSCG ``examples/CGYaml``
inputs — the real bead tables and index YAMLs, and a residue-complete slice of
each real structure (every protein residue the example maps, a few of each
lipid, trailing solvent) so OpenMSCG's per-site ``select_atoms`` loop finishes in
seconds. In these layouts each residue type is one contiguous block, so
AceCG's contiguity-based group discovery and ``cgyaml``'s residue-name rule
must agree, and the two mappings must compile to the same plan. They are
skipped where the third-party OpenMSCG tree is absent, like the bead-table
cross-reference in ``test_trajmap_builder.py``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import MDAnalysis as mda

from AceCG.topology.cgmap import CGMapSpec
from AceCG.topology.cgmap_builder import build_cgyaml_mapping, parse_bead_table, protein_sites
from AceCG.workflows.cgyaml import main

from repo_assets import OPENMSCG_SOURCE

CGYAML = OPENMSCG_SOURCE / "mscg/cli/cgyaml.py"
EXAMPLES = OPENMSCG_SOURCE / "examples/CGYaml"
AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HSD", "HSE", "HSP",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


# ─── real-example slices ──────────────────────────────────────────────


def slice_structure(source: Path, target: Path, keep: dict) -> None:
    """Copy the first ``keep[kind]`` residues of each kind, in file order.

    ``kind`` is the residue name, or ``"PROT"`` for any amino acid. Lines are
    copied verbatim, so both tools read exactly the coordinates of the example.
    """
    counts: dict = {}
    is_gro = source.suffix == ".gro"
    lines = source.read_text().splitlines()
    atoms = lines[2:-1] if is_gro else [l for l in lines if l.startswith(("ATOM", "HETATM"))]
    kept, last, take = [], None, False
    for line in atoms:
        if is_gro:
            key, resname = line[:10], line[5:10].strip()
        else:
            key, resname = line[17:27] + line[72:76], line[17:21].strip()
        if key != last:
            last = key
            kind = "PROT" if resname in AMINO_ACIDS else resname
            counts[kind] = counts.get(kind, 0) + 1
            take = counts[kind] <= keep.get(kind, 0)
        if take:
            kept.append(line)
    if is_gro:
        text = [lines[0], f"{len(kept):5d}", *kept, lines[-1]]
    else:
        text = [l for l in lines if l.startswith("CRYST1")] + kept + ["END"]
    target.write_text("\n".join(text) + "\n")


def run_both(tmp_path: Path, example: str, structure: str, keep: dict, extra=()) -> tuple:
    source = EXAMPLES / example
    work = tmp_path / example
    shutil.copytree(source, work, ignore=shutil.ignore_patterns("*.gro", "*.pdb", "README"))
    aa = "slice" + Path(structure).suffix
    slice_structure(source / structure, work / aa, keep)
    suffix = ".gro"
    subprocess.run(
        [sys.executable, str(CGYAML), "--dir", str(work), "--aa", aa,
         "--mapfile", "MappingFiles.yaml", "--yaml", "theirs.yaml", "--cg", "theirs" + suffix, *extra],
        check=True, capture_output=True, text=True,
    )
    assert main(["--dir", str(work), "--aa", aa, "--mapfile", "MappingFiles.yaml",
                 "--yaml", "ours.yaml", "--cg", "ours" + suffix, *extra]) == 0
    return work, aa, suffix


def assert_same_plan(work: Path, aa: str, suffix: str) -> None:
    theirs = yaml.safe_load((work / "theirs.yaml").read_text())
    ours = yaml.safe_load((work / "ours.yaml").read_text())
    # Site types: same names in the same order (they are the CG type ids), and
    # the same index template, mass x-weight and unit f-weight.
    assert list(ours["site-types"]) == list(theirs["site-types"])
    assert ours["site-types"] == theirs["site-types"]
    a, b = CGMapSpec.from_mapping(theirs), CGMapSpec.from_mapping(ours)
    for name in ("atom_indices", "csr_indptr", "csr_cols", "csr_wx", "csr_wf",
                 "site_type_ids", "site_mol_ids"):
        np.testing.assert_array_equal(getattr(b, name), getattr(a, name), err_msg=name)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        universe = mda.Universe(str(work / aa))
        cg_theirs = mda.Universe(str(work / ("theirs" + suffix)))
        cg_ours = mda.Universe(str(work / ("ours" + suffix)))
    assert list(cg_ours.atoms.names) == list(cg_theirs.atoms.names)
    assert list(cg_ours.atoms.resnames) == list(cg_theirs.atoms.resnames)
    # cgyaml averages a site's atoms as they lie; acg-cgyaml first makes a
    # site split by the boundary whole. Away from the boundary they agree to
    # the file's 0.01 Å precision.
    lengths = universe.dimensions[:3]
    positions = universe.atoms.positions.astype(np.float64)
    split = np.zeros(b.n_sites, dtype=bool)
    for site in range(b.n_sites):
        atoms = b.atom_indices[b.csr_cols[b.csr_indptr[site] : b.csr_indptr[site + 1]]]
        spread = positions[atoms] - positions[atoms[0]]
        split[site] = bool(np.any(np.abs(spread) > 0.5 * lengths))
    difference = np.abs(cg_ours.atoms.positions - cg_theirs.atoms.positions).max(axis=1)
    assert difference[~split].max() < 0.011
    assert np.all(difference[split] > 1.0)


needs_openmscg = pytest.mark.skipif(
    not (CGYAML.is_file() and EXAMPLES.is_dir()), reason="set OPENMSCG_SOURCE to an OpenMSCG checkout"
)


@needs_openmscg
@pytest.mark.scientific_regression
def test_three_component_membrane_matches_cgyaml(tmp_path):
    work, aa, suffix = run_both(
        tmp_path, "Example1_3-component_membrane", "Patrick_membrane.gro",
        {"CHL1": 6, "DPPC": 6, "DLIPC": 6, "TIP3": 3},
    )
    assert_same_plan(work, aa, suffix)


@needs_openmscg
@pytest.mark.scientific_regression
def test_homodimer_in_a_membrane_matches_cgyaml_with_loop_and_prefix(tmp_path):
    work, aa, suffix = run_both(
        tmp_path, "Example2_homodimer_membrane", "M_memb.pdb",
        {"PROT": 444, "CHL1": 4, "DPPC": 4, "DLIP": 4, "TIP3": 2},
        extra=("--loop", "222", "--prefix", "P"),
    )
    assert_same_plan(work, aa, suffix)
    ours = yaml.safe_load((work / "ours.yaml").read_text())
    protein = ours["system"][0]
    assert len(protein["sites"]) == 2 * 20 and protein["sites"][0][0] == "P0"


@needs_openmscg
@pytest.mark.scientific_regression
def test_protein_pentamer_matches_cgyaml_through_loop(tmp_path):
    """The README maps this with --smart; --loop gives the same chains exactly."""
    work, aa, suffix = run_both(
        tmp_path, "Example3_protein_pentamer", "Jiangbo_pen.pdb",
        {"PROT": 2 * 231, "SOD": 2},
        extra=("--loop", "231", "--prefix", "P"),
    )
    assert_same_plan(work, aa, suffix)


# ─── self-contained contracts ─────────────────────────────────────────


def small_system():
    """Two 2-residue protein chains, then three 3-atom lipids, in a 30 Å box."""
    resnames = ["ALA", "GLY", "ALA", "GLY", "LIP", "LIP", "LIP"]
    sizes = [4, 3, 4, 3, 3, 3, 3]
    universe = mda.Universe.empty(
        sum(sizes), n_residues=len(sizes),
        atom_resindex=np.repeat(np.arange(len(sizes)), sizes), trajectory=True,
    )
    universe.add_TopologyAttr("resname", resnames)
    universe.add_TopologyAttr("resid", list(range(1, len(sizes) + 1)))
    names = ["N", "CA", "C", "O", "N", "CA", "C"] * 2 + ["P", "C1", "C2"] * 3
    universe.add_TopologyAttr("name", names)
    universe.add_TopologyAttr("type", [name[0] for name in names])
    universe.add_TopologyAttr("mass", [{"N": 14.0, "C": 12.0, "O": 16.0, "P": 31.0}[n[0]] for n in names])
    rng = np.random.default_rng(24351)
    universe.atoms.positions = 10.0 + rng.random((sum(sizes), 3)) * 2.0
    universe.dimensions = [30.0, 30.0, 30.0, 90.0, 90.0, 90.0]
    return universe


def test_protein_table_by_residue_position_repeats_with_loop_and_prefix():
    universe = small_system()
    table = parse_bead_table("1\n[1]\n0\n[0]\n")
    sites = protein_sites(universe, table, prefix="P", loop=2)
    # Ordered by first residue within each repeat, every atom of each residue.
    assert sites == [("P0", [0, 1, 2, 3]), ("P1", [4, 5, 6]), ("P0", [7, 8, 9, 10]), ("P1", [11, 12, 13])]
    with pytest.raises(ValueError, match="positive divisor"):
        protein_sites(universe, table, loop=3)
    with pytest.raises(ValueError, match="residue position 1 but each repeat has 1"):
        protein_sites(universe, table, loop=1)


def test_cgyaml_mapping_orders_groups_and_sites_by_first_atom():
    universe = small_system()
    mapping = build_cgyaml_mapping(
        universe,
        {"LIP": parse_bead_table("T\n[1, 2]\nH\n[0]\n")},
        protein_table=parse_bead_table("A\n[0, 1]\n"),
        protein_loop=2,
    )
    assert [group["anchor"] for group in mapping["system"]] == [0, 14]
    assert mapping["system"][1] == {"anchor": 14, "repeat": 3, "offset": 3, "sites": [["H", 0], ["T", 1]]}
    spec = CGMapSpec.from_mapping(mapping, n_atoms=23)
    assert spec.n_sites == 2 + 6
    assert mapping["site-types"]["A"]["x-weight"] == [14.0, 12.0, 12.0, 16.0, 14.0, 12.0, 12.0]


def test_cli_writes_the_mapping_and_whole_cg_sites(tmp_path):
    universe = small_system()
    # The first lipid's two tail carbons straddle x = 0: 0.4 and 29.4 in a 30 Å box.
    universe.atoms[[15, 16]].positions = [[0.4, 11.0, 11.0], [29.4, 11.5, 11.0]]
    universe.atoms.write(str(tmp_path / "aa.pdb"))
    (tmp_path / "lip.txt").write_text("H\n[0]\nT\n[1, 2]\n")
    (tmp_path / "prot.txt").write_text("0\n[0, 1]\n")
    (tmp_path / "index.yaml").write_text("protein: prot.txt\nLIP: lip.txt\n")

    assert main(["--dir", str(tmp_path), "--aa", "aa.pdb", "--mapfile", "index.yaml",
                 "--cg", "cg.gro", "--loop", "2", "--prefix", "P", "-v"]) == 0
    mapping = yaml.safe_load((tmp_path / "mapping.yaml").read_text())
    assert list(mapping["site-types"]) == ["P0", "H", "T"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cg = mda.Universe(str(tmp_path / "cg.gro"))
    assert list(cg.atoms.names) == ["P0", "P0", "H", "T", "H", "T", "H", "T"]
    assert list(cg.residues.resnames) == ["PRO", "LIP", "LIP", "LIP"]
    # The straddling tail site is whole at x = -0.1 (GRO keeps 0.01 Å), not at
    # the 14.9 Å a plain average of the split atoms gives.
    assert cg.atoms[3].position == pytest.approx([-0.1, 11.25, 11.0], abs=0.011)


def test_smart_is_refused_with_the_alternative(capsys):
    with pytest.raises(SystemExit):
        main(["--aa", "x.pdb", "--mapfile", "m.yaml", "--smart"])
    assert "--loop N" in capsys.readouterr().err
