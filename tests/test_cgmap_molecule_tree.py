"""Pin the molecule bond trees behind ``unwrap="molecule"``.

:meth:`CGMapSpec.with_aa_bonds` turns AA bonds into one spanning tree per
molecule over the compact buffer, plus depth-first intervals the kernel shifts
subtrees with. What has to hold: the intervals are exactly the subtrees, a tree
never leaves its molecule, every tree edge is short on a real structure, and a
molecule its bonds do not hold together is refused by name. The bond guess is
held to MDAnalysis' own implementation of the same rule.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import MDAnalysis as mda

from AceCG.topology.cgmap import CGMapSpec, guess_bonds, load_mapping_yaml
from real_frames import TEST_DATA

HELIX = TEST_DATA / "protein_helix_ac"


def helix_universe():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mda.Universe(str(HELIX / "md_start.pdb"))


def descendants(parent, node):
    children = {}
    for child, up in enumerate(parent):
        if up != child:
            children.setdefault(int(up), []).append(child)
    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        found.add(current)
        stack.extend(children.get(current, []))
    return found


@pytest.mark.parametrize("name", ["prot_1res_map.yaml", "prot_4site_map.yaml"])
def test_preorder_intervals_are_exactly_the_subtrees_on_a_real_protein(name):
    universe = helix_universe()
    spec = CGMapSpec.from_mapping(load_mapping_yaml(HELIX / name), n_atoms=universe.atoms.n_atoms)
    bonds = guess_bonds(universe.atoms.positions, universe.atoms.elements, box=universe.dimensions)
    spec = spec.with_aa_bonds(bonds)

    parent, enter, leave = spec.mol_tree_parent, spec.mol_tree_enter, spec.mol_tree_exit
    assert sorted(enter.tolist()) == list(range(spec.n_required_atoms))
    preorder = np.empty_like(enter)
    preorder[enter] = np.arange(enter.size)
    rng = np.random.default_rng(20228)
    for node in rng.choice(spec.n_required_atoms, size=40, replace=False):
        inside = set(preorder[enter[node] : leave[node]].tolist())
        assert inside == descendants(parent, int(node))
    # Roots are the reference atoms, and no tree crosses into another chain.
    molecule = spec.compact_molecule_ids()
    assert np.array_equal(np.flatnonzero(parent == np.arange(parent.size)), np.sort(spec.mol_ref_pos))
    assert np.array_equal(molecule[parent], molecule)
    # Every tree edge is a bond (all atoms are mapped here), so it is short.
    edge = universe.atoms.positions[spec.atom_indices] - universe.atoms.positions[spec.atom_indices[parent]]
    assert np.linalg.norm(edge, axis=1).max() < 2.0


def test_guessed_bonds_are_the_bonds_mdanalysis_guesses():
    universe = helix_universe()
    ours = guess_bonds(universe.atoms.positions, universe.atoms.elements, box=universe.dimensions)
    theirs = mda.Universe(str(HELIX / "md_start.pdb"))
    theirs.atoms.guess_bonds()  # MDAnalysis uses the universe box itself
    assert {tuple(sorted(pair)) for pair in ours.tolist()} == {
        tuple(sorted(pair)) for pair in theirs.bonds.indices.tolist()
    }


def test_bond_guess_needs_a_radius_for_every_element():
    with pytest.raises(ValueError, match="no van der Waals radius"):
        guess_bonds(np.zeros((2, 3)), ["C", "Xx"])


def two_chain_mapping(n_per_chain=4):
    """Two chains of C-alpha-like atoms 0, 2, 4, ... (odd atoms unmapped)."""
    return {
        "site-types": {"S": {"index": [0, 2], "x-weight": [1.0, 1.0]}},
        "system": [
            {"anchor": 0, "repeat": 1, "offset": 0, "sites": [["S", 0], ["S", 4]]},
            {"anchor": 2 * n_per_chain, "repeat": 1, "offset": 0, "sites": [["S", 0], ["S", 4]]},
        ],
    }


def test_trees_never_route_through_another_molecule():
    """One bonded backbone mapped as two molecules: each tree stays in its own."""
    spec = CGMapSpec.from_mapping(two_chain_mapping())
    backbone = np.column_stack((np.arange(15), np.arange(1, 16)))
    tree = spec.with_aa_bonds(backbone)
    molecule = tree.compact_molecule_ids()
    assert np.array_equal(molecule[tree.mol_tree_parent], molecule)
    assert tree.mol_tree_parent.tolist() == [0, 0, 1, 2, 4, 4, 5, 6]


def test_bonds_between_repeat_units_do_not_join_their_trees():
    """A fully mapped polymer whose repeat units are the molecules.

    Atom 3 is one bond from molecule 1's reference atom but three from its own;
    a tree that followed the bond between units would adopt it.
    """
    mapping = {
        "site-types": {"M": {"index": [0, 1, 2, 3], "x-weight": [1.0] * 4}},
        "system": [{"anchor": 0, "repeat": 3, "offset": 4, "sites": [["M", 0]]}],
    }
    tree = CGMapSpec.from_mapping(mapping).with_aa_bonds(
        np.column_stack((np.arange(11), np.arange(1, 12)))
    )
    assert tree.mol_tree_parent.tolist() == [0, 0, 1, 2, 4, 4, 5, 6, 8, 8, 9, 10]


def test_a_molecule_its_bonds_do_not_join_is_refused_by_name():
    """Two chains in one system group cannot be grown from one reference atom."""
    mapping = {
        "site-types": {"S": {"index": [0, 1], "x-weight": [1.0, 1.0]}},
        "system": [{"anchor": 0, "repeat": 1, "offset": 0, "sites": [["S", 0], ["S", 2]]}],
    }
    spec = CGMapSpec.from_mapping(mapping)
    with pytest.raises(ValueError, match=r"Molecule 0 \(system group 0, repeat 0\).*first AA index 2.*unwrap='bead'"):
        spec.with_aa_bonds(np.array([[0, 1], [2, 3]]))


def test_the_tree_survives_pickling_for_the_mpi_broadcast():
    import pickle

    spec = CGMapSpec.from_mapping(two_chain_mapping())
    tree = spec.with_aa_bonds(np.column_stack((np.arange(15), np.arange(1, 16))))
    copy = pickle.loads(pickle.dumps(tree))
    for name in ("mol_tree_parent", "mol_tree_enter", "mol_tree_exit"):
        np.testing.assert_array_equal(getattr(copy, name), getattr(tree, name))
    assert not spec.has_molecule_tree and tree.has_molecule_tree
