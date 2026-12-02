"""Pin the per-frame mapping kernel: weights, periodic images, buffer reuse.

The kernel is all whole-array NumPy over preallocated scratch, so the failure
modes are (a) an index/broadcast slip that silently mixes sites and (b) scratch
left dirty between frames. Every test here therefore checks against an explicit
per-site Python loop, and one checks that mapping the same frame twice is
bit-identical.
"""

from __future__ import annotations

import numpy as np
import pytest

from AceCG.compute.cgmap import CGMapper, MappedFrame
from AceCG.topology.cgmap import CGMapSpec, expand_mapping_sites, load_mapping_yaml
from real_frames import DPPC_MARTINI12, dopc_universe, dppc_aa_universe

# Shipped fixture (tests/test_data/dppc_martini12/, see its README.md).
ARCHIVE_MAP = DPPC_MARTINI12 / "map.yaml"

L = 30.0
CUBIC = np.array([L, L, L, 90.0, 90.0, 90.0])


# ─── reference implementation ─────────────────────────────────────────


def slow_map(mapping, positions, *, box=None, unwrap="molecule", weight_key="x-weight"):
    """Site values by an explicit per-site loop, imaging one atom at a time.

    ``molecule`` imaging walks the compiled spec's bond tree atom by atom, each
    placed at the image nearest its already-placed parent (what MDAnalysis
    ``make_whole`` does), so the bookkeeping is read off the spec while the
    arithmetic stays naive.
    """
    spec = mapping_spec(mapping)
    sites, _, _ = expand_mapping_sites(mapping)
    lengths = None if box is None else np.asarray(box, dtype=np.float64)[:3]
    if lengths is not None and unwrap == "molecule":
        positions = tree_walk(spec, positions, lengths)

    out = np.zeros((len(sites), 3), dtype=np.float64)
    for row, (type_key, anchor) in enumerate(sites):
        entry = mapping["site-types"][type_key]
        idx = anchor + np.asarray(entry["index"], dtype=np.int64)
        weight = np.asarray(
            entry.get(weight_key, np.ones(idx.size)), dtype=np.float64
        )
        pos = positions[idx].astype(np.float64)
        if lengths is not None and unwrap in ("bead", "deprecated"):
            ref = positions[idx[0]].astype(np.float64)
            shifts = np.rint((pos - ref) / lengths)
            if unwrap == "deprecated":
                shifts = np.clip(shifts, -1.0, 1.0)
            pos = pos - shifts * lengths
        if weight_key == "x-weight":
            weight = weight / weight.sum()
        out[row] = (pos * weight[:, None]).sum(axis=0)
    return out


def tree_walk(spec, positions, lengths):
    """Make every molecule whole one atom at a time, parents first."""
    whole = np.asarray(positions, dtype=np.float64).copy()
    atoms = spec.atom_indices
    parent = spec.mol_tree_parent

    def depth(node):
        steps = 0
        while parent[node] != node:
            node = parent[node]
            steps += 1
        return steps

    for node in sorted(range(atoms.size), key=depth):
        up = parent[node]
        if up == node:
            continue
        step = whole[atoms[node]] - whole[atoms[up]]
        whole[atoms[node]] = whole[atoms[up]] + step - lengths * np.rint(step / lengths)
    return whole


def single_reference_positions(spec, positions, lengths):
    """The pre-fix ``molecule`` image, in the kernel's own operation order.

    Every atom imaged against its molecule's reference atom, ``d -= L·rint(d/L)``,
    then the CSR weighted average. Spelled out here so that the fixed kernel can
    be held to it bit for bit wherever a molecule fits in half a box.
    """
    compact = np.asarray(positions, dtype=np.float64)[spec.atom_indices]
    refs = compact[spec.mol_ref_pos[spec.compact_molecule_ids()]]
    compact -= refs
    compact -= np.rint(compact / lengths) * lengths
    compact += refs
    entries = compact[spec.csr_cols] * spec.csr_wx[:, None]
    return np.add.reduceat(entries, spec.csr_indptr[:-1], axis=0)


def chain_bonds(spec):
    """Bond each molecule's mapped atoms in index order, one chain per molecule."""
    molecule = spec.compact_molecule_ids()
    order = np.lexsort((spec.atom_indices, molecule))
    atoms = spec.atom_indices[order]
    same = molecule[order][1:] == molecule[order][:-1]
    return np.column_stack((atoms[:-1][same], atoms[1:][same]))


def two_site_mapping(**overrides):
    """One molecule per repeat unit, two sites of two atoms each."""
    mapping = {
        "site-types": {
            "A": {"index": [0, 1], "x-weight": [1.0, 1.0], "f-weight": [1.0, 1.0]},
            "B": {"index": [0, 1], "x-weight": [3.0, 1.0], "f-weight": [2.0, 5.0]},
        },
        "system": [{"anchor": 0, "repeat": 2, "offset": 4, "sites": [["A", 0], ["B", 2]]}],
    }
    mapping.update(overrides)
    return mapping


def single_site_mapping():
    mapping = {
        "site-types": {"A": {"index": [0, 1], "x-weight": [1.0, 1.0]}},
        "system": [{"anchor": 0, "repeat": 1, "offset": 0, "sites": [["A", 0]]}],
    }
    return mapping


# ─── weights, with no periodic box ────────────────────────────────────


def test_positions_are_weighted_averages_and_match_the_slow_loop():
    mapping = two_site_mapping()
    rng = np.random.default_rng(4711)
    positions = rng.random((8, 3)) * L
    got = CGMapper(mapping_spec(mapping), unwrap="none", wrap=False).map_frame(positions)
    assert isinstance(got, MappedFrame)
    assert got.positions.shape == (4, 3)
    assert got.positions == pytest.approx(slow_map(mapping, positions, unwrap="none"))


def test_forces_are_weighted_sums_with_raw_f_weight():
    mapping = two_site_mapping()
    rng = np.random.default_rng(99)
    positions = rng.random((8, 3)) * L
    forces = rng.normal(size=(8, 3))
    cg = CGMapper(mapping_spec(mapping), wrap=False).map_frame(positions, forces=forces)
    # Site B has f-weight [2, 5]: a *sum*, so it is not bounded by the inputs.
    want = np.array([forces[2] * 2.0 + forces[3] * 5.0])
    assert cg.forces[1] == pytest.approx(want[0])
    assert cg.forces[0] == pytest.approx(forces[0] + forces[1])


def test_flat_force_layout_from_iter_frames_is_accepted():
    mapping = two_site_mapping()
    rng = np.random.default_rng(5)
    positions = rng.random((8, 3)) * L
    forces = rng.normal(size=(8, 3))
    mapper = CGMapper(mapping_spec(mapping), wrap=False)
    flat = mapper.map_frame(positions, forces=forces.astype(np.float32).ravel())
    shaped = mapper.map_frame(positions, forces=forces)
    assert flat.forces == pytest.approx(shaped.forces, rel=1e-6)


def test_wrong_length_flat_forces_are_rejected():
    mapper = CGMapper(mapping_spec(two_site_mapping()))
    with pytest.raises(ValueError, match="flat forces have"):
        mapper.map_frame(np.zeros((8, 3)), forces=np.zeros(17))


def test_velocities_use_position_weights_giving_the_com_velocity():
    mapping = two_site_mapping()
    rng = np.random.default_rng(7)
    positions = rng.random((8, 3)) * L
    velocities = rng.normal(size=(8, 3))
    cg = CGMapper(mapping_spec(mapping), wrap=False).map_frame(
        positions, velocities=velocities
    )
    # Site B x-weight [3, 1] → COM velocity of a 3:1 mass pair.
    assert cg.velocities[1] == pytest.approx(
        (3.0 * velocities[2] + velocities[3]) / 4.0
    )
    assert cg.forces is None


# ─── periodic images ──────────────────────────────────────────────────


def test_a_site_split_across_the_boundary_is_made_whole():
    """The bug this kernel exists to avoid: a site averaging to mid-box."""
    mapping = single_site_mapping()
    positions = np.array([[0.5, 5.0, 5.0], [L - 0.5, 5.0, 5.0]])
    whole = CGMapper(mapping_spec(mapping), unwrap="bead", wrap=False).map_frame(
        positions, box=CUBIC
    )
    assert whole.positions[0] == pytest.approx([0.0, 5.0, 5.0])

    naive = CGMapper(mapping_spec(mapping), unwrap="none", wrap=False).map_frame(
        positions, box=CUBIC
    )
    assert naive.positions[0] == pytest.approx([L / 2.0, 5.0, 5.0])


def test_molecule_unwrap_keeps_both_sites_of_one_molecule_on_the_same_side():
    """Sites are imaged against a shared molecule reference, not each other."""
    mapping = two_site_mapping()
    # Molecule 0 spans the boundary: atoms 0,1 near x=1, atoms 2,3 wrapped to x≈29.
    positions = np.array(
        [
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [L - 1.0, 0.0, 0.0], [L - 1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0], [10.0, 0.0, 0.0],
            [12.0, 0.0, 0.0], [12.0, 0.0, 0.0],
        ]
    )
    cg = CGMapper(mapping_spec(mapping), unwrap="molecule", wrap=False).map_frame(
        positions, box=CUBIC
    )
    # Site B of molecule 0 sits at -1, one box length below its wrapped position,
    # so the CG A–B distance is the true 2 Å and not 28 Å.
    assert cg.positions[1][0] == pytest.approx(-1.0)
    assert abs(cg.positions[0][0] - cg.positions[1][0]) == pytest.approx(2.0)
    # Molecule 1 is whole already and untouched.
    assert cg.positions[2][0] == pytest.approx(10.0)
    assert cg.positions[3][0] == pytest.approx(12.0)


def test_bead_unwrap_images_each_site_against_its_own_first_atom():
    mapping = two_site_mapping()
    positions = np.array(
        [
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [L - 1.0, 0.0, 0.0], [L - 1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0], [10.0, 0.0, 0.0],
            [12.0, 0.0, 0.0], [12.0, 0.0, 0.0],
        ]
    )
    cg = CGMapper(mapping_spec(mapping), unwrap="bead", wrap=False).map_frame(
        positions, box=CUBIC
    )
    # Each site is already whole about its own first atom, so nothing moves.
    assert cg.positions[1][0] == pytest.approx(L - 1.0)
    assert cg.positions[0][0] == pytest.approx(1.0)


def test_molecule_and_bead_unwrap_match_the_slow_loop_on_a_scrambled_frame():
    mapping = two_site_mapping()
    rng = np.random.default_rng(20260729)
    positions = rng.random((8, 3)) * L
    for unwrap in ("molecule", "bead", "none"):
        cg = CGMapper(mapping_spec(mapping), unwrap=unwrap, wrap=False).map_frame(
            positions, box=CUBIC
        )
        want = slow_map(mapping, positions, box=CUBIC, unwrap=unwrap)
        assert cg.positions == pytest.approx(want), unwrap


def test_deprecated_mode_reproduces_openmscgs_single_shift_and_is_wrong():
    """A site spanning more than one box length: one shift is not enough."""
    mapping = single_site_mapping()
    positions = np.array([[0.0, 0.0, 0.0], [2.5 * L, 0.0, 0.0]])
    spec = mapping_spec(mapping)

    exact = CGMapper(spec, unwrap="bead", wrap=False).map_frame(positions, box=CUBIC)
    legacy = CGMapper(spec, unwrap="deprecated", wrap=False).map_frame(positions, box=CUBIC)

    # d/L = 2.5 → rint 2 (wait, rint(2.5)=2 under banker's rounding) → -2L,
    # leaving +0.5L; the single shift can only remove one L, leaving +1.5L.
    assert exact.positions[0][0] == pytest.approx(0.5 * L / 2.0)
    assert legacy.positions[0][0] == pytest.approx(1.5 * L / 2.0)
    assert legacy.positions[0] == pytest.approx(
        slow_map(mapping, positions, box=CUBIC, unwrap="deprecated")[0]
    )


def test_deprecated_and_exact_agree_while_sites_are_smaller_than_the_box():
    mapping = two_site_mapping()
    rng = np.random.default_rng(31573)
    positions = rng.random((8, 3)) * L
    spec = mapping_spec(mapping)
    exact = CGMapper(spec, unwrap="bead", wrap=False).map_frame(positions, box=CUBIC)
    legacy = CGMapper(spec, unwrap="deprecated", wrap=False).map_frame(positions, box=CUBIC)
    assert exact.positions == pytest.approx(legacy.positions)


def test_a_degenerate_box_disables_imaging_and_wrapping():
    mapping = single_site_mapping()
    positions = np.array([[0.5, 5.0, 5.0], [L - 0.5, 5.0, 5.0]])
    for box in (None, np.zeros(6), np.array([L, 0.0, L, 90.0, 90.0, 90.0])):
        cg = CGMapper(mapping_spec(mapping), unwrap="bead", wrap=True).map_frame(
            positions, box=box
        )
        assert cg.positions[0] == pytest.approx([L / 2.0, 5.0, 5.0])


def test_triclinic_exact_imaging_makes_a_split_site_whole():
    mapping = single_site_mapping()
    box = np.array([L, L, L, 90.0, 90.0, 60.0])
    from MDAnalysis.lib.mdamath import triclinic_vectors

    lattice = triclinic_vectors(box)
    positions = np.array([[2.0, 3.0, 4.0], [2.0, 3.0, 4.0] + lattice[1]])
    cg = CGMapper(mapping_spec(mapping), unwrap="bead", wrap=False).map_frame(
        positions, box=box
    )
    assert cg.positions[0] == pytest.approx([2.0, 3.0, 4.0])


def test_triclinic_fast_mode_agrees_when_displacements_are_short():
    mapping = two_site_mapping()
    box = np.array([L, L, L, 90.0, 90.0, 75.0])
    rng = np.random.default_rng(11)
    # Sites well inside the cell: both strategies must pick the same image.
    positions = rng.random((8, 3)) * 2.0 + 10.0
    spec = mapping_spec(mapping)
    exact = CGMapper(spec, unwrap="bead", triclinic="exact", wrap=False)
    fast = CGMapper(spec, unwrap="bead", triclinic="fast", wrap=False)
    assert exact.map_frame(positions, box=box).positions == pytest.approx(
        fast.map_frame(positions, box=box).positions
    )


# ─── molecules longer than half a box ────────────────────────────────


def long_chain_mapping(n_atoms=8):
    """One straight molecule, one site per pair of atoms."""
    return {
        "site-types": {"A": {"index": [0, 1], "x-weight": [1.0, 1.0]}},
        "system": [
            {"anchor": 0, "repeat": 1, "offset": 0,
             "sites": [["A", 2 * k] for k in range(n_atoms // 2)]}
        ],
    }


def test_a_molecule_longer_than_half_the_box_comes_out_whole():
    """The defect: one reference atom cannot image a molecule this long.

    Eight atoms 3 Å apart span 21 Å in a 10 Å box. Imaging against atom 0 alone
    folds every site into [-5, 5) around it; growing along the bonds recovers
    the straight chain.
    """
    mapping = long_chain_mapping()
    box = np.array([10.0, 10.0, 10.0, 90.0, 90.0, 90.0])
    truth = np.zeros((8, 3))
    truth[:, 0] = 1.0 + 3.0 * np.arange(8)
    truth[:, 1:] = 5.0
    spec = mapping_spec(mapping)

    cg = CGMapper(spec, unwrap="molecule", wrap=False).map_frame(np.mod(truth, 10.0), box=box)
    assert cg.positions[:, 0] == pytest.approx([2.5, 8.5, 14.5, 20.5])
    # The pre-fix image of the same frame, kept as the counterexample.
    folded = single_reference_positions(spec, np.mod(truth, 10.0), box[:3])
    assert folded[:, 0] == pytest.approx([2.5, -1.5, 4.5, 0.5])


def test_a_bond_split_close_to_the_reference_is_closed():
    """A split bond need not reach the far side of the cell.

    Reference at x = 5, its neighbour 2.6 Å below, and that atom's neighbour a
    4.8 Å bond further on. Imaged against the reference the last atom lands
    2.6 Å *above* it: the bond is split although both of its atoms sit barely
    a quarter cell (2.5 Å) from the reference.
    """
    mapping = {
        "site-types": {"A": {"index": [0], "x-weight": [1.0]}},
        "system": [{"anchor": 0, "repeat": 1, "offset": 0,
                    "sites": [["A", 0], ["A", 1], ["A", 2]]}],
    }
    box = np.array([10.0, 10.0, 10.0, 90.0, 90.0, 90.0])
    truth = np.array([[5.0, 5.0, 5.0], [2.4, 5.0, 5.0], [-2.4, 5.0, 5.0]])
    spec = mapping_spec(mapping)
    cg = CGMapper(spec, unwrap="molecule", wrap=False).map_frame(np.mod(truth, 10.0), box=box)
    assert cg.positions[:, 0] == pytest.approx([5.0, 2.4, -2.4])


def test_bonds_through_unmapped_atoms_carry_a_c_alpha_chain():
    """A C-alpha map: mapped atoms are three bonds apart, never bonded directly."""
    n_res = 12
    mapping = {
        "site-types": {"CA4": {"index": [0, 3, 6, 9], "x-weight": [1.0] * 4}},
        "system": [{"anchor": 1, "repeat": 1, "offset": 0,
                    "sites": [["CA4", 12 * k] for k in range(n_res // 4)]}],
    }
    # N-CA-C backbone with one side-chain atom on every C-alpha.
    n_atoms = 3 * n_res + n_res
    backbone = [[i, i + 1] for i in range(3 * n_res - 1)]
    side = [[3 * r + 1, 3 * n_res + r] for r in range(n_res)]
    spec = CGMapSpec.from_mapping(mapping, n_atoms=n_atoms).with_aa_bonds(np.array(backbone + side))
    calpha = 3 * np.arange(n_res) + 1
    assert np.array_equal(spec.atom_indices, calpha)
    # Each C-alpha hangs off the previous one: the tree is the chain itself.
    assert spec.mol_tree_parent.tolist() == [0] + list(range(n_res - 1))

    box = np.array([12.0, 12.0, 12.0, 90.0, 90.0, 90.0])
    truth = np.zeros((n_atoms, 3)) + 6.0
    truth[: 3 * n_res, 0] = 1.2 * np.arange(3 * n_res)  # a 42 Å backbone
    cg = CGMapper(spec, unwrap="molecule", wrap=False).map_frame(np.mod(truth, 12.0), box=box)
    exact = CGMapper(spec, unwrap="none", wrap=False).map_frame(truth)
    assert cg.positions == pytest.approx(exact.positions)


def test_a_long_molecule_is_made_whole_in_a_triclinic_cell():
    from MDAnalysis.lib.mdamath import triclinic_vectors

    mapping = long_chain_mapping(10)
    box = np.array([12.0, 13.0, 14.0, 80.0, 75.0, 65.0])
    lattice = triclinic_vectors(box)
    truth = np.zeros((10, 3)) + 3.0
    truth[:, 0] += 2.7 * np.arange(10)
    truth[:, 1] += 0.8 * np.arange(10)
    # Scatter every atom by its own lattice vector: the frame a wrapped dump holds.
    rng = np.random.default_rng(15494)
    shifted = truth + rng.integers(-2, 3, size=(10, 3)) @ lattice
    spec = mapping_spec(mapping)
    cg = CGMapper(spec, unwrap="molecule", wrap=False).map_frame(shifted, box=box)
    # The molecule grows from its reference atom, which keeps its own image.
    exact = CGMapper(spec, unwrap="none", wrap=False).map_frame(truth + (shifted[0] - truth[0]))
    assert cg.positions == pytest.approx(exact.positions, abs=1e-9)


def test_molecule_unwrap_needs_the_bond_tree():
    with pytest.raises(ValueError, match="with_aa_bonds"):
        CGMapper(CGMapSpec.from_mapping(two_site_mapping()), unwrap="molecule")
    # The other modes need no bonds.
    for unwrap in ("bead", "none", "deprecated"):
        CGMapper(CGMapSpec.from_mapping(two_site_mapping()), unwrap=unwrap)


def test_real_dopc_frames_reproduce_the_single_reference_image_bit_for_bit():
    """96 CG lipids on a real periodic patch, several crossing the boundary."""
    universe = dopc_universe()
    mapping = {
        "site-types": {
            "HEAD": {"index": [0, 1], "x-weight": [182.0, 157.0]},
            "TAIL": {"index": [0, 1], "x-weight": [110.0, 113.0]},
        },
        "system": [{"anchor": 0, "repeat": 96, "offset": 6,
                    "sites": [["HEAD", 0], ["TAIL", 2], ["TAIL", 4]]}],
    }
    spec = CGMapSpec.from_mapping(mapping, n_atoms=576).with_aa_bonds(universe.bonds.indices)
    mapper = CGMapper(spec, unwrap="molecule", wrap=False)
    crossing = 0
    for timestep in universe.trajectory:
        positions = timestep.positions.astype(np.float64)
        box = np.asarray(timestep.dimensions, dtype=np.float64)
        got = mapper.map_frame(positions, box=box).positions
        np.testing.assert_array_equal(got, single_reference_positions(spec, positions, box[:3]))
        naive = CGMapper(spec, unwrap="none", wrap=False).map_frame(positions).positions
        crossing += int(np.count_nonzero(np.abs(got - naive).max(axis=1) > 1.0))
    assert crossing > 0  # the frames do exercise imaging


# ─── wrapping and lattice invariance ──────────────────────────────────


def test_wrap_puts_every_site_inside_the_primary_cell():
    mapping = two_site_mapping()
    positions = np.array(
        [
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [L - 1.0, 0.0, 0.0], [L - 1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0], [10.0, 0.0, 0.0],
            [12.0, 0.0, 0.0], [12.0, 0.0, 0.0],
        ]
    )
    cg = CGMapper(mapping_spec(mapping), unwrap="molecule", wrap=True).map_frame(
        positions, box=CUBIC
    )
    assert np.all(cg.positions >= 0.0) and np.all(cg.positions < L)
    # The site that unwrapping put at -1 comes back at L-1.
    assert cg.positions[1][0] == pytest.approx(L - 1.0)


def test_translating_one_molecule_by_a_lattice_vector_leaves_cg_positions_fixed():
    mapping = two_site_mapping()
    rng = np.random.default_rng(2718)
    positions = rng.random((8, 3)) * L
    mapper = CGMapper(mapping_spec(mapping), unwrap="molecule", wrap=True)
    base = mapper.map_frame(positions, box=CUBIC).positions.copy()

    shifted = positions.copy()
    shifted[4:] += np.array([L, -2.0 * L, 0.0])  # molecule 1, whole
    got = mapper.map_frame(shifted, box=CUBIC).positions
    assert got == pytest.approx(base, abs=1e-9)


# ─── buffer discipline ────────────────────────────────────────────────


def test_mapping_the_same_frame_twice_is_bit_identical():
    """Catches scratch buffers left weighted or imaged from the previous frame."""
    mapping = two_site_mapping()
    rng = np.random.default_rng(1234)
    positions = rng.random((8, 3)) * L
    forces = rng.normal(size=(8, 3))
    mapper = CGMapper(mapping_spec(mapping), unwrap="molecule")
    first = mapper.map_frame(positions, box=CUBIC, forces=forces)
    second = mapper.map_frame(positions, box=CUBIC, forces=forces)
    assert np.array_equal(first.positions, second.positions)
    assert np.array_equal(first.forces, second.forces)


def test_alternating_frames_do_not_leak_state():
    mapping = two_site_mapping()
    rng = np.random.default_rng(4321)
    frame_a = rng.random((8, 3)) * L
    frame_b = rng.random((8, 3)) * L
    mapper = CGMapper(mapping_spec(mapping), unwrap="molecule")
    want_a = mapper.map_frame(frame_a, box=CUBIC).positions.copy()
    mapper.map_frame(frame_b, box=CUBIC)
    assert np.array_equal(mapper.map_frame(frame_a, box=CUBIC).positions, want_a)


def test_input_arrays_are_never_modified():
    mapping = two_site_mapping()
    rng = np.random.default_rng(808)
    positions = rng.random((8, 3)) * L
    forces = rng.normal(size=(8, 3))
    frozen_positions = positions.copy()
    frozen_forces = forces.copy()
    CGMapper(mapping_spec(mapping), unwrap="molecule").map_frame(
        positions, box=CUBIC, forces=forces
    )
    assert np.array_equal(positions, frozen_positions)
    assert np.array_equal(forces, frozen_forces)


def test_float32_input_is_accepted_and_out_dtype_is_honoured():
    mapping = two_site_mapping()
    rng = np.random.default_rng(64)
    positions = (rng.random((8, 3)) * L).astype(np.float32)
    mapper = CGMapper(mapping_spec(mapping), wrap=False, out_dtype=np.float32)
    cg = mapper.map_frame(positions, box=CUBIC)
    assert cg.positions.dtype == np.float32
    exact = CGMapper(mapping_spec(mapping), wrap=False).map_frame(
        positions.astype(np.float64), box=CUBIC
    )
    assert cg.positions == pytest.approx(exact.positions, rel=1e-6)


def test_float32_working_precision_stays_close_to_float64():
    mapping = two_site_mapping()
    rng = np.random.default_rng(65)
    positions = rng.random((8, 3)) * L
    cheap = CGMapper(mapping_spec(mapping), wrap=False, dtype=np.float32)
    exact = CGMapper(mapping_spec(mapping), wrap=False, dtype=np.float64)
    assert cheap.map_frame(positions, box=CUBIC).positions == pytest.approx(
        exact.map_frame(positions, box=CUBIC).positions, rel=1e-6
    )


# ─── contracts ────────────────────────────────────────────────────────


def test_unknown_unwrap_mode_is_rejected():
    with pytest.raises(ValueError, match="unwrap must be one of"):
        CGMapper(mapping_spec(two_site_mapping()), unwrap="whole")


def test_bad_triclinic_mode_is_rejected():
    with pytest.raises(ValueError, match="triclinic must be"):
        CGMapper(mapping_spec(two_site_mapping()), triclinic="approximate")


def test_frame_shorter_than_the_mapping_is_rejected():
    mapper = CGMapper(mapping_spec(two_site_mapping()))
    with pytest.raises(ValueError, match="only 4 atoms"):
        mapper.map_frame(np.zeros((4, 3)), box=CUBIC)


def test_non_xyz_positions_are_rejected():
    mapper = CGMapper(mapping_spec(two_site_mapping()))
    with pytest.raises(ValueError, match=r"shape \(n_atoms, 3\)"):
        mapper.map_frame(np.zeros((8, 2)))


def test_frame_id_and_box_are_carried_through():
    mapper = CGMapper(mapping_spec(two_site_mapping()))
    cg = mapper.map_frame(np.zeros((8, 3)), box=CUBIC, frame_id=17)
    assert cg.frame_id == 17
    assert cg.box == pytest.approx(CUBIC)
    # A copy, so a caller reusing its frame buffer cannot corrupt the result.
    assert cg.box is not CUBIC


def test_interleaved_molecules_take_the_gather_path():
    """``mol_atom_pos`` is not None here, so the per-atom reference is scattered."""
    mapping = {
        "site-types": {"A": {"index": [0, 2], "x-weight": [1.0, 1.0]}},
        "system": [{"anchor": 0, "repeat": 2, "offset": 1, "sites": [["A", 0]]}],
    }
    spec = mapping_spec(mapping)
    assert not spec.molecules_contiguous
    positions = np.array(
        [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [L - 0.5, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    cg = CGMapper(spec, unwrap="molecule", wrap=False).map_frame(positions, box=CUBIC)
    assert cg.positions.shape == (2, 3)
    assert cg.positions == pytest.approx(
        slow_map(mapping, positions, box=CUBIC, unwrap="molecule")
    )


def test_site_masses_and_type_ids_are_exposed():
    mapper = CGMapper(mapping_spec(two_site_mapping()))
    assert list(mapper.site_type_ids()) == [1, 2, 1, 2]
    # x-weight sums: A = 2, B = 4.
    assert mapper.site_masses() == pytest.approx([2.0, 4.0, 2.0, 4.0])
    assert mapper.nbytes() > 0


# ─── the real archive mapping, at scale ───────────────────────────────


def tiled_dppc_frame(spec, box, rng):
    """Real whole lipids at random places in the archive layout, then wrapped.

    Every repeat unit of the archive map is one 130-atom CHARMM DPPC, so the
    shipped all-atom lipid with its bonds tiles it exactly. Returns the wrapped
    frame, the unwrapped truth, and the bonds.
    """
    lipid = dppc_aa_universe().residues[0].atoms
    template = lipid.positions.astype(np.float64) - lipid.positions.mean(axis=0)
    local_bonds = lipid.bonds.indices - lipid.indices[0]
    origins = spec.atom_indices[spec.mol_indptr[:-1]]
    assert np.array_equal(np.diff(spec.mol_indptr), np.full(spec.n_mol, 130))

    truth = rng.random((599040, 3)) * box[:3]
    centres = rng.random((spec.n_mol, 3)) * box[:3]
    members = origins[:, None] + np.arange(130)
    truth[members] = template[None, :, :] + centres[:, None, :]
    bonds = (origins[:, None, None] + local_bonds[None, :, :]).reshape(-1, 2)
    return np.mod(truth, box[:3]), truth, bonds


def test_archive_mapping_reproduces_the_single_reference_image_bit_for_bit():
    """Lipids smaller than half the box: the bond check changes nothing at all."""
    spec = CGMapSpec.from_mapping(load_mapping_yaml(ARCHIVE_MAP), n_atoms=599040)
    rng = np.random.default_rng(20260729)
    box = np.array([120.0, 120.0, 140.0, 90.0, 90.0, 90.0])
    positions, truth, bonds = tiled_dppc_frame(spec, box, rng)
    spec = spec.with_aa_bonds(bonds)

    cg = CGMapper(spec, unwrap="molecule", wrap=False).map_frame(positions, box=box)
    assert cg.positions.shape == (27648, 3)
    np.testing.assert_array_equal(
        cg.positions, single_reference_positions(spec, positions, box[:3])
    )
    # And it is the right answer: the unwrapped truth, moved per molecule by
    # one lattice vector (the one that put its reference atom in the cell).
    exact = CGMapper(spec, unwrap="none", wrap=False).map_frame(truth).positions
    lattice = (exact - cg.positions) / box[:3]
    assert np.abs(lattice - np.rint(lattice)).max() < 1e-9
    per_molecule = np.rint(lattice).reshape(spec.n_mol, -1, 3)
    assert np.all(per_molecule == per_molecule[:, :1, :])


def test_archive_scratch_stays_within_a_sensible_budget():
    spec = CGMapSpec.from_mapping(load_mapping_yaml(ARCHIVE_MAP), n_atoms=599040)
    spec = spec.with_aa_bonds(chain_bonds(spec))
    mapper = CGMapper(spec, unwrap="molecule", dtype=np.float32)
    # 599040 atoms + 599040 nnz + the bond-check buffers, float32 xyz → ~24 MB
    # per rank before the imaging scratch is first allocated.
    assert mapper.nbytes() < 48 * 1024 * 1024


def test_compact_input_matches_the_full_frame_bit_for_bit():
    """`compact=True` may only skip the gather, never change the arithmetic."""
    mapping = {
        "site-types": {
            "H": {"index": [0, 1], "x-weight": [14.0, 1.0], "f-weight": [1.0, 1.0]},
            "T": {"index": [0, 1, 2], "x-weight": [12.0, 1.0, 1.0]},
        },
        # Anchored past atom 0 and strided, so the mapping ignores real atoms and
        # the compact buffer is a genuine subset rather than the whole frame.
        "system": [{"anchor": 3, "repeat": 2, "offset": 8, "sites": [["H", 0], ["T", 2]]}],
    }
    spec = CGMapSpec.from_mapping(mapping, n_atoms=24)
    spec = spec.with_aa_bonds(chain_bonds(spec))
    assert spec.n_required_atoms < 24

    rng = np.random.default_rng(20260730)
    positions = rng.random((24, 3)) * 37.0
    forces = rng.standard_normal((24, 3))
    box = np.array([37.0, 37.0, 37.0, 90.0, 90.0, 90.0])

    for unwrap in ("molecule", "bead", "none"):
        mapper = CGMapper(spec, unwrap=unwrap)
        full = mapper.map_frame(positions, box=box, forces=forces)
        gathered = mapper.map_frame(
            positions[spec.atom_indices],
            box=box,
            forces=forces[spec.atom_indices].ravel(),
            compact=True,
        )
        np.testing.assert_array_equal(gathered.positions, full.positions)
        np.testing.assert_array_equal(gathered.forces, full.forces)

    with pytest.raises(ValueError, match="compact=True expects"):
        CGMapper(spec).map_frame(positions, box=box, compact=True)


# ─── helper ───────────────────────────────────────────────────────────


def mapping_spec(mapping):
    """Compile *mapping* with a bond chain through each molecule's atoms."""
    spec = CGMapSpec.from_mapping(mapping)
    return spec.with_aa_bonds(chain_bonds(spec))
