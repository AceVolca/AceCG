"""AceCG's LAMMPS dump reader against MDAnalysis' DumpReader, bit for bit."""

from __future__ import annotations

import pickle
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.LAMMPS import DumpReader

from AceCG.io.lammps_dump import LammpsDumpReader, dump_atom_counts, dump_frame_offsets
from AceCG.io.trajectory import MPITrajReader, count_lammpstrj_frames_and_atoms, open_universe


ORTHOGONAL = ["ITEM: BOX BOUNDS pp pp pp", "0.0 20.0", "-1.0 19.0", "2.0 22.0"]
# Bounds then the xy, xz, yz tilts; the second box has xy and xz both negative.
TRICLINIC = ["ITEM: BOX BOUNDS xy xz yz pp pp pp", "-1.5 21.0 1.25", "-0.5 19.5 -0.75", "0.0 18.0 0.5"]
TRICLINIC_NEGATIVE = ["ITEM: BOX BOUNDS xy xz yz pp pp pp", "-3.0 20.0 -1.0", "0.0 20.0 -1.5", "0.0 20.0 0.5"]


def _write_dump(path, frames, columns, *, box=ORTHOGONAL, order=None, formatter="{:.6g}"):
    """``frames``: per frame a dict of column -> per-atom values (atom-id order)."""
    lines = []
    for step, frame in enumerate(frames):
        n_atoms = len(next(iter(frame.values())))
        lines += ["ITEM: TIMESTEP", str(10 * step), "ITEM: NUMBER OF ATOMS", str(n_atoms), *box]
        lines.append("ITEM: ATOMS " + " ".join(columns))
        rows = range(n_atoms) if order is None else order
        for atom in rows:
            lines.append(" ".join(_token(frame[name][atom], formatter) for name in columns))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _token(value, formatter):
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return formatter.format(value)


def _frames(generator, n_frames, n_atoms, columns):
    frames = []
    for _ in range(n_frames):
        frame = {"id": np.arange(1, n_atoms + 1), "type": generator.integers(1, 4, n_atoms)}
        for name in columns:
            if name in frame:
                continue
            if name in ("ix", "iy", "iz"):
                frame[name] = generator.integers(-2, 3, n_atoms)
            elif name in ("xs", "ys", "zs"):
                frame[name] = generator.uniform(0.0, 1.0, n_atoms)
            else:
                frame[name] = generator.uniform(-30.0, 30.0, n_atoms)
        frames.append(frame)
    return frames


def _assert_same(path, **reader_kwargs):
    ours = LammpsDumpReader(str(path), **reader_kwargs)
    reference = DumpReader(str(path), **reader_kwargs)
    assert len(ours) == len(reference)
    np.testing.assert_array_equal(np.asarray(ours._offsets), np.asarray(reference._offsets))
    for frame in range(len(reference)):
        a, b = ours[frame], reference[frame]
        assert a.positions.dtype == b.positions.dtype
        np.testing.assert_array_equal(a.positions.view(np.uint32), b.positions.view(np.uint32))
        np.testing.assert_array_equal(a.dimensions, b.dimensions)
        assert a.data["step"] == b.data["step"]
        assert (a.has_forces, a.has_velocities) == (b.has_forces, b.has_velocities)
        if b.has_forces:
            np.testing.assert_array_equal(a.forces, b.forces)
        if b.has_velocities:
            np.testing.assert_array_equal(a.velocities, b.velocities)
        for key in set(b.data) - {"step", "time"}:
            np.testing.assert_array_equal(a.data[key], b.data[key])
    return ours


def test_unsorted_ids_velocities_forces_and_extra_columns(tmp_path):
    columns = ["id", "type", "x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz", "q"]
    generator = np.random.default_rng(2401)
    path = tmp_path / "full.lammpstrj"
    _write_dump(path, _frames(generator, 4, 37, columns), columns, order=generator.permutation(37))
    _assert_same(path, additional_columns=["q"])
    _assert_same(path, additional_columns=True)


@pytest.mark.parametrize("box", [ORTHOGONAL, TRICLINIC, TRICLINIC_NEGATIVE])
def test_scaled_coordinates_in_orthogonal_and_triclinic_boxes(tmp_path, box):
    columns = ["id", "type", "xs", "ys", "zs"]
    path = tmp_path / "scaled.lammpstrj"
    _write_dump(path, _frames(np.random.default_rng(2402), 3, 20, columns), columns, box=box)
    _assert_same(path)


def test_image_flags_and_unwrapped_columns(tmp_path):
    columns = ["id", "type", "x", "y", "z", "ix", "iy", "iz", "xu", "yu", "zu"]
    path = tmp_path / "images.lammpstrj"
    _write_dump(path, _frames(np.random.default_rng(2403), 3, 15, columns), columns)
    _assert_same(path, unwrap_images=True)
    _assert_same(path, lammps_coordinate_convention="unwrapped")


def test_type_labels_signs_exponents_and_long_mantissas(tmp_path):
    # Seventeen significant digits exceed the compiled fast path and go to
    # Python token by token; the double column ``q`` shows any misrounding
    # that float32 positions would hide. String type labels are a column the
    # parser never needs.
    columns = ["id", "type", "x", "y", "z", "q"]
    generator = np.random.default_rng(2404)
    frames = _frames(generator, 2, 12, columns)
    for frame in frames:
        frame["type"] = [f"CA{value}" for value in frame["type"]]
        frame["x"] = frame["x"] * 1.0e-9
    for name, formatter in (("long", "{:.17g}"), ("exponent", "{:.5e}"), ("signed", "{:+.6g}")):
        path = tmp_path / f"labels_{name}.lammpstrj"
        _write_dump(path, frames, columns, formatter=formatter)
        _assert_same(path, additional_columns=["q"])


def test_dump_without_ids_keeps_file_order(tmp_path):
    columns = ["type", "x", "y", "z"]
    path = tmp_path / "noid.lammpstrj"
    _write_dump(path, _frames(np.random.default_rng(2405), 2, 9, columns), columns)
    _assert_same(path)


def test_a_short_atom_line_is_an_error(tmp_path):
    columns = ["id", "type", "x", "y", "z"]
    path = tmp_path / "short.lammpstrj"
    _write_dump(path, _frames(np.random.default_rng(2408), 1, 6, columns), columns)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[12] = "4 1 1.5 2.5"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="atom line 4 of frame 0 .* fewer than 5 columns"):
        LammpsDumpReader(str(path))[0]


@pytest.mark.parametrize("last_frame_lines", [9 + 4, 1])
def test_a_last_frame_cut_short_is_not_counted(tmp_path, last_frame_lines):
    # A dump still being written: its third frame stops inside its atoms or
    # after its first header line, and is not counted, as in MDAnalysis.
    columns = ["id", "type", "x", "y", "z"]
    path = tmp_path / "running.lammpstrj"
    _write_dump(path, _frames(np.random.default_rng(2409), 3, 10, columns), columns)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[: 2 * (9 + 10) + last_frame_lines]) + "\n", encoding="utf-8")
    assert len(LammpsDumpReader(str(path))) == len(DumpReader(str(path))) == 2
    assert count_lammpstrj_frames_and_atoms(path) == (2, 10)


def test_offsets_atom_counts_pickling_and_chained_segments(tmp_path):
    columns = ["id", "type", "x", "y", "z"]
    generator = np.random.default_rng(2406)
    paths = []
    for segment in range(2):
        path = tmp_path / f"segment_{segment}.lammpstrj"
        _write_dump(path, _frames(generator, 3 + segment, 10, columns), columns)
        paths.append(path)
    offsets = dump_frame_offsets(paths[0])
    assert offsets.tolist() == list(DumpReader(str(paths[0]))._offsets)
    assert dump_atom_counts(paths[0], offsets).tolist() == [10, 10, 10]
    reader = LammpsDumpReader(str(paths[1]))
    reader[2]
    restored = pickle.loads(pickle.dumps(reader))
    assert restored.ts.frame == 2
    np.testing.assert_array_equal(restored.ts.positions, reader.ts.positions)
    ours = open_universe(None, paths, trajectory_format="LAMMPSDUMP")
    theirs = mda.Universe.empty(10)
    theirs.load_new([str(path) for path in paths], format="LAMMPSDUMP")
    assert len(ours.trajectory) == len(theirs.trajectory) == 7
    for frame in range(7):
        np.testing.assert_array_equal(ours.trajectory[frame].positions, theirs.trajectory[frame].positions)


def test_trajectory_reader_reuses_its_universe_until_closed(tmp_path):
    columns = ["id", "type", "x", "y", "z"]
    path = tmp_path / "reuse.lammpstrj"
    _write_dump(path, _frames(np.random.default_rng(2407), 5, 6, columns), columns)
    with MPITrajReader(trajectory_files=[path], trajectory_format="LAMMPSDUMP") as reader:
        reader.scan()
        assert reader.universe is None
        first = [frame.positions for frame in reader.iter_local()]
        universe = reader.universe
        assert isinstance(universe.trajectory, LammpsDumpReader)
        second = [frame.positions for frame in reader.iter_local()]
        assert reader.universe is universe
        assert all(np.array_equal(a, b) for a, b in zip(first, second))
        reader.scan(every=2)
        assert reader.universe is None
        assert len(list(reader.iter_local())) == 3
    assert reader.universe is None
