"""Fast LAMMPS text-dump reading for MDAnalysis universes.

:class:`LammpsDumpReader` is MDAnalysis' ``DumpReader`` with its two slow paths
replaced: the frame offsets come from one memory-mapped search for
``ITEM: TIMESTEP`` instead of a Python ``readline`` per line, and each frame's
atom block is parsed by a compiled kernel instead of a ``split`` per atom.
Everything else is MDAnalysis' own logic, in the same order: coordinate
conventions, image-flag unwrapping, orthogonal and triclinic boxes, sorting by
atom id, velocities, forces, and ``additional_columns``. The parser returns the
correctly rounded double of every decimal (tokens outside its exact fast path
go to Python's ``float``) and NumPy turns a decimal string into float32 through
that same double, so the frames of a LAMMPS dump (LF or CRLF lines, every
frame starting at an ``ITEM: TIMESTEP`` line) are bitwise those of
``DumpReader``; a last frame cut short, as in a dump still being written, is
not counted, as in MDAnalysis. :func:`~AceCG.io.trajectory.open_universe` uses
it for every uncompressed ``LAMMPSDUMP`` input; other formats keep their
MDAnalysis readers.
"""

from __future__ import annotations

import mmap
import warnings
from pathlib import Path
from typing import Union

import numba
import numpy as np
from MDAnalysis.coordinates.LAMMPS import DumpReader
from MDAnalysis.lib import distances, mdamath
from MDAnalysis.lib.picklable_file_io import pickle_open
from MDAnalysis.lib.util import cached


_FRAME_MARKER = b"ITEM: TIMESTEP"
_HEADER_LINES = 9

# 10**k is exact in binary64 for k <= 22, so mantissa * or / 10**k with a
# mantissa below 2**53 is one correctly rounded operation (Clinger's fast path).
_EXACT_POWERS = np.array([10.0**k for k in range(23)])
_MAX_EXACT_MANTISSA = 2**53


def dump_frame_offsets(path: Union[str, Path]) -> np.ndarray:
    """Byte offset of every complete frame of a LAMMPS text dump, int64.

    A frame starts at an ``ITEM: TIMESTEP`` line; the file is searched as one
    memory map, so the cost is one pass at memory-search speed. A last frame
    with fewer than its nine header lines plus one line per atom is left out.
    """
    with open(path, "rb") as handle:
        if handle.seek(0, 2) == 0:
            return np.empty(0, dtype=np.int64)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            starts = []
            position = data.find(_FRAME_MARKER)
            while position >= 0:
                if position == 0 or data[position - 1] == 10:
                    starts.append(position)
                position = data.find(_FRAME_MARKER, position + len(_FRAME_MARKER))
            if starts and not _is_complete_frame(data[starts[-1] :]):
                starts.pop()
    return np.asarray(starts, dtype=np.int64)


def _is_complete_frame(frame: bytes) -> bool:
    # MDAnalysis counts a final line without a newline as a line.
    n_lines = frame.count(b"\n") + (not frame.endswith(b"\n"))
    if n_lines < _HEADER_LINES:
        return False
    return n_lines >= int(frame.split(b"\n", 4)[3]) + _HEADER_LINES


def dump_atom_counts(path: Union[str, Path], offsets: np.ndarray) -> np.ndarray:
    """The ``NUMBER OF ATOMS`` entry of every frame starting at ``offsets``."""
    counts = np.empty(offsets.size, dtype=np.int64)
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for frame, start in enumerate(offsets):
            line = int(start)
            for _ in range(3):
                line = data.find(b"\n", line) + 1
            if not data[data.rfind(b"\n", 0, line - 1) + 1 : line].startswith(b"ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"frame {frame} of {path} has no ITEM: NUMBER OF ATOMS line")
            counts[frame] = int(data[line : data.find(b"\n", line)])
    return counts


@numba.njit(cache=True, nogil=True)
def _parse_number(buffer, start, stop, powers):
    """``(value, exact)`` of one decimal token; ``exact`` False leaves it to Python."""
    position = start
    negative = False
    if buffer[position] == 45 or buffer[position] == 43:  # '-' '+'
        negative = buffer[position] == 45
        position += 1
    mantissa = 0
    digits = 0
    exponent = 0
    seen_point = False
    while position < stop:
        char = buffer[position]
        if 48 <= char <= 57:
            mantissa = mantissa * 10 + (char - 48)
            if mantissa >= _MAX_EXACT_MANTISSA:
                return 0.0, False
            if seen_point:
                exponent -= 1
            digits += 1
        elif char == 46 and not seen_point:  # '.'
            seen_point = True
        else:
            break
        position += 1
    if digits == 0:
        return 0.0, False
    if position < stop:
        if buffer[position] != 101 and buffer[position] != 69:  # 'e' 'E'
            return 0.0, False
        position += 1
        exponent_negative = False
        if position < stop and (buffer[position] == 45 or buffer[position] == 43):
            exponent_negative = buffer[position] == 45
            position += 1
        if position == stop:
            return 0.0, False
        written = 0
        while position < stop:
            char = buffer[position]
            if not 48 <= char <= 57:
                return 0.0, False
            written = written * 10 + (char - 48)
            if written > 10000:
                return 0.0, False
            position += 1
        exponent += -written if exponent_negative else written
    value = float(mantissa)
    if mantissa != 0:
        if exponent < -22 or exponent > 22:
            return 0.0, False
        value = value * powers[exponent] if exponent >= 0 else value / powers[-exponent]
    return (-value if negative else value), True


@numba.njit(cache=True, nogil=True)
def _parse_atom_block(buffer, start, n_rows, wanted, out, inexact, powers):
    """Fill ``out[row, k]`` with column ``wanted[k]`` of each atom line.

    Tokens the fast path does not take exactly are left for Python as rows
    ``(row, k, start, stop)`` of ``inexact``. Returns ``(short_row, n_inexact)``
    with ``short_row`` the first line with too few columns, or -1.
    """
    position = start
    size = buffer.shape[0]
    n_wanted = wanted.shape[0]
    n_inexact = 0
    for row in range(n_rows):
        column = 0
        taken = 0
        while True:
            while position < size and (buffer[position] == 32 or buffer[position] == 9 or buffer[position] == 13):
                position += 1
            if position >= size or buffer[position] == 10:
                break
            token = position
            while position < size and buffer[position] != 32 and buffer[position] != 9 \
                    and buffer[position] != 10 and buffer[position] != 13:
                position += 1
            if taken < n_wanted and column == wanted[taken]:
                value, exact = _parse_number(buffer, token, position, powers)
                out[row, taken] = value
                if not exact:
                    inexact[n_inexact, 0] = row
                    inexact[n_inexact, 1] = taken
                    inexact[n_inexact, 2] = token
                    inexact[n_inexact, 3] = position
                    n_inexact += 1
                taken += 1
            column += 1
        if taken != n_wanted:
            return row, n_inexact
        position += 1
    return -1, n_inexact


class LammpsDumpReader(DumpReader):
    """MDAnalysis ``DumpReader`` with a memory-mapped offset scan and a compiled parser.

    :meth:`_read_next_timestep` follows MDAnalysis 2.9 line by line and uses
    its reader attributes; check it against a new MDAnalysis release.
    """

    def _reopen(self):
        self.close()
        self._file = pickle_open(self.filename, "rb")
        self.ts = self._Timestep(self.n_atoms, **self._ts_kwargs)
        self.ts.frame = -1

    @property
    @cached("n_frames")
    def n_frames(self):
        offsets = dump_frame_offsets(self.filename)
        self._offsets = offsets
        self._end = Path(self.filename).stat().st_size
        return int(offsets.size)

    def _read_next_timestep(self):
        ts = self.ts
        ts.frame += 1
        if ts.frame >= len(self):
            raise EOFError
        start = int(self._offsets[ts.frame])
        stop = int(self._offsets[ts.frame + 1]) if ts.frame + 1 < len(self) else self._end
        self._file.seek(start)
        raw = self._file.read(stop - start)
        breaks = []
        position = -1
        for _ in range(_HEADER_LINES):
            position = raw.index(b"\n", position + 1)
            breaks.append(position)
        header = raw[: breaks[-1]].decode().split("\n")

        step_num = int(header[1])
        ts.data["step"] = step_num
        ts.data["time"] = step_num * ts.dt
        n_atoms = int(header[3])
        if n_atoms != self.n_atoms:
            raise ValueError(
                "Number of atoms in trajectory changed this is not supported in MDAnalysis"
            )
        triclinic = len(header[4].split()) == 9  # ITEM BOX BOUNDS
        if triclinic:
            xlo_bound, xhi_bound, xy = map(float, header[5].split())
            ylo_bound, yhi_bound, xz = map(float, header[6].split())
            zlo, zhi, yz = map(float, header[7].split())
            xlo = xlo_bound - min(0.0, xy, xz, xy + xz)
            xhi = xhi_bound - max(0.0, xy, xz, xy + xz)
            ylo = ylo_bound - min(0.0, yz)
            yhi = yhi_bound - max(0.0, yz)
            box = np.zeros((3, 3), dtype=np.float64)
            box[0] = xhi - xlo, 0.0, 0.0
            box[1] = xy, yhi - ylo, 0.0
            box[2] = xz, yz, zhi - zlo
            xlen, ylen, zlen, alpha, beta, gamma = mdamath.triclinic_box(*box)
        else:
            xlo, xhi = map(float, header[5].split())
            ylo, yhi = map(float, header[6].split())
            zlo, zhi = map(float, header[7].split())
            xlen = xhi - xlo
            ylen = yhi - ylo
            zlen = zhi - zlo
            alpha = beta = gamma = 90.0
        ts.dimensions = xlen, ylen, zlen, alpha, beta, gamma

        attrs = header[8].split()[2:]
        column_of = {name: index for index, name in enumerate(attrs)}
        conventions = {}
        for name, columns in self._coordtype_column_names.items():
            if all(column in column_of for column in columns):
                conventions[name] = [column_of[column] for column in columns]
        if self._unwrap:
            if not all(flag in column_of for flag in ("ix", "iy", "iz")):
                raise ValueError("Trajectory must have image flag in order to unwrap.")
            image_cols = [column_of[flag] for flag in ("ix", "iy", "iz")]
        self._has_vels = all(name in column_of for name in ("vx", "vy", "vz"))
        if self._has_vels:
            ts.has_velocities = True
        self._has_forces = all(name in column_of for name in ("fx", "fy", "fz"))
        if self._has_forces:
            ts.has_forces = True
        if self.lammps_coordinate_convention == "auto":
            if not conventions:
                raise ValueError("No coordinate information detected")
            self.lammps_coordinate_convention = list(conventions)[0]
        elif self.lammps_coordinate_convention not in conventions:
            raise ValueError(
                f"No coordinates following convention {self.lammps_coordinate_convention} "
                "found in timestep"
            )
        coord_cols = list(conventions[self.lammps_coordinate_convention])
        if self._unwrap:
            coord_cols.extend(image_cols)
        ids = "id" in column_of
        if self._additional_columns is True:
            additional_keys = list(set(attrs).difference(self._parsable_columns))
        elif self._additional_columns:
            if not all(key in attrs for key in self._additional_columns):
                warnings.warn(
                    "Some of the additional columns are not present in the file, they will be ignored"
                )
            additional_keys = [key for key in self._additional_columns if key in attrs]
        else:
            additional_keys = []

        # One parse of every needed column, in file order.
        needed = list(coord_cols)
        if ids:
            needed.append(column_of["id"])
        if self._has_vels:
            needed += [column_of[name] for name in ("vx", "vy", "vz")]
        if self._has_forces:
            needed += [column_of[name] for name in ("fx", "fy", "fz")]
        needed += [column_of[key] for key in additional_keys]
        wanted = np.unique(np.asarray(needed, dtype=np.int64))
        slot = {int(column): index for index, column in enumerate(wanted)}
        table = np.empty((self.n_atoms, wanted.size), dtype=np.float64)
        inexact = np.empty((table.size, 4), dtype=np.int64)
        short_row, n_inexact = _parse_atom_block(
            np.frombuffer(raw, dtype=np.uint8), breaks[-1] + 1, self.n_atoms, wanted, table,
            inexact, _EXACT_POWERS,
        )
        if short_row >= 0:
            raise ValueError(
                f"atom line {short_row + 1} of frame {ts.frame} in {self.filename} has "
                f"fewer than {int(wanted[-1]) + 1} columns"
            )
        for row, column, token_start, token_stop in inexact[:n_inexact]:
            table[row, column] = float(raw[token_start:token_stop])

        def columns(indices):
            return table[:, [slot[int(index)] for index in indices]]

        indices = columns([column_of["id"]])[:, 0].astype(int) if ids else np.zeros(self.n_atoms, dtype=int)
        coords = columns(coord_cols).astype(np.float32)
        if self._unwrap:
            images = coords[:, 3:]
            coords = coords[:, :3]
            coords += images * ts.dimensions[:3]
        ts.positions[:] = coords[:, :3]
        if self._has_vels:
            ts.velocities[:] = columns([column_of[name] for name in ("vx", "vy", "vz")])
        if self._has_forces:
            ts.forces[:] = columns([column_of[name] for name in ("fx", "fy", "fz")])
        for key in additional_keys:
            ts.data[key] = columns([column_of[key]])[:, 0].copy()

        order = np.argsort(indices)
        ts.positions = ts.positions[order]
        if self._has_vels:
            ts.velocities = ts.velocities[order]
        if self._has_forces:
            ts.forces = ts.forces[order]
        for key in additional_keys:
            ts.data[key] = ts.data[key][order]
        if self.lammps_coordinate_convention.startswith("scaled"):
            ts.positions = distances.transform_StoR(ts.positions, ts.dimensions)
        ts.positions -= np.array([xlo, ylo, zlo])[None, :]
        return ts


__all__ = ["LammpsDumpReader", "dump_atom_counts", "dump_frame_offsets"]
