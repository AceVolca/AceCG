# 11 I/O Utilities Developer Reference

*Updated: 2026-08-11.*

> This chapter covers generic I/O utilities only. VP-specific `latent.settings` and table generation are documented in [10_vp_grower.md](10_vp_grower.md); `io/trajmap.py` and `io/force_operator.py` are documented in [12_trajmap.md](12_trajmap.md).

In the active repo, `AceCG.io` owns three categories of functionality:

- trajectory / frame extraction
- forcefield / table / coordinate serialization
- lightweight helpers such as screen logging

It does not own trainer semantics, workflow training loops, or compute reducer math.

---

## Core Modules

| File | Responsibility |
|---|---|
| `io/trajectory.py` | Trajectory splitting, random frame reading, one-pass frame iteration |
| `io/forcefield.py` | LAMMPS forcefield / mask I/O |
| `io/coordinates.py` | Periodic-box helpers: box classification, minimum image, wrapping |
| `io/coordinates_writers.py` | `.gro` / `.pdb` / LAMMPS `.data` writing |
| `io/tables.py` | Canonical table-section I/O and FM table-set export |
| `io/lammps_input.py` | Shared LAMMPS input-file lexer and literal include resolver |
| `io/logger.py` | Screen logging and formatted timestamps |

---

## Trajectory API

The most important trajectory entry points are standalone functions in `trajectory.py`, not workflow helpers.

| Function | Purpose |
|---|---|
| `iter_frames(universe, ...)` | Canonical one-pass frame iterator for compute runtime and VP grower |
| `MPITrajReader` | Rank-0 scan, broadcast plan, per-rank slices; keeps each rank's Universe for later passes until `close()` |
| `lammps_dump.LammpsDumpReader` | AceCG's LAMMPS text-dump reader behind `open_universe` (MDAnalysis semantics, memory-mapped offsets, compiled parser) |
| `lammps_dump.dump_frame_offsets(path)` | Byte offset of every frame of a dump, one memory-mapped search |
| `read_lammpstrj_frames(path, frame_ids, ...)` | Random-access read for explicit frame-id lists |
| `count_lammpstrj_frames_and_atoms(path)` | Frame count and constant atom count from the offset search |
| `split_lammpstrj(...)` | Text-parser-based splitting for large trajectories |
| `split_lammpstrj_mdanalysis(...)` | MDAnalysis-based splitting path |

Developer contract:

- `iter_frames()` is a first-class compute-layer entry point and yields `FrameRecord` mappings (`frame_id`, `positions`, `box`, optional `forces`, `velocities`, time fields).
- Explicit `frame_ids` override `start/end/every`.
- Whether forces are read is controlled by `include_forces` and by whether the trajectory contains force columns.

---

## Forcefield I/O

`io/forcefield.py` bridges runtime `Forcefield` objects and LAMMPS settings files.

| Function | Purpose |
|---|---|
| `ReadLmpFFMask()` | Parse authored forcefield mask files |
| `ReadLmpFFBounds()` | Parse authored parameter-bound files |
| `ReadLmpFF()` | Read a `Forcefield` from LAMMPS-style settings |
| `WriteLmpFF()` | Write the current `Forcefield` to new settings / table files |
| `resolve_source_table_entries()` | Resolve original table tokens and table names for FM source-table paths |

`ReadLmpFF()` has two important conventions:

- if `topology_arrays` is provided, bond/angle type ids are restored to canonical `InteractionKey` values
- `table` styles are not retained as raw tables; they are fitted into runtime potentials according to `table_fit`

`ReadLmpFFMask()` and `ReadLmpFFBounds()` require `topology_arrays`. Numeric
bonded coefficient entries such as `bond_coeff 4 ...` and `angle_coeff 7 ...`
are LAMMPS 1-based type ids; the readers translate them through the topology
maps into canonical interaction keys after configured type aliases are applied.
The returned specs therefore contain keys such as `bond:HG:VP`, not `bond:4`.
Both readers use the shared `io.lammps_input` tokenizer, so comments are
removed, continuation lines are joined, and literal `include` directives are
expanded before coefficient parsing.

`WriteLmpFF()` is the corresponding write side:

- non-table terms are written by filling parameters back into settings
- table terms regenerate only their selected sections while preserving sibling
  sections, section order, metadata, and source grids
- relative table tokens are resolved from the source settings directory for
  reads and the destination settings directory for writes; absolute tokens
  remain absolute
- every complete table and the settings file are staged before publication;
  tables are replaced in deterministic path order and settings are replaced
  last

It is therefore the canonical output path for workflow-exported runtime
forcefield bundles. This is a validation-and-publication ordering guarantee,
not a multi-file atomic transaction: an operating-system failure during final
replacement is exposed and is not rolled back.

---

## Coordinate Construction and `.data` Writing

Important high-level entry points:

| Function | Purpose |
|---|---|
| `write_lammps_data()` | Write LAMMPS data files with optional bonds / angles / dihedrals |
| `write_gro()` / `write_pdb()` | Lightweight structure-file writing |

AA-to-CG mapping is the TrajMap transformation (`topology.cgmap.CGMapSpec` plus
the `compute.cgmap.CGMapper` frame kernel; see `12_trajmap.md`).

`write_lammps_data()` is the lower-level writer. It currently supports:

- `atomic` / `full` atom styles
- optional bonds / angles / dihedrals and their type ids
- triclinic boxes
- image flags and wrapped coordinates

When coordinates, type ids, and topology arrays are already available, call `write_lammps_data()` directly.

---

## Table I/O

`io/tables.py` supports forcefield I/O, FM table export, and table-file comparison.

Important functions:

| Function | Purpose |
|---|---|
| `parse_lammps_table()` | Low-level table parser |
| `write_lammps_table()` | Low-level table writer |
| `build_forcefield_tables()` | Build in-memory payload from FM runtime spec plus `Forcefield` |
| `export_tables()` | Write a full FM table set to a directory and return a manifest |
| `compare_table_files()` | Compare reference and candidate table files |

`parse_lammps_table()` delegates to the same strict, keyword-aware section
parser used by forcefield writing. Inputs require a named section header, one
valid `N`, exactly that many finite rows with consistent widths, and strictly
increasing coordinates; duplicate keywords and the former headerless numeric
fallback are rejected. Radian-to-degree conversion is applied only when the
selected keyword is explicitly declared as a dihedral table.

For workflow code, the usual high-level entry point is `export_tables()`.
`parse_lammps_table()` and `write_lammps_table()` are lower-level building
blocks. Pair-force capping during `WriteLmpFF()` is performed in memory before
one potential integration and one complete-section serialization; there is no
second parse-and-rewrite owner.

---

## Logger

`io/logger.py` is intentionally thin, but almost every workflow / scheduler / compute entry point uses it.

Common symbols:

| Symbol | Purpose |
|---|---|
| `get_screen_logger(name)` | Get a module-level `ScreenLogger` |
| `format_screen_message(...)` | Format messages consistently |
| `user_timestamp()` | User-readable timestamp |

This layer only handles lightweight console logging. It does not own structured event collection or file-log rotation.

---

## Usage Rules

To keep the I/O layer stable, follow these rules:

1. Prefer `iter_frames()` for one-pass runtime code; do not reimplement per-frame reading in workflows.
2. Prefer `WriteLmpFF()` for runtime forcefield export; do not hand-build LAMMPS settings in workflows.
3. Prefer `export_tables()` for FM table export so manifest and filename conventions stay consistent.
4. Keep VP-specific `latent.settings` and VP table builders in the separate [10_vp_grower.md](10_vp_grower.md) pipeline.
