#!/usr/bin/env python3
"""Materialize the DPPC system directories (LAMMPS inputs, settings, tables) in one run tree.

Each sampling stage reads one self-contained directory: its LAMMPS input(s)
include ``system.settings``, which sits beside them with every table it names.
``system.forcefield_path`` points at that ``system.settings``, so the bundle a
workflow writes each epoch replaces it under the same name in the replica.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from AceCG.io.logger import read_scalar_log


def _fresh_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _copy_tables(source: Path, destination: Path) -> None:
    tables = sorted(source.rglob("*.table"))
    if not tables:
        raise FileNotFoundError(f"no .table files found below {source}")
    for table in tables:
        target = destination / table.name
        if target.exists():
            raise FileExistsError(f"duplicate table destination: {target.name}")
        shutil.copy2(table, target)


def initialize_rem(tables: Path, template: Path, inputs: list[Path], output: Path) -> None:
    _fresh_directory(output)
    _copy_tables(tables, output)
    shutil.copy2(template, output / "system.settings")
    for lammps_input in inputs:
        shutil.copy2(lammps_input, output / lammps_input.name)


def select_rem(training_root: Path, output: Path) -> None:
    """Copy the sampled forcefield of the epoch with the smallest REM gradient.

    The gradient of epoch N is measured on the forcefield sampled in that epoch,
    ``iter_N/ff/`` (LAMMPS bundle plus ``forcefield_snapshot.pkl``); the ties go
    to the earliest epoch.
    """
    gradient_norms = read_scalar_log(training_root / "scalars.tsv", "REM/grad_norm")
    if not gradient_norms:
        raise FileNotFoundError(f"no REM/grad_norm entries in {training_root / 'scalars.tsv'}")
    epoch = min(gradient_norms, key=lambda step: (gradient_norms[step], step))
    sampled = training_root / f"iter_{epoch:04d}" / "ff"
    _fresh_directory(output)
    for source in sorted(sampled.rglob("*")):
        if not source.is_file() or source.name in {"workflow_checkpoint.pkl", "optimizer_snapshot.pkl"}:
            continue
        target = output / source.relative_to(sampled)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (output / "selection.txt").write_text(
        f"epoch {epoch} REM/grad_norm {gradient_norms[epoch]:.17g} from {sampled.resolve()}\n",
        encoding="utf-8",
    )


def initialize_cdrem(
    baseline: Path, latent: Path, template: Path, inputs: list[Path], output: Path
) -> None:
    _fresh_directory(output)
    _copy_tables(baseline, output)
    _copy_tables(latent, output)
    latent_settings = latent / "latent.settings"
    if not latent_settings.exists():
        raise FileNotFoundError(f"missing VP latent settings: {latent_settings}")
    shutil.copy2(latent_settings, output / "latent.settings")
    shutil.copy2(template, output / "system.settings")
    for lammps_input in inputs:
        shutil.copy2(lammps_input, output / lammps_input.name)


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    rem = subparsers.add_parser("init-rem")
    rem.add_argument("--tables", type=Path, required=True)
    rem.add_argument("--template", type=Path, required=True)
    rem.add_argument("--lammps-input", type=Path, nargs="+", required=True)
    rem.add_argument("--output", type=Path, required=True)

    select = subparsers.add_parser("select-rem")
    select.add_argument("--training-root", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)

    cdrem = subparsers.add_parser("init-cdrem")
    cdrem.add_argument("--baseline", type=Path, required=True)
    cdrem.add_argument("--latent", type=Path, required=True)
    cdrem.add_argument("--template", type=Path, required=True)
    cdrem.add_argument("--lammps-input", type=Path, nargs="+", required=True)
    cdrem.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "init-rem":
        initialize_rem(args.tables, args.template, args.lammps_input, args.output)
    elif args.command == "select-rem":
        select_rem(args.training_root, args.output)
    else:
        initialize_cdrem(args.baseline, args.latent, args.template, args.lammps_input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
