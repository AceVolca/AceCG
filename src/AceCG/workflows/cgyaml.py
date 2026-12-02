"""``acg-cgyaml`` — OpenMSCG's ``cgyaml`` on AceCG's mapping builder.

Same command line and inputs as OpenMSCG's ``cgyaml``, so an existing
``MappingFiles.yaml`` with its ``*_mapping.txt`` bead tables works unchanged::

    acg-cgyaml --aa membrane.gro --mapfile MappingFiles.yaml \\
               --yaml mapping.yaml --cg membrane_CG.gro [--prefix P] [--loop 222]

The index YAML maps each residue name to its bead table (within-residue atom
indices); an optional ``protein`` key names a bead table by protein residue
position, whose beads take every atom of their residues. Writes the mapping
YAML and the CG coordinates of the input frame, with centre-of-mass sites.

Differences from ``cgyaml``, all deliberate:

* Groups follow atom-index contiguity, not residue-name changes, so a residue
  type split by unmapped solvent no longer becomes one group reading solvent
  atoms (see :mod:`AceCG.topology.cgmap_builder`).
* A site split by the periodic boundary is made whole about its first atom
  before its centre of mass is taken; ``cgyaml`` averages the split atoms.
* Protein residue positions index the protein residues for both the site
  atoms and the site types; ``cgyaml`` takes the site-type atoms from all
  residues, which agrees only when the protein comes first.
* Reusing a bead name for a different atom shape is an error, not a silent
  reuse of the first shape.
* ``--smart`` (map undefined protein residues by residue-name match) is not
  ported: its matches depend on table order, and it anchors matched beads on
  the C-alpha while their atom templates start at the residue's first atom.
  ``--loop`` covers repeated chains.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Sequence


from ..compute.cgmap import CGMapper
from ..io.logger import get_screen_logger
from ..io.trajmap import build_cg_universe
from ..topology.cgmap import CGMapSpec, load_mapping_yaml
from ..topology.cgmap_builder import build_cgyaml_mapping, parse_bead_table, write_mapping_yaml


__all__ = ["main"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-cgyaml`` entry point."""
    import MDAnalysis as mda

    parser = argparse.ArgumentParser(
        prog="acg-cgyaml",
        description="Write an OpenMSCG mapping YAML and the mapped CG coordinates "
        "from per-residue bead tables (OpenMSCG cgyaml).",
    )
    parser.add_argument("--dir", default=".", metavar="PATH", help="Working directory; every other path is relative to it.")
    parser.add_argument("--aa", required=True, metavar="FILE", help="AA coordinate file with residue information (.gro, .pdb, ...).")
    parser.add_argument("--mapfile", required=True, metavar="FILE", help="YAML index: residue name (or 'protein') -> bead table file.")
    parser.add_argument("--yaml", default="mapping.yaml", metavar="FILE", help="Output mapping YAML.")
    parser.add_argument("--cg", default="CG.pdb", metavar="FILE", help="Output CG coordinate file; the suffix picks the format.")
    parser.add_argument("--prefix", default="", metavar="STRING", help="Prefix of the protein bead names.")
    parser.add_argument("--loop", type=int, default=-1, metavar="N", help="Residues per repeat of the protein bead table, e.g. per chain of a homomultimer; -1 for none.")
    parser.add_argument("--smart", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-v", "--verbose", action="store_true", help="Report the groups and sites written.")
    args = parser.parse_args(argv)
    if args.smart:
        parser.error(
            "--smart is not supported: residue-name matching of undefined protein "
            "residues is ambiguous and anchors beads inconsistently in cgyaml; give "
            "the whole table, or --loop N for repeated chains."
        )

    logger = get_screen_logger("cgyaml", start_time=time.monotonic())
    work = Path(args.dir)
    universe = mda.Universe(str(work / args.aa))
    index = dict(load_mapping_yaml(work / args.mapfile))
    protein = index.pop("protein", None)
    mapping = build_cgyaml_mapping(
        universe,
        {str(resname): parse_bead_table(work / path) for resname, path in index.items()},
        protein_table=None if protein is None else parse_bead_table(work / protein),
        protein_prefix=args.prefix,
        protein_loop=None if args.loop == -1 else args.loop,
    )
    yaml_path = write_mapping_yaml(mapping, work / args.yaml)

    spec = CGMapSpec.from_mapping(mapping, n_atoms=universe.atoms.n_atoms)
    box = universe.dimensions
    cg = CGMapper(spec, unwrap="bead", wrap=False).map_frame(universe.atoms.positions, box=box)
    protein_atoms = universe.select_atoms("protein").indices
    anchors = [int(group["anchor"]) for group in mapping["system"]]
    resnames = tuple(
        "PRO" if anchor in protein_atoms else str(universe.atoms[anchor].resname)
        for anchor in anchors
    )
    cg_universe = build_cg_universe(spec, resname=resnames)
    cg_universe.atoms.positions = cg.positions
    if box is not None:
        cg_universe.dimensions = box
    cg_path = work / args.cg
    with warnings.catch_warnings():
        # MDAnalysis notes every PDB column the CG universe leaves at its default.
        warnings.filterwarnings("ignore", category=UserWarning, module=r"MDAnalysis\.coordinates")
        cg_universe.atoms.write(str(cg_path))

    if args.verbose:
        for group, resname in zip(mapping["system"], resnames):
            logger.info(
                "group %s: anchor %d, repeat %d, %d site(s) per repeat",
                resname, group["anchor"], group["repeat"], len(group["sites"]),
            )
        logger.info("%d site types, %d sites", spec.n_types, spec.n_sites)
    logger.info("mapping = %s", yaml_path)
    logger.info("cg coordinates = %s", cg_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
