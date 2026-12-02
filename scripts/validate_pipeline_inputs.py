#!/usr/bin/env python3
"""Read and semantically validate one production pipeline's durable inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import yaml

from AceCG.topology.cgmap import load_cgmap_spec


ROOT = Path(__file__).resolve().parents[1]


def _asset(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(path)
    stat = path.stat()
    return {
        "path": str(path.relative_to(ROOT)),
        "resolved": str(path.resolve()),
        "storage": "relative_symlink" if path.is_symlink() else "copy",
        "bytes": stat.st_size,
        "mtime": stat.st_mtime,
    }


def _validate_mt(pipeline: dict) -> dict[str, object]:
    root = ROOT / "data" / "mt_14pf_aa"
    records = {}
    proteins = {}
    for subunit in pipeline["subunits"].values():
        signatures = []
        for member in subunit["monomers"]:
            topology = root / "topology" / f"{member}.pdb"
            raw = root / "trajectories" / "monomer_raw" / f"{member}.xtc"
            aligned = root / "trajectories" / "monomer_aligned" / f"{member}.xtc"
            raw_u = mda.Universe(str(topology), str(raw))
            aligned_u = mda.Universe(str(topology), str(aligned))
            ca = raw_u.select_atoms("protein and name CA")
            signatures.append(tuple(zip(ca.resnames.tolist(), ca.resids.tolist())))
            if raw_u.atoms.n_atoms != aligned_u.atoms.n_atoms:
                raise ValueError(f"{member}: raw/aligned atom counts differ")
            if len(raw_u.trajectory) != len(aligned_u.trajectory):
                raise ValueError(f"{member}: raw/aligned frame counts differ")
            if len(raw_u.trajectory) != 4009:
                raise ValueError(f"{member}: expected 4009 frames")
            if ca.n_atoms < 20:
                raise ValueError(f"{member}: fewer than 20 protein C-alpha atoms")
            proteins[member] = raw_u.select_atoms("protein")
            records[member] = {
                "topology": _asset(topology),
                "raw_trajectory": _asset(raw),
                "aligned_trajectory": _asset(aligned),
                "atoms": raw_u.atoms.n_atoms,
                "frames": len(raw_u.trajectory),
                "ca_sites": ca.n_atoms,
            }
        if len(set(signatures)) != 1:
            raise ValueError(f"{subunit['monomers']}: C-alpha residue identities differ")

    # The dimer mapping places each subunit map at its declared atom offset, so
    # the dimer atoms from that offset must be the subunit's protein atoms in
    # order (hydrogen names differ between PDB conventions and are not compared).
    dimer_topology = root / "trajectories" / "dimer" / "GDP_1dimer_md_avgfit_topo.pdb"
    dimer_trajectory = root / "trajectories" / "dimer" / "GDP_1dimer_md_avgfit_traj.xtc"
    dimer = mda.Universe(str(dimer_topology))
    for subunit in pipeline["subunits"].values():
        protein = proteins[subunit["dimer_monomer"]]
        offset = int(subunit["dimer_atom_offset"])
        block = dimer.atoms[offset:offset + protein.n_atoms]
        heavy = protein.types != "H"
        if not (
            block.n_atoms == protein.n_atoms
            and np.array_equal(block.resnames, protein.resnames)
            and np.array_equal(block.resids, protein.resids)
            and np.array_equal(block.names[heavy], protein.names[heavy])
        ):
            raise ValueError(
                f"dimer atoms from offset {offset} are not the {subunit['dimer_monomer']} protein"
            )
    trajectory_atoms = mda.coordinates.XTC.XTCReader.parse_n_atoms(str(dimer_trajectory))
    if trajectory_atoms != dimer.atoms.n_atoms:
        raise ValueError(
            f"dimer trajectory has {trajectory_atoms} atoms, topology has {dimer.atoms.n_atoms}"
        )
    return {
        "members": records,
        "dimer": {
            "topology": _asset(dimer_topology),
            "trajectory": _asset(dimer_trajectory),
            "atoms": dimer.atoms.n_atoms,
        },
    }


def _validate_water(pipeline: dict) -> dict[str, object]:
    topology = ROOT / "data" / "water_1site" / "topology" / "system.data"
    trajectory = ROOT / "data" / "water_1site" / "trajectories" / "reference.lammpstrj"
    universe = mda.Universe(
        str(topology),
        str(trajectory),
        topology_format="DATA",
        format="LAMMPSDUMP",
    )
    if universe.atoms.n_atoms != 512:
        raise ValueError(f"water reference has {universe.atoms.n_atoms} sites, expected 512")
    universe.trajectory[0]
    if not np.all(np.isfinite(universe.atoms.positions)):
        raise ValueError("water reference first frame contains non-finite coordinates")
    if universe.dimensions is None or not np.all(np.isfinite(universe.dimensions[:3])):
        raise ValueError("water reference first frame has no finite box")
    return {
        "topology": _asset(topology),
        "reference_trajectory": _asset(trajectory),
        "sites": universe.atoms.n_atoms,
        "frames": len(universe.trajectory),
        "box_angstrom": universe.dimensions[:3].tolist(),
    }


def _validate_dppc(pipeline: dict) -> dict[str, object]:
    topology = ROOT / "data" / "dppc_10site" / "aa" / "NVT.tpr"
    trajectory = ROOT / "data" / "dppc_10site" / "aa" / "NVT.trr"
    universe = mda.Universe(str(topology), str(trajectory))
    if universe.atoms.n_atoms != 1_194_360:
        raise ValueError(
            f"DPPC AA topology has {universe.atoms.n_atoms} atoms, expected 1194360"
        )
    if len(universe.trajectory) != 2001:
        raise ValueError(f"DPPC AA trajectory has {len(universe.trajectory)} frames, expected 2001")
    universe.trajectory[0]
    try:
        forces = np.asarray(universe.atoms.forces)
    except (AttributeError, mda.exceptions.NoDataError) as exc:
        raise ValueError("DPPC TRR first frame does not carry forces") from exc
    if forces.shape != (1_194_360, 3) or not np.all(np.isfinite(forces)):
        raise ValueError("DPPC TRR first-frame forces have invalid shape or values")
    mapping_path = ROOT / "data" / "dppc_10site" / "mapping" / "dppc_10site.yaml"
    mapping = load_cgmap_spec(mapping_path)
    if (mapping.n_sites, mapping.n_mol, mapping.n_types) != (46_080, 4_608, 7):
        raise ValueError("DPPC compiled mapping does not have the 46080/4608/7 contract")
    return {
        "topology": _asset(topology),
        "trajectory": _asset(trajectory),
        "mapping": _asset(mapping_path),
        "aa_atoms": universe.atoms.n_atoms,
        "frames": len(universe.trajectory),
        "cg_sites": mapping.n_sites,
        "molecules": mapping.n_mol,
        "site_types": list(mapping.type_names),
        "first_frame_forces_finite": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pipeline_path = args.pipeline.resolve()
    pipeline = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    system = str(pipeline["system"])
    validators = {
        "mt_14pf_aa": _validate_mt,
        "water_1site": _validate_water,
        "dppc_10site": _validate_dppc,
    }
    if system not in validators:
        raise ValueError(f"no source validator for pipeline system {system!r}")
    payload = {
        "schema_version": "acecg.pipeline_source_validation.v1",
        "system": system,
        "pipeline": str(pipeline_path),
        "status": "passed",
        "observations": validators[system](pipeline),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
