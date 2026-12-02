#!/usr/bin/env python3
"""Run independent harmonic-network replicas (one per seed) for a cutoff sweep.

Each candidate directory written by ``acg-henm`` holds ``henm.data``,
``henm.settings``, ``reference.npz`` and ``result.npz``. Every replica gets a
copy of the network plus an ``in.henm.lmp`` written here: bonds only, a
Langevin thermostat at the fit temperature, 2 fs steps, 0.2 ns equilibration,
2 ns production dumped every 1 ps as unwrapped coordinates (``xu yu zu``), and
linear plus angular momentum removed per connected component. Shorter runs
(smoke tests) override the step counts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import socket
import subprocess
from pathlib import Path

from AceCG.compute.henm import connected_components, load_henm_reference


# 2 fs steps: 0.2 ns equilibration, 2 ns production, one frame per ps.
EQUILIBRATION_STEPS = 100000
PRODUCTION_STEPS = 1000000
DUMP_EVERY = 500


def _replica_input(
    candidate: Path,
    equilibration_steps: int = EQUILIBRATION_STEPS,
    production_steps: int = PRODUCTION_STEPS,
) -> str:
    """LAMMPS input for one bonds-only replica of a fitted network."""
    network = load_henm_reference(candidate / "reference.npz")
    temperature = network.temperature
    components = connected_components(network.n_sites, network.edges)
    lines = [
        "units real",
        "atom_style full",
        "read_data henm.data",
        "include henm.settings",
        "pair_style zero 60.0",
        "pair_coeff * *",
        "neighbor 3.0 bin",
        "neigh_modify every 1 delay 0 check yes",
    ]
    for index, component in enumerate(components, start=1):
        atom_ids = " ".join(str(int(site) + 1) for site in component)
        lines.append(f"group component_{index} id {atom_ids}")
    lines.extend(
        [
            "timestep 2.0",
            f"velocity all create {temperature:g} ${{SEED}} mom yes rot yes dist gaussian",
            "fix integrate all nve",
            f"fix thermostat all langevin {temperature:g} {temperature:g} 1000.0 ${{SEED}} zero yes",
        ]
    )
    for index in range(1, len(components) + 1):
        lines.append(
            f"fix remove_momentum_{index} component_{index} momentum 500 linear 1 1 1 angular"
        )
    lines.extend(
        [
            "thermo 5000",
            "thermo_style custom step temp pe ke etotal press",
            f"run {equilibration_steps}",
            "reset_timestep 0",
            # Unwrapped: a network drifting across the box stays whole in the dump.
            f"dump production all custom {DUMP_EVERY} production.lammpstrj id type xu yu zu",
            "dump_modify production sort id",
            f"run {production_steps}",
            "write_data final.data",
        ]
    )
    return "\n".join(lines) + "\n"


def _stage(candidate: Path, replica: Path, equilibration_steps: int, production_steps: int) -> None:
    if replica.exists() and any(replica.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty replica: {replica}")
    replica.mkdir(parents=True, exist_ok=True)
    for name in ("henm.data", "henm.settings"):
        shutil.copy2(candidate / name, replica / name)
    (replica / "in.henm.lmp").write_text(
        _replica_input(candidate, equilibration_steps, production_steps), encoding="utf-8"
    )


def _run(replica: Path, engine: str, seed: int) -> Path:
    stdout_path = replica / "lammps.stdout"
    stderr_path = replica / "lammps.stderr"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(
            [engine, "-var", "SEED", str(seed), "-in", "in.henm.lmp"],
            cwd=replica,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    trajectory = replica / "production.lammpstrj"
    if completed.returncode != 0 or not trajectory.exists():
        raise RuntimeError(
            f"HeteroENM replica failed in {replica}; return code {completed.returncode}"
        )
    return trajectory


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--henm-root", type=Path, required=True)
    parser.add_argument("--cutoffs", nargs="+", type=float, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--engine", default="lmp")
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--equilibration-steps", type=int, default=EQUILIBRATION_STEPS)
    parser.add_argument("--production-steps", type=int, default=PRODUCTION_STEPS)
    args = parser.parse_args()
    if "login" in socket.gethostname().lower():
        raise RuntimeError("HeteroENM replica MD must run on an allocated compute node")
    jobs = []
    for cutoff in sorted(set(args.cutoffs)):
        candidate = args.henm_root / f"cutoff_{cutoff:g}A"
        for index, seed in enumerate(args.seeds, start=1):
            replica = candidate / f"replica_{index}"
            _stage(candidate, replica, args.equilibration_steps, args.production_steps)
            jobs.append((replica, seed))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        futures = [pool.submit(_run, replica, args.engine, seed) for replica, seed in jobs]
        for future in concurrent.futures.as_completed(futures):
            print(f"finished {future.result()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
