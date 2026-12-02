# Production pipelines

Three worked examples, one per physical system. Each directory holds the
`.acg` configs of every stage and a `pipeline.yaml` that lists the stages in
order (`needs`), their exact commands, their scientific contracts, and the
acceptance gates.

| Pipeline | Stages | Methods |
|---|---|---|
| `mt_14pf_dimer/` | per-subunit mapping → dimer map → 40-site trajmap → HeteroENM sweep → harmonic replica MD → RMSF validation | ED-CG, KMC-CG, `acg-trajmap`, HeteroENM |
| `water_1site/` | inverse Boltzmann → IBI | IB, IBI |
| `dppc_10site/` | AA trajmap + optimal force map → FM → REM → VP growth → CD-REM, with an IB/IBI stress branch | trajmap, FM, REM, VP growth, CD-REM, IB/IBI |

## Source data

The configs read their inputs from a `data/` directory at the repository
root. Those source data are not part of this repository yet; they will be
published separately, and this file will say where. Until then the pipeline
tests (`tests/test_pipeline_manifests.py`, `tests/test_dppc_*.py`, one test in
`tests/test_ibi_workflow.py`) skip themselves.

The expected layout:

```text
data/
  catalog.yaml                         # systems -> manifest + pipeline
  mt_14pf_aa/
    manifest.yaml
    topology/gdp_{g01,g02,m01,m02}.pdb               # tubulin monomers (beta g01/m01, alpha g02/m02)
    trajectories/monomer_aligned/gdp_{g01,g02,m01,m02}.xtc  # rigidly aligned AA monomer MD
    trajectories/dimer/GDP_1dimer_md_avgfit_{topo.pdb,traj.xtc}  # AA heterodimer MD, fitted onto its average
  water_1site/
    manifest.yaml
    topology/system.data               # 512 one-site waters (type SL)
    trajectories/reference.lammpstrj   # reference CG trajectory
    lammps/in.ibi.lmp                  # sampling input
    lammps/water.settings              # zero SL-SL table on the 1.8-7.005 A grid
  dppc_10site/
    manifest.yaml
    aa/NVT.tpr, aa/NVT.trr             # AA DPPC bilayer (4608 lipids), positions and forces
    mapping/dppc_10site.yaml           # 10-site mapping
    lammps/in.rem.lmp, in.cdrem.xz.lmp, in.cdrem.zbx.lmp
```

Each `manifest.yaml` records the atom counts, frame counts, site types and
grids that `scripts/validate_pipeline_inputs.py` checks before the first
stage.

## Running a pipeline

1. Put the source data under `data/` as above (or edit the input paths in the
   configs). Relative paths in a config resolve against the config file.
2. Choose a run id and replace `REPLACE` in the configs; every output then
   goes under `experiments/prod/<system>_<run id>/`. Copying the configs into
   the run directory first keeps the originals clean.
3. Run the stages in `pipeline.yaml` order. In the commands, `RUN_ROOT` is the
   run directory, `CONFIG` each listed config, and `SOLVER` each of
   `ed`, `kmc` (MT pipeline only).
4. Adapt the machine settings: `[scheduler] mpirun_path` (the configs carry a
   Midway3 path), `[sampling] ncores`, `engine_command = lmp`, and the MPI
   rank counts in `resources`. Launch the MPI stages with `mpirun -np N acg-...`;
   set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
   `NUMBA_NUM_THREADS` to the cores per rank.

Helper scripts named by the stages: `scripts/validate_pipeline_inputs.py`
(source checks), `scripts/materialize_dppc_forcefield.py` (DPPC system
directories between stages), `scripts/run_henm_replicas.py` and
`scripts/validate_henm_rmsf.py` (HeteroENM replica MD and RMSF gate).

## Status

None of the three has passed its production acceptance yet.

- `mt_14pf_dimer`: mappings, trajmap and the HeteroENM sweep (25-50 A, ED and
  KMC) run; the 2 ns replica RMSF gate is to be rerun on the current
  average-structure networks.
- `water_1site`: IB and two IBI epochs ran with LAMMPS (smoke); the full IBI
  run to the convergence gates in `pipeline.yaml` is pending.
- `dppc_10site`: every stage config parses and its inputs validate; the
  production chain (200 REM epochs, VP growth, 50 CD-REM epochs) is pending.
