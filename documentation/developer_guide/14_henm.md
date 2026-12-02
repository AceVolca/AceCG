# 14 HeteroENM Developer Reference

*Updated: 2026-12-02.*

> This chapter covers heterogeneous elastic-network fitting (`acg-henm`).
> The CG trajectory it reads usually comes from TrajMap
> ([12_trajmap.md](12_trajmap.md)) applied to an ED-CG or KMC-CG mapping
> ([13_mapping.md](13_mapping.md)).

HeteroENM (Lyman, Pfaendtner & Voth 2008) fits one harmonic spring per pair of
CG sites within a cutoff so that the network's thermal fluctuation of every
edge length matches the CG trajectory's. `acg-henm` sweeps a list of cutoffs
from one read of the trajectory and exports every network as an ordinary AceCG
`Forcefield` and LAMMPS bundle. It is a one-shot analysis, not a
`BaseWorkflow` subclass.

## Core ownership

| File | Responsibility |
|---|---|
| `workflows/henm.py` | `HeteroENMWorkflow`, `acg-henm`: reference pass, cutoffs dealt over the ranks, export on rank 0 |
| `configs/henm_config.py` | `[henm_input]` / `[henm_fit]` / `[henm_output]`, `HeteroENMSettings`, and the parser |
| `compute/henm.py` | Reference pass (`henm_reference_moments`, `procrustes_average`), `HeteroENMReference` and its `.npz` I/O, and the linear algebra of the fit (Hessian, grounded coordinates, covariance, edge variances, site RMSF) |
| `solvers/henm.py` | `fit_hetero_enm()` (projected Newton on log k) and `hetero_enm_forcefield()` |
| `topology/neighbor.py` | `neighbor_pairs()`, the FastNS pair search used for candidate pairs and edges |
| `io/lammps_dump.py` | `LammpsDumpReader`, the fast reader behind every LAMMPS text dump |
| `analysis/henm_validation.py` | Per-component aligned RMSF and the cutoff-selection gate |
| `scripts/run_henm_replicas.py`, `scripts/validate_henm_rmsf.py` | Harmonic replica MD of the fitted networks and their RMSF validation against the CG trajectory |

## Reference pass

The reference is the average structure of the rigidly aligned trajectory and,
for every candidate pair, the variance of its distance. The frames are read
once through `MPITrajReader`:

1. One neighbor search on `reference_frame` (the first selected frame by
   default) at the largest cutoff plus `skin` gives the candidate pairs.
2. As each frame is read, a numba kernel accumulates every candidate's
   distance moments, shifted by its reference-frame length for precision.
   Distances do not depend on the alignment.
3. Each rank keeps its frames in memory, and the average structure is the
   generalized Procrustes average: every sweep Kabsch-aligns each frame onto
   the current average and averages again (one numba sweep and one Allreduce
   per sweep) until the average moves by less than 1e-6 A RMS. The result
   does not depend on `reference_frame`; a protein dimer converges in about
   four sweeps.
4. A cutoff's edges are the pairs within it in the average structure. A
   second neighbor search on the average checks that every such pair was a
   candidate; if not, the error names the skin needed. A trajectory that
   drifts far from its average needs a wider skin or a `reference_frame` near
   the middle.

A frame with non-finite coordinates is an error on every rank.

## Fit

Rest lengths are the average-structure distances, so the average structure
is the zero-force minimum for every set of springs and the geometry never
changes. (OpenMSCG uses the mean pair distances instead, which no structure
realizes, and re-minimizes the geometry every iteration; that network energy
has several minima and its fit depends on the starting springs.)

At the fixed geometry the Hessian's null space does not depend on the
springs. A pivoted Cholesky (LAPACK `pstrf`) of the first Hessian picks the
coordinates to ground once, and every covariance is one `potrf + potri` of
the remaining positive definite block; its edge variances equal those of
`kBT H^+`. The springs solve `v_e = t_e` (model and reference edge variances)
inside `[minimum_spring, maximum_spring]`: the KKT conditions of a strictly
convex problem, so the fit is unique. Projected Newton on `log k` uses the
analytic sensitivity `d v_e / d k_f = -(u_e^T C u_f)^2 / kBT`; no spring
changes by more than `max_spring_ratio` per step, and the step is
Armijo-backtracked on the convex objective. Springs pinned at a bound with
outward mismatch are excluded from convergence and counted. The result also
reports why the fit stopped, its floppy modes, and sites with fewer than
three edges.

The network follows the OpenMSCG convention: one molecule whose every site is
its own type, so every edge is its own `InteractionKey.bond("CGi", "CGj")`
and LAMMPS bond type.

## Config

```ini
[henm_input]
trajectory_files  = ["cg.xtc"]        # one logical trajectory, in segments
topology          = cg.data           # optional; supplies per-site masses
trajectory_format = XTC
topology_format   = DATA
temperature       = 310.0
cutoffs           = [25.0, 30.0, 35.0]  # unique, increasing (A)
reference_frame   =                   # neighbor-search frame; first selected by default
skin              = 15.0              # neighbor-search margin (A)

[henm_fit]
initial_spring        = 2.0
minimum_spring        = 0.002
maximum_spring        = 2000.0
max_iterations        = 200
fluctuation_tolerance = 1e-6          # relative, on every free edge
max_spring_ratio      = 10.0

[henm_output]
output_dir   = results/henm
default_mass = 1.0                    # per-site mass when no topology is given
restart_root =                        # earlier run whose springs seed the fit
```

The trajectory must be whole (no periodic wrapping). Run with
`acg-henm CONFIG [--no-mpi] [--section.field value]`.

## Outputs

One `cutoff_<c>A/` per cutoff:

- `reference.npz`: edges, average structure, rest lengths, distance
  fluctuations, frame count, temperature (`load_henm_reference`).
- `result.npz`: springs, matched fluctuations, predicted site RMSF, pins,
  mismatch history, termination, iterations, fit seconds, nullity, floppy
  modes.
- `henm.data` + `henm.settings`: the LAMMPS data file (average structure, one
  bond type per edge) and `bond_style harmonic` coefficients. LAMMPS writes
  `E = K (r - r0)^2`, so `K` is half the fitted spring.

## Parallelism and performance

Under `mpirun` the frames are split over the ranks for the reference pass
and the cutoffs are dealt round-robin for the fits. Each fit is LAPACK- and
numba-threaded: set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` to the cores per rank. Memory per
rank is the free-edge Newton system, `edges^2 x 8` bytes, plus the held
frames, `frames x sites x 12` bytes over all ranks.

Measured on Intel Xeon Gold 6448Y nodes:

- 40-site tubulin dimer, 1082 frames, six cutoffs: 2.4 s wall serial; every
  fit converges in 17-25 Newton iterations (about 0.1 s each).
- 4480-site microtubule, 40,001 frames: reference pass 16 s on 16 ranks;
  the 35 A fit (51k edges) takes 1500 s on 16 threads with a 28 GB peak, and
  50 A needs about 126 GB.

## Tests

`tests/test_henm_kernels.py` covers the reference pass (Procrustes fixed
point, start independence, proper rotations, skin check), the Hessian and
covariance kernels, uniqueness of the fit, and the tubulin-dimer references
in `tests/test_data/henm_tubulin_dimer/`. `tests/test_henm_workflow.py` covers
the CLI, export, restart, and MPI runs against serial ones.
`tests/test_lammps_dump.py` checks the dump reader bitwise against
MDAnalysis.
