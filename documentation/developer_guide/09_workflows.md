# 09 Workflow Module Developer Reference

*Updated: 2026-12-02.*

> This chapter covers training / orchestration workflows only. VP grower is
> documented separately in [10_vp_grower.md](10_vp_grower.md); TrajMap and
> linear force-mapping are documented separately in
> [12_trajmap.md](12_trajmap.md).

The workflow layer sits above scheduler, trainer, and solver. It connects config, topology, resources, and batch construction. It owns iteration directory layout, checkpoint semantics, task planning, and trainer / solver call timing. It does not own reducer math, MPI broadcast, frame slicing, or table/potential kernels.

---

## Core Files

| File | Responsibility |
|---|---|
| `workflows/base.py` | `BaseWorkflow`, CLI override parser, topology / optimizer / resource builders |
| `workflows/sampling.py` | `SamplingWorkflow`, AA stats, force-field staging, scheduler / sampler construction |
| `workflows/rem.py` | `REMWorkflow` |
| `workflows/cdrem.py` | `CDREMWorkflow` |
| `workflows/cdfm.py` | `CDFMWorkflow` |
| `workflows/fm.py` | `FMWorkflow` |
| `workflows/dsm.py` | `DSMWorkflow` |
| `workflows/ibi.py` | `IBWorkflow` (one-shot inverse Boltzmann) and `IBIWorkflow` |
| `workflows/__init__.py` | Public workflow class exports |
| `workflows/boundary_prior.py` | One-shot endpoint-prior forcefield post-processing CLI |

---

## Layer Boundaries

```text
config + topology + scheduler + trainer/solver
  -> workflow wires these objects together

workflow
  -> plans tasks, writes snapshots, reads post pickles,
     builds batches, calls trainer.step() / solver.solve()

compute / reducers / task_runner
  -> perform one post computation inside a task;
     workflow only consumes the result
```

Workflows should own:

- run directory layout and iteration naming
- task spec assembly
- checkpoint / resume
- trainer / solver selection and batch schema assembly

Workflows should not own:

- direct reducer calls as the main path
- `MPIComputeEngine` internals
- per-frame trajectory accumulation logic
- numerical details of force / energy Jacobians

The reader's two failure collectives are the only shared closure used by
trajectory transformations: root-only stages broadcast an already-formed
outcome, and complete rank-local work reaches consensus before a writer's
explicit gather. They do not turn TrajMap or VP into a workflow hierarchy.

`TrajMapWorkflow` is a thin orchestrator: it resolves inputs, compiles/scans,
runs the optional explicit force-map statistics and fitting stages, and constructs `TrajMapResult`.
The concrete `io.trajmap.map_cg_trajectory()` operation owns TrajMap's local
frame stream, staged topology/segment/artifact writes, count-validated merge,
exact-target publication, and report-last completion record. That record is a
completion boundary, not a claim of atomic multi-file publication.

---

## `BaseWorkflow`

`BaseWorkflow` is the root class for all training workflows. Construction does three things:

- retain trusted programmatic constructor overrides
- create `output_dir`
- build `TopologyArrays` from `system.topology_file`

Important shared helpers:

| Method | Purpose |
|---|---|
| `_run_workflow_cli()` | Shared CLI wrapper for `acg-rem`, `acg-fm`, `acg-dsm`, and related entry points |
| `_build_topology()` | Builds `TopologyArrays` from current config |
| `_build_optimizer()` | Selects optimizer from `training.optimizer` / `training.trainer` |
| `_build_resource_pool()` | Discovers MPI backend and CPU resources from environment and scheduler config |
| `_build_forcefield_mask()` | Compiles `[system] forcefield_mask` into runtime `param_mask` |
| `_build_forcefield()` | Build the runtime `Forcefield` from `system.forcefield_path` via `ReadLmpFF` |
| `_derive_beta()` | `beta = 1/(k_B T)` from `training.temperature`, with `k_B` from `AceCG.units` |
| `_aa_reference_spec()` | One post spec over the `[aa_ref]` trajectories, topology/aliases, and frame window |
| `_run_post()` | Run one MPI post on `self.resource_pool` and load its output pickle |
| `_snapshot_forcefield()` | Write a force-field pickle for MPI post |
| `_write_workflow_checkpoint()` / `_load_workflow_checkpoint()` | Forcefield + optimizer state + workflow RNG, plus `_checkpoint_state()` |
| `scalar_log` | Append-only `scalars.tsv` (`add_scalar(name, value, step)`) for per-epoch scalars |

Important development rule: `BaseWorkflow.run()` remains abstract. Real training loops belong in concrete workflow classes.

Core training CLI overrides use `--section.field value` or
`--section.field=value`. For config-backed invocations they are merged into
the parsed raw sections by `parse_acg_file()` before its one canonical model
build and validation. Duplicate keys keep the final CLI value. Overrides
without a config path are rejected; the configless/no-override fallback and
trusted programmatic `BaseWorkflow(config, **kwargs)` path remain separate.

Trajectory transformations and analyses keep their own config files and do
not subclass `BaseWorkflow`: TrajMap, VP growth, ED/KMC mapping
(`acg-mapopt`, [13_mapping.md](13_mapping.md)), and HeteroENM (`acg-henm`,
[14_henm.md](14_henm.md)). They share one CLI runner,
`_run_transformation_cli()`: `prog CONFIG [--no-mpi] [--section.field value]`.
Each override replaces a field of the parsed config's section dataclass (for
example `--run.unwrap bead` for TrajMap or `--fit.max_iterations 50` for
HeteroENM). Without `--no-mpi`, the MPI world is used whenever it has more than
one rank; the runner returns the result and communicator so each CLI reports
on rank 0.

For the core FM/DSM/REM/CDREM/CDFM parser, boolean fields use the shared token
set `true/false`, `yes/no`, `on/off`, and `1/0`. Integer fields require actual
unquoted integer literals: booleans, floats, quoted numbers, and arbitrary
strings are rejected with the field name. Positive integer sequences preserve
their authored order and apply the same exact-integer rule to every item.
Existing field-specific range validation remains separate. These rules do not
change TrajMap or VP-growth parsing.

Core real-valued fields likewise require finite built-in integer or float
literals. Integer literals such as `task_timeout = 1800` normalize to floats;
finite scientific notation remains valid. Booleans, quoted numeric strings,
arbitrary strings, NaN and infinities are rejected before the unchanged
field-specific range and unit checks.

---

## `SamplingWorkflow`

`SamplingWorkflow` is the shared base for REM, CDREM, CDFM, and IBI. It adds:

- the runtime forcefield with VP mask and user `forcefield_mask`
- `TaskScheduler` and `BaseSampler` / `ConditionedSampler` construction
- `beta = 1 / (k_B T)`
- sampled-trajectory post specs and xz tasks
- the AA reference-data strategy, resume, and sampler/scheduler checkpoint state

The LAMMPS input must `include` a settings file that sits beside it under the
basename of `system.forcefield_path`. The sampler stages that include tree into
each replica, and the workflow then overwrites it with the epoch's bundle.

Key helpers:

| Method | Purpose |
|---|---|
| `_build_scheduler()` | Build `TaskScheduler` |
| `_build_sampler()` | Build free-sampling `BaseSampler` |
| `_build_aa_data_strategy()` | Choose constant AA stats or per-epoch recomputation for REM paths |
| `_run_aa_post()` | Run one REM-style post on the AA trajectory with the current forcefield |
| `_aa_noise_runtime_spec()` | Build epoch-local noisy AA-reference specs for REM AA-side post |
| `_sampled_post_spec()` | Post spec over one replica's sampled CG trajectory (topology, aliases, VP names, format, perf trace) |
| `_build_xz_task()` | Free-CG `TaskSpec` whose post step runs on the replica's allocation |
| `_resume()` | Load `iter_{N-1}/ff/workflow_checkpoint.pkl` and rebuild the trainer |
| `_write_final_forcefield()` | Write `final_ff/` (bundle + pickle) after the last update |
| `_energy_mask_runtime_spec()` | Normalize `training.energy_mask` for REM/CDREM post specs |
| `_apply_rem_statistics_options()` | Attach coordinate-mask and auxiliary-unmasked requests to REM-style steps |
| `_apply_sampling_trajectory_format()` | Forward configured or script-inferred sampled-trajectory formats to post-processing specs |

`SamplingWorkflow` itself does not define a training loop. It only collects common behavior for workflows that run simulations.

When `aa_ref.noise_enabled = true`, `SamplingWorkflow` builds noisy
AA-reference statistics for REM through the ordinary `_run_aa_post()` path.
Noise stage is `epoch // aa_ref.noise_update_interval`; `noise_schedule` and
`noise_sigma_final` resolve the stage-local sigma; `noise_cache_policy =
stage` can reuse AA statistics when the active gradient convention is
cacheable. `aa_ref.noise_subsample_per_epoch` selects a sorted, no-replacement
frame subset after the usual AA frame slicing.

`training.energy_mask` is a REM/CDREM post-processing option. The workflow
does not apply the coordinate mask itself; it normalizes the spec and forwards
it to the reducer step. If `training.optimizer_gradient_mode` is `hybrid_aux`
or `unmasked`, the workflow also requests auxiliary unmasked gradient
statistics so the trainer can select the optimizer gradient explicitly.

For sampled CG trajectories, `sampling.trajectory_format` may set an explicit
MDAnalysis format token such as `DCD`, `XTC`, or `H5MD`. If it is omitted, the
LAMMPS script inspector infers common binary dump styles from commands such as
`dump ... dcd ...`, `dump ... xtc ...`, and `dump ... h5md ...`. Ordinary
LAMMPS text dumps remain the default and do not need an explicit format.
`sampling.init_config_pool` is valid only with `sampling.replay_mode = off`;
the `latest` and `random` replay modes initialize free xz sampling from prior
checkpoint data. REM runs may set `sampling.archive_trajectory = true` when
training trajectories should be retained after successful post-processing.

### Validation Tasks

Training workflows can run optional simulation-only validation through a
`[validation]` config section. Validation tasks are scheduled as non-required
xz tasks: failures are recorded in workflow return payloads and scheduler
timing files, but they do not abort an otherwise successful training epoch.
FM can run validation after solver/trainer steps; REM, CDREM, DSM, and CDFM
use the shared workflow helpers in `BaseWorkflow`.

Validation is deliberately simulation-only. It uses the current forcefield
bundle and a validation LAMMPS input, then records task success/failure; it
does not feed statistics back into trainers.

---

## Concrete Workflows

### `REMWorkflow`

`REMWorkflow` is the thinnest single-sampling iterator:

1. Export the current forcefield once per epoch.
2. Use `BaseSampler` to launch one free-CG xz task.
3. Read the `step_mode="rem"` `result.pkl`.
4. Build `REMTrainerAnalytic.make_batch(...)`.
5. Call `trainer.step(batch)` and write parameters back to the runtime forcefield.

By default REM removes sampled CG trajectory files after successful
post-processing. Set `sampling.archive_trajectory = true` to keep them as run
outputs.

AA-side statistics are selected by `_build_aa_data_strategy()`: linear
gauge-free paths may read cached stats directly, while nonlinear paths may
recompute per epoch.

Noisy REM is implemented on the AA positive-phase side. The AA post spec
receives `spec["noise"]`, and `MPIComputeEngine` computes noisy same-frame
batches before reducer accumulation. The CG xz sampling branch remains the
ordinary sampled-CG REM branch.

### `CDREMWorkflow`

`CDREMWorkflow` adds a `ConditionedSampler` on top of `SamplingWorkflow`:

- xz branch uses free-sampling `BaseSampler`
- zbx branch uses `ConditionedSampler`
- each epoch launches `1 + K` tasks

`_build_xz_task()` and `_build_zbx_task()` both use `step_mode="cdrem"` for post-processing. The lower reducer reuses the REM path. `_collect_cdrem_batch()` combines xz and zbx `result.pkl` files into a `CDREMBatch`.

Both branches use the same sampled-trajectory format plumbing as REM: explicit
`sampling.trajectory_format` wins, otherwise common LAMMPS binary dump styles
are inferred from the staged input script.

### `CDFMWorkflow`

`CDFMWorkflow` is zbx-only and has no free xz sampling:

- `_build_sampler()` is explicitly overridden to `None`
- `init_config_pool` and `init_force_pool` are paired by frame id
- `_install_cdfm_mask()` narrows the default training mask to VP-only / mixed channels
- every zbx task uses `step_mode="cdfm_zbx"`

In the active repo, `y_eff` no longer has a separate `cdfm_y_eff` step. It is computed during the rank-0 preprocessing phase of `cdfm_zbx` from `(init_config, init_force)` and then broadcast to all ranks in that replica.

CDFM has no free xz phase, but conditioned zbx sampled trajectories still use
the same post-processing trajectory-format forwarding when a non-LAMMPS-dump
format is configured or inferred.

### `IBWorkflow` and `IBIWorkflow`

The method is described in [15_ib_ibi.md](15_ib_ibi.md).
Both parameterize the force-basis `Forcefield` read from
`system.forcefield_path` (`system.table_fit = bspline`); its tables fix the
LAMMPS grids. The target distributions are the AA reference statistics: one
`step_mode="rdf"` post over `[aa_ref]` through `_aa_reference_spec()` /
`_run_post()` (written to `aa_precompute/aa_distributions.pkl`), or the pickle
named by `aa_ref.all_atom_data_path`. Only interactions with trainable
parameters are histogrammed and updated.

`IBWorkflow` (a `BaseWorkflow`; `acg-ib`) calls
`fitters.fit_inverse_boltzmann()` once and writes the bundle under `ff/`.

`IBIWorkflow` (a `SamplingWorkflow`; `acg-ibi`) follows REM:

1. Export the current forcefield and stage one xz replica.
2. The xz task's post step is the same `rdf` step, so the sampled distributions
   are accumulated on the replica's allocation into `result.pkl`.
3. `IBITrainerAnalytic.make_batch(target, sampled)` and `trainer.step(batch)`:
   the log-ratio correction is projected onto each force basis and applied by
   the optimizer (SGD with `training.lr` = damping by default).
4. Convergence counts consecutive epochs under `ibi.weighted_rms_tolerance`
   and `ibi.update_rms_tolerance`; the count and history live in the workflow
   checkpoint through `_checkpoint_state()`.

### `BoundaryPriorWorkflow`

`acg-boundary-prior` is a one-shot post-processing path. It reads an existing
LAMMPS forcefield, wraps selected interactions in fixed endpoint priors, and
writes a new LAMMPS settings/table bundle under `training.output_dir`. The
input bounds use the same interaction-label syntax as `training.energy_mask`,
but this workflow changes the exported potential shape rather than changing
REM/CDREM statistics.

### `FMWorkflow`

`FMWorkflow` inherits directly from `BaseWorkflow` because it does not need the iterative sampler / scheduler layer.

Its two special pieces are:

- `_build_fm_forcefield()`, which builds the training forcefield from `training.fm_specs`
- `_run_post_accumulation()`, which directly calls `schedulers.task_runner.run_post(...)` to accumulate `step_mode="fm"` statistics over the AA trajectory

FM has two execution paths:

| Path | Condition | Behavior |
|---|---|---|
| trainer path | `fm_method=iterator`, or auto selects a first-order optimizer | Accumulate FM stats each round and call `FMTrainerAnalytic.step()` |
| solver path | `fm_method=solver`, or auto selects Newton / closed-form | Accumulate FM stats once and call `FMMatrixSolver.solve()` |

After solving, `_export_table_bundle()` exports the result as LAMMPS tables.
`training.fm_specs.dihedral_specs` accepts four canonical atom-type labels and
a B-spline with explicit `boundary_mode = "periodic"` or `"cutoff"`; exported
dihedral tables use signed degrees and a half-open cyclic grid.

Noisy FM is a post-processing option on the AA reference path. If
`aa_ref.noise_enabled = true`, `_fm_noise_runtime_spec()` adds `spec["noise"]`
to the FM post spec. Coordinate replicas are same-frame batches handled by
`MPIComputeEngine.compute()`; reducers still see ordinary FM statistics.

Mixed noisy FM is enabled with `aa_ref.noise_force_mix_ratio = alpha`.
The original included frame, when present, keeps the unmodified reference-force
target. Noisy replicas use:

```text
(1 - alpha) * y_ref + alpha * (-delta / (beta * sigma^2))
```

This path requires `training.temperature` or `training.beta`, positive noise
sigma, and at least one noisy replica. It is supported only for
`training.method = fm`.

### `DSMWorkflow`

`DSMWorkflow` subclasses `FMWorkflow` but forces the iterative trainer path.
It uses `training.fm_specs` to build the trainable forcefield and requires
`aa_ref.noise_enabled = true`, positive resolved `noise_sigma`, and positive
`training.temperature` / `training.beta`.

Each epoch writes:

```text
dsm_step_XXXX/
  forcefield.pkl
  dsm_batch.pkl
  ff/
    workflow_checkpoint.pkl
```

The post spec uses `step_mode="dsm"` plus a noise runtime spec with
`target="dsm"` and `beta`. The compute layer generates the score target
`-delta / (beta * sigma^2)`, and the workflow scales the returned FM-shaped
statistics by `beta^2` before calling `FMTrainerAnalytic.step()`.

To resume, set `training.start_epoch = N`; DSM restores
`dsm_step_{N-1}/ff/workflow_checkpoint.pkl` before running epoch `N`.

---

## Directory Conventions

Typical sampling workflow layout:

```text
scalars.tsv               # step / name / value per epoch (REM/grad_norm, IBI/...)
iter_0000/
  ff/
    <settings> + tables   # the forcefield sampled this epoch
    forcefield_snapshot.pkl
    workflow_checkpoint.pkl   # completed-epoch state (after the update)
  xz/ or epoch/
  zbx/
final_ff/                 # forcefield after the last update
```

FM workflow layout:

```text
fm_step_0000/
  forcefield.pkl
  fm_batch.pkl
```

DSM workflow layout:

```text
dsm_step_0000/
  forcefield.pkl
  dsm_batch.pkl
  ff/
    workflow_checkpoint.pkl
```

The most important debugging files are:

- `ff/workflow_checkpoint.pkl`, the canonical resume entry point
- each replica's `result.pkl`, the direct compute post output

---

## Development Rules

When adding a workflow, prefer these rules:

1. Only workflows decide task count, task type, and batch schema.
2. Treat reducer output as input; do not copy reducer math into workflow code.
3. Checkpoints must save `Forcefield`, optimizer state, and workflow RNG state together.
4. One-shot VP grower data production should stay in the separate [10_vp_grower.md](10_vp_grower.md) pipeline, not inside training workflows.
