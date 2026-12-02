# 15 Inverse Boltzmann and IBI Developer Reference

*Updated: 2026-12-02.*

> This chapter covers inverse Boltzmann initialization (`acg-ib`) and
> iterative Boltzmann inversion (`acg-ibi`). The sampling spine they share
> with REM is in [09_workflows.md](09_workflows.md); the trainer is in
> [07_trainers.md](07_trainers.md).

Both methods parameterize the ordinary force-basis `Forcefield` read from
`system.forcefield_path` with `system.table_fit = bspline`. The tables that
settings file references fix the LAMMPS grids; tables are only the export
format, never the parameter container. Only interactions with trainable
parameters are histogrammed and updated, so pair, bond, angle and dihedral
terms can be mixed, and frozen terms stay as they are.

## Core ownership

| File | Responsibility |
|---|---|
| `workflows/ibi.py` | `IBWorkflow` (a `BaseWorkflow`, `acg-ib`) and `IBIWorkflow` (a `SamplingWorkflow`, `acg-ibi`) |
| `analysis/boltzmann.py` | `boltzmann_mean_force()` and `BoltzmannRegularization`: log density, bin filling, smoothing, taper |
| `fitters/fit_inverse_boltzmann.py` | `fit_inverse_boltzmann()`: least-squares fit of each force basis to its mean force |
| `trainers/analytic/ibi.py` | `IBITrainerAnalytic`: one damped IBI step on the force basis, and the convergence measures |
| `analysis/rdf.py` | The `step_mode = "rdf"` distributions both the AA target and the sampled CG ensembles use |
| `configs/models.py` | `IBIConfig`, the `[ibi]` section |

## Inverse Boltzmann

The potential of mean force uses the physical measure of each coordinate:

```text
pair:      W(r)     = -kBT log g(r)
bond:      W(r)     = -kBT log[p(r) / r^2]
angle:     W(theta) = -kBT log[p(theta) / sin(theta)]
dihedral:  W(phi)   = -kBT log p(phi), periodic
```

`boltzmann_mean_force` returns `-dW/dx` on the distribution grid (A,
degrees). Unsupported bins are filled by interpolating the supported log
density; the probability floor, count mask, Savitzky-Golay smoothing and
force clipping are explicit `[ibi]` settings. `legacy_coordinate_pmf = true`
drops the Jacobians (the OpenMSCG coordinate-PDF convention).
`fit_inverse_boltzmann` fits every trainable force basis by least squares on
the sampled bins; basis functions that lie entirely inside a pair core get
the constant `inner_repulsive_force` instead, so the wall never distorts the
sampled region.

The target distributions are the AA (reference) statistics: one distributed
`rdf` post over the `[aa_ref]` trajectories, written to
`aa_precompute/aa_distributions.pkl`, or a previous run's pickle named by
`aa_ref.all_atom_data_path`. `acg-ib` writes the fitted bundle under
`training.output_dir/ff/`.

## IBI

`IBIWorkflow` follows REM, one xz replica per epoch:

1. Export the current forcefield and sample it with LAMMPS.
2. The replica's post step is the same `rdf` step, so the sampled
   distributions are accumulated on the replica's own allocation, binned
   exactly like the target.
3. `IBITrainerAnalytic` forms `kBT log(g_CG / g_target)` on the target
   support (filled, smoothed, and tapered over `taper_bins` at the pair
   cutoff), turns it into a force correction, projects that onto each force
   basis, and hands `grad = -projection` to the optimizer. Plain SGD with
   `training.lr` is damped IBI.
4. The run stops after `consecutive_iterations` epochs with relative weighted
   RMS distribution error `<= weighted_rms_tolerance` (dimensionless, so pair
   RDFs and bonded PDFs share one gate) and RMS realized potential update
   `<= update_rms_tolerance` (kcal/mol). A sampled support overlap below
   `minimum_support_fraction` is an error. The count and history live in the
   workflow checkpoint, so a resumed run continues the same gate.

One thermodynamic state; no pressure correction.

## Config

A one-site water example (`configs/pipelines/water_1site/ibi.acg`):

```ini
[system]
forcefield_path = ib/ff/water.settings     # the acg-ib output
pair_style      = table
table_fit       = bspline
table_fit_overrides = {"n_coeffs": 52}

[training]
method      = ibi
temperature = 298.15
lr          = 0.2                          # damping
n_epochs    = 50

[sampling]
input = in.ibi.lmp
engine_command = lmp

[aa_ref]
all_atom_data_path = ib/aa_precompute/aa_distributions.pkl

[ibi]
pair_r_min = 2.375
r_max      = 7.0
nbins_pair = 93
smoothing_window = 9
taper_bins = 10
minimum_support_fraction = 0.95
weighted_rms_tolerance   = 0.05
update_rms_tolerance     = 0.02
consecutive_iterations   = 3
```

`acg-ib` takes the same sections with `method = ib` and `[aa_ref]
trajectory_files` instead of the cached distributions.

## Outputs

- `iter_<epoch>/ff/`: the forcefield sampled in that epoch; the replica's run
  directory under `iter_<epoch>/epoch/` holds the LAMMPS run and the sampled
  distributions (`result.pkl`).
- `final_ff/`: the forcefield after the last update.
- `scalars.tsv`: `IBI/weighted_rms_distribution_error`,
  `IBI/rms_potential_update`, `IBI/minimum_support_fraction`, ... per epoch.

## Tests

`tests/test_boltzmann_ibi.py` recovers known bond, angle, dihedral and pair
forces through the Jacobians and checks the damped IBI step, the support gate
and the taper. `tests/test_ibi_workflow.py` runs IB and IBI against a
dilute-gas target with a sampling double, including resume.
