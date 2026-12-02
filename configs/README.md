# Configs

This directory stores reusable AceCG `.acg` input templates and stable config
examples.

## Rules
- Use `.acg` for AceCG workflow inputs.
- Keep reusable templates here.
- Copy a template into `experiments/<level>/<run_id>/inputs/` before launching
  a real run.
- Rewrite all output paths in the run copy so generated files stay inside that
  experiment directory.
- Do not write generated logs, checkpoints, rendered scripts, or raw results
  under `configs/`.

## Current Templates

Production pipelines are grouped by physical system; `pipelines/README.md`
says which source data they need and how to run them:

- `pipelines/mt_14pf_dimer/`: per-subunit ED/KMC, dimer map composition,
  40-site dimer trajmap, and HeteroENM
- `pipelines/water_1site/`: inverse Boltzmann and IBI
- `pipelines/dppc_10site/`: AA trajmap/forcemap, FM, REM, VP growth, and CD-REM

The general templates below remain valid AceCG development references:

- `templates/fm_prod.acg`: DOPC force matching template
- `templates/fm_noisy_prod.acg`: DOPC force matching template with
  coordinate-only AA-reference noise enabled
- `templates/rem_prod.acg`: DOPC REM template
- `templates/rem_noisy_prod.acg`: DOPC REM template with coordinate-only
  AA-reference positive-phase noise enabled
- `templates/cdrem_prod.acg`: DOPC CDREM template
- `templates/cdfm_prod.acg`: DOPC CDFM template using paired init config and
  force pools
- `templates/trajmap_optimal_force.acg`: AA-to-CG trajectory mapping with a
  constraint-aware optimal linear force-map fit and portable artifact
- `templates/tutorial.acg`: parser reference and commented workflow examples

Some templates and commented examples contain placeholder input/output paths.
Treat them as starting points and normalize paths in run-local copies.
