# 13 ED-CG and KMC-CG Mapping Developer Reference

*Updated: 2026-12-02.*

> This chapter covers mapping optimization (`acg-mapopt`): choosing which
> atoms form each CG site. Applying a mapping to a trajectory is TrajMap
> ([12_trajmap.md](12_trajmap.md)).

ED-CG (essential-dynamics CG) and KMC-CG (k-means CG), both from the Voth
group, group the mapped items of a molecule, usually its C-alpha atoms, into
`n_sites` CG sites. Both minimize one objective; they differ only in which
groupings are allowed. ED-CG keeps every site a contiguous run of items along
each chain and is solved exactly. KMC-CG allows any grouping and is solved by
seeded multistart. Like TrajMap and VP growth, `acg-mapopt` is a one-shot
analysis, not a `BaseWorkflow` subclass.

## Core ownership

| File | Responsibility |
|---|---|
| `workflows/mapping.py` | `MappingWorkflow`, `acg-mapopt`: builds the problem, solves on rank 0, writes the result and the mapping YAML |
| `configs/mapping_config.py` | `[mapping_input]` / `[mapping_objective]` / `[mapping_solver]` / `[mapping_output]` and their parser |
| `io/mapping_features.py` | `accumulate_trajectory_moments()`: streams one ensemble's selected coordinates, optionally aligned, into shifted moments |
| `analysis/mapping.py` | `MappingProblem`, `MappingSolution`, fluctuation moments and their MPI reduction, the dynamic Gram matrices (`ensemble_dynamic_gram`, `pca_dynamic_gram`), `evaluate_mapping_objective` |
| `solvers/mapping.py` | `solve_contiguous_mapping` (ED-CG) and `solve_unrestricted_mapping` (KMC-CG) |
| `topology/cgmap_builder.py` | `build_mapping_from_solution`, `combine_mappings`, `write_mapping_yaml`: the OpenMSCG-format mapping document |
| `workflows/cgyaml.py` | `acg-cgyaml`, OpenMSCG's `cgyaml` command line on the same builder |

## Objective

The dynamic term is the weighted within-site scatter of the item
fluctuations. With `G` the n x n dynamic Gram matrix of the fluctuations
(the residue covariance), a site `S` with item weights `w` costs

```text
sum_{i in S} w_i G_ii - (sum_{i,j in S} w_i w_j G_ij) / (sum_{i in S} w_i)
```

and the objective sums the sites, weighted by `dynamic_weight`.
`geometry_weight` adds the same scatter of the equilibrium positions (site
compactness), and `fragment_weight` penalizes a site split into several runs
along a chain (KMC-CG only). `normalization = legacy_pairwise` multiplies each
site's scatter by its total weight; for unit weights that is the
pairwise-distance form of the legacy `cged.py`.

`representation` picks the factorization of `G`:

- `trajectory`: the trajectories are streamed into shifted first and second
  moments per ensemble and reduced over MPI, so memory does not grow with the
  frame count. Each ensemble is centered on its own mean, then weighted per
  trajectory or per frame (`ensemble_weighting`), so different ensemble mean
  structures are not read as fluctuations.
- `pca`: precomputed eigenvectors and eigenvalues (`pca_eigenvectors`,
  `pca_eigenvalues`, `pca_modes`); each mode is weighted by the square root of
  its eigenvalue.

## Solvers

`solve_contiguous_mapping` (ED-CG) is exact. Interval sufficient statistics
give the cost of every contiguous run in vectorized form, and one dynamic
program per chain yields the optimum for every feasible site count; an outer
allocation distributes `n_sites` over the chains. `min_site_size`,
`max_site_size`, `required_cuts`, `forbidden_cuts` and `fixed_singletons`
constrain the runs. Chains are numbered in first-appearance order and labels
increase along each chain.

`solve_unrestricted_mapping` (KMC-CG) runs one Lloyd initialization per seed
(`n_starts`, one explicit seed per start), then single-item moves that
lower the objective, with empty sites repaired explicitly. Lloyd assignment
is a matrix product on Gram statistics; no `items x sites x features` tensor
is formed. The best start wins, and solutions within
`retain_relative_objective` are kept in the diagnostics.

## Config

```ini
[mapping_input]
topology_files   = ["a.pdb", "b.pdb"]     # one topology per trajectory
trajectory_files = ["a.xtc", "b.xtc"]     # independent ensembles of one molecule
selection        = protein and name CA    # one mapped item per selected atom
representation   = trajectory             # trajectory | pca
already_aligned  = true                   # false needs alignment_selection
ensemble_weighting = equal_trajectory     # equal_trajectory | equal_frame
item_weighting   = ones                   # ones | mass

[mapping_objective]
dynamic_weight   = 1.0
geometry_weight  = 0.0
fragment_weight  = 0.0

[mapping_solver]
method   = contiguous                     # contiguous (ED-CG) | unrestricted (KMC-CG)
n_sites  = 20
# unrestricted: n_starts, seeds, max_lloyd_passes, max_refinement_passes, ...

[mapping_output]
output_dir        = results/mapping
site_prefix       = CG
coordinate_policy = ones                  # x-weight of each atom: ones | mass
force_policy      = sum                   # sum | none
```

Run with `acg-mapopt CONFIG [--no-mpi] [--section.field value]`; under
`mpirun` every rank streams its share of the frames.

## Outputs

- `mapping_result.json`: solver, seed, frame count, labels, groups, the
  objective terms and the solver diagnostics.
- `mapping.yaml`: an OpenMSCG `cgyaml` mapping, ready for `acg-trajmap`.
  Each site `<site_prefix><NNNN>` holds the selected atoms of its items (one
  C-alpha per residue for the default selection) with `coordinate_policy`
  weights, and its `cg-topology` mass is the summed mass of the items' whole
  residues.
  `cgmap_builder.combine_mappings` places several such maps at atom offsets,
  for example the two subunits of a tubulin dimer
  (`configs/pipelines/mt_14pf_dimer/`).

## Tests

`tests/test_mapping_analysis.py` checks the objective, the exact dynamic
program against exhaustive partitions, the unrestricted solver, and the legacy 372-residue
ED-CG fixture (OpenMSCG example data, skipped when absent).
`tests/test_mapping_workflow.py` and `tests/test_mapping_config.py` cover the
workflow and parser.
