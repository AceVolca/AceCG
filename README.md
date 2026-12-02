# AceCG: A Comprehensive Engine for Coarse-Graining

<img width="250" height="250" alt="image" src="https://github.com/user-attachments/assets/102f6238-9eb4-4d3c-b555-50cac0b8df90" />

AceCG is a versatile and MPI-enabled coarse-graining force-field training engine.

Currently, we support:
- Trajectory Mapping (`trajmap`)
- ED-CG and KMC-CG mapping optimization
- Force-Matching (FM)
- Denoising Score Matching (DSM)
- Relative Entropy Minimization (REM)
- Conditional-Derivative REM (CDREM)
- Conditional-Derivative Force Matching (CDFM)
- Inverse Boltzmann initialization and iterative Boltzmann inversion (IBI)
- Heterogeneous elastic network models (HeteroENM)
- Virtual Particle workflows
- Boundary-prior force-field post-processing

The software is now built on LAMMPS. We will be adding OpenMM and Neural Network Potential Interfaces soon.

## Quick Start

The active package lives in `src/AceCG/`. Config templates live in `configs/`.
Public developer documentation lives in `documentation/`.

Start with the docs in `documentation/developer_guide`.

Use a compute node for MPI, LAMMPS, production runs, and long test suites.

`configs/templates` hold some templates for job running. Adjust accordingly to your specific needs and the current software architecture.
`configs/pipelines` holds three worked production pipelines (tubulin dimer ED/KMC → trajmap → HeteroENM, one-site water IB → IBI, DPPC FM → REM → VP → CD-REM); `configs/pipelines/README.md` explains how to run them. Their source data will be published separately.

Install in editable mode:

```bash
python -m pip install -e .
```

Run a lightweight test check:

```bash
PYTHONPATH=src python -m pytest tests -q
```

Main CLI entry points:

```text
acg-fm
acg-dsm
acg-rem
acg-cdrem
acg-cdfm
acg-vpgrower
acg-trajmap
acg-cgyaml
acg-mapopt
acg-henm
acg-ib
acg-ibi
acg-boundary-prior
```

## Latest update

- 12/02/2026, Weizhi: Migrated from OpenMSCG: ED-CG and KMC-CG mapping optimization (`acg-mapopt`), heterogeneous elastic networks (`acg-henm`), inverse Boltzmann and IBI (`acg-ib`, `acg-ibi`), and the `cgyaml` mapping builder (`acg-cgyaml`). HeteroENM takes its rest lengths from the Procrustes average structure, so the fit is unique and independent of the reference frame; one trajectory read builds the reference, and the 40-site tubulin dimer fits six cutoffs in about 2 s. LAMMPS text dumps now go through AceCG's own reader (about 10x faster per frame than MDAnalysis, identical frames). numba is now a required dependency, and MDAnalysis >= 2.9. Fixed the 07/24/2026 known issue: `aa_ref.all_atom_data_path` now reads the AA statistics file that the AA pass itself writes (`aa_precompute/aa_stats.pkl`).
- 08/11/2026, Weizhi: Added trajectory mapping (`acg-trajmap`), linear force-mapping (Kraemer, Durumeric et al. 2023), and dihedral B-spline potentials. Source code cleanup as well, especially for `vpgrower`.
- 07/17/2026, Ace: Fixed known RDF calculation issues.
- 06/15/2026, Weizhi: Fixed some known issues in sampling workflow and trajectory handling.
- 06/02/2026, Weizhi: Source code cleanup, ready for pypi release
- 06/01/2026, Ace: bound & mask apply_spec() moved to forcefield class; WriteLmpFF supports multiple potentials of the same style for pairs
- 05/24/2026, Weizhi: Merged several new functionalities, including on-the-fly validation simulations (Weizhi), L0 gate utilities (Ace), mask & bound utilities (Ace & Weizhi), coordinate masks for REM diagnostics (Zhikun), etc.
- 05/06/2026, Ace: Added potential-local mask/bounds metadata (Ace, Weizhi), versioned Forcefield metadata caching (Weizhi), hard-concrete L0 gate utilities (Ace).
- 05/05/2026, Weizhi: Added DSM, noisy FM, mixed noisy FM, noisy REM, batch compute backends, and gauge-free gradient support (Zhikun).
- 04/24/2026, Weizhi: Synced all architectural updates to the current repo. See the developer guide for all details. AceCG is now with MPI CPU support, multitask scheduling, unified topology management, parallelized compute backends, config file parsing, command-line interface, etc.

## Developer Documentation

See `./documentation`. Last updated 12/02/2026; chapters 13-15 cover mapping optimization, HeteroENM, and IB/IBI.

## Next Steps

- numba kernels beyond HeteroENM: fuse distance, binning, and accumulation for the RDF/IBI distributions, replace the `np.add.at` scatter in the FM design matrix, and profile the FM/REM pair geometry.
- UCG (ultra-coarse-graining), the last OpenMSCG method still to migrate.
- Matrix-free Newton-CG for HeteroENM, so whole-microtubule networks fit without the edges² Newton system.
- Publish the pipelines' source data and complete their production acceptance runs (HeteroENM replica RMSF gate, water IBI, DPPC chain).
- OpenMM and neural-network potential interfaces.

## Known Issues

- 12/02/2026: HeteroENM's dense Newton system takes edges² x 8 bytes per fit (a 4480-site microtubule at a 50 Å cutoff needs about 126 GB).
- 12/02/2026: HeteroENM's predicted site RMSF is unreliable in networks with floppy modes.
- 12/02/2026: TrajMap does not refuse `wrap = true` on a trajectory whose box records are stale after a rotation.
- 12/02/2026: The validation-simulation RNG is not part of the workflow checkpoint, and a resumed IBI without `aa_ref.all_atom_data_path` repeats the AA target pass.

## Developer Team

- [@Chengxi (Ace) Yang](https://github.com/AceVolca)
- [@Weizhi Xue](https://github.com/KJAdams2000)
- [@Zhikun Zhou](https://github.com/afakeoutstandingplyer)
- [@Curt Waltmann](https://github.com/waltmann1)
- [@Harper Smith](https://github.com/hesmithh)
- [@Thomas Qu](https://github.com/FreddyNietzky)
- [@Ivan Kuang](https://github.com/Miku-keai)
- [@Brian Faintich](https://github.com/brianfaintich)
