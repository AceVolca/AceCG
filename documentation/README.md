# AceCG Documentation

This directory contains public-facing AceCG documentation.

Recommended reading order:

1. `developer_guide/00_architecture.md`
2. `developer_guide/03_compute.md`
3. `developer_guide/04_mpi_runtime.md`
4. `developer_guide/08_schedulers.md`
5. `developer_guide/09_workflows.md`

Method chapters: `10_vp_grower.md` (virtual particles), `12_trajmap.md` (AA to
CG trajectory and force mapping), `13_mapping.md` (ED-CG and KMC-CG mapping
optimization), `14_henm.md` (heterogeneous elastic networks), and
`15_ib_ibi.md` (inverse Boltzmann and IBI).

The developer guide describes the current package architecture, runtime
contracts, scheduler behavior, workflow semantics, and I/O conventions. Config
examples live under `../configs/templates/`.
