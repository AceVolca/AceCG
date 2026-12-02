"""BaseWorkflow — root of the workflow class hierarchy.

Every workflow takes a single ``ACGConfig`` in ``__init__`` (plus optional
``**kwargs`` forwarded to ``dataclasses.replace`` on sub-configs for overrides).

Object construction is delegated to ``_build_*`` protected methods, each
defined once at the inheritance level that introduces the object.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import json
import os
import pickle
import random
import re
import shlex
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import MDAnalysis as mda

from ..configs.models import ACGConfig
from ..configs.parser import _parse_scalar_or_literal, parse_acg_file
from ..configs.utils import parse_pair_style_options, resolve_config_path
from ..io.forcefield import ReadLmpFF, WriteLmpFF
from ..io.logger import ScalarLog, get_screen_logger
from ..optimizers import (
    AdamMaskedOptimizer,
    AdamWMaskedOptimizer,
    BaseOptimizer,
    NewtonRaphsonOptimizer,
    RMSpropMaskedOptimizer,
    SGDMaskedOptimizer,
)
from ..samplers.base import BaseSampler, InitConfigRecord
from ..schedulers.resource_pool import ResourcePool
from ..schedulers.task_runner import run_post
from ..schedulers.task_scheduler import TaskScheduler, TaskSpec
from ..topology.forcefield import Forcefield
from ..topology.topology_array import TopologyArrays, collect_topology_arrays
from ..units import K_B_KCAL_PER_MOL_K


def _apply_config_overrides(config: Any, overrides: dict[str, Any]) -> Any:
    """Apply section-qualified overrides to a frozen config dataclass."""
    if not overrides:
        return config
    section_patches: dict[str, dict[str, Any]] = {}
    direct: dict[str, Any] = {}
    for key, value in overrides.items():
        if "__" in key:
            section, field = key.split("__", 1)
            section_patches.setdefault(section, {})[field] = value
        else:
            direct[key] = value
    replaced = config
    for section, patch in section_patches.items():
        sub = getattr(replaced, section, None)
        if sub is None:
            raise ValueError(
                f"Unknown config section '{section}' in override key "
                f"'{section}__{next(iter(patch))}'"
            )
        if dataclasses.is_dataclass(sub):
            replaced = dataclasses.replace(
                replaced, **{section: dataclasses.replace(sub, **patch)}
            )
    if direct:
        replaced = dataclasses.replace(replaced, **direct)
    return replaced


def _build_workflow_cli_parser(
    *, prog: str, description: str
) -> argparse.ArgumentParser:
    """Create the common AceCG workflow CLI parser."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        allow_abbrev=False,
    )
    parser.add_argument(
        "config",
        nargs="?",
        type=str,
        help="Optional path to an AceCG .acg file.",
    )
    return parser


def _parse_cli_overrides(tokens: Sequence[str]) -> dict[str, Any]:
    """Parse repeated ``--section.field value`` CLI overrides."""
    overrides: dict[str, Any] = {}
    index = 0
    while index < len(tokens):
        token = str(tokens[index])
        if not token.startswith("--") or token == "--":
            raise ValueError(
                "Workflow CLI overrides must use --section.field value or "
                "--section.field=value syntax."
            )
        key_text = token[2:]
        if "=" in key_text:
            key, raw_value = key_text.split("=", 1)
        else:
            index += 1
            if index >= len(tokens):
                raise ValueError(f"Override {token!r} requires a value.")
            key = key_text
            raw_value = str(tokens[index])
        if "." not in key:
            raise ValueError(
                f"Override key {key!r} must use section.field syntax."
            )
        section, field = key.split(".", 1)
        if not section or not field:
            raise ValueError(
                f"Override key {key!r} must use section.field syntax."
            )
        overrides[f"{section}__{field}"] = _parse_scalar_or_literal(raw_value)
        index += 1
    return overrides


def _run_workflow_cli(
    workflow_cls: type["BaseWorkflow"],
    *,
    prog: str,
    description: str,
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Run a training workflow from the generic CLI entry point."""
    parser = _build_workflow_cli_parser(prog=prog, description=description)
    args, unknown = parser.parse_known_args(argv)
    overrides = _parse_cli_overrides(unknown)
    if args.config:
        config = parse_acg_file(args.config, overrides=overrides)
    else:
        if overrides:
            raise ValueError("Core workflow CLI overrides require a config path.")
        config = ACGConfig()

    workflow = workflow_cls(config)
    result = workflow.run()
    output_path = workflow.output_dir / "acgreturn.pkl"
    with open(output_path, "wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


def _run_transformation_cli(
    workflow_cls: type,
    parse_config_file: Callable[[str], Any],
    *,
    prog: str,
    description: str,
    argv: Optional[Sequence[str]] = None,
) -> tuple[Any, Optional[Any]]:
    """Run one trajectory transformation or analysis from its CLI.

    The shared entry for ``acg-trajmap``, ``acg-vpgrower``, ``acg-mapopt``,
    and ``acg-henm``: ``prog CONFIG [--no-mpi] [--section.field value ...]``.
    Overrides replace fields of the parsed config's section dataclasses (for
    example ``--run.unwrap bead`` or ``--fit.max_iterations 50``). Unless
    ``--no-mpi`` is given, the MPI world is used whenever it has more than one
    rank. Returns the workflow result and the communicator (``None`` when
    serial) so the caller can report on rank 0.
    """
    parser = _build_workflow_cli_parser(prog=prog, description=description)
    parser.add_argument(
        "--no-mpi",
        action="store_true",
        help="Run serially even inside an MPI launch.",
    )
    args, unknown = parser.parse_known_args(argv)
    overrides = _parse_cli_overrides(unknown)
    if not args.config:
        parser.error(f"{prog} requires a config file.")
    config = _apply_config_overrides(parse_config_file(args.config), overrides)
    comm = None
    if not args.no_mpi:
        from mpi4py import MPI

        launched = _launcher_task_count()
        if launched > 1 and MPI.COMM_WORLD.Get_size() == 1:
            raise RuntimeError(
                f"{prog}: the launcher started {launched} tasks but each sees a "
                "single-rank MPI world, so they would run as independent serial "
                "copies; launch with `srun --mpi=pmi2` (or the MPI's own mpirun)."
            )
        if MPI.COMM_WORLD.Get_size() > 1:
            comm = MPI.COMM_WORLD
        else:
            get_screen_logger(prog).warning("running in serial (single-rank MPI world)")
    return workflow_cls(config, comm=comm).run(), comm


def _launcher_task_count() -> int:
    """Tasks the job launcher started for this step (1 outside a parallel launch)."""
    for name in ("SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    return 1


class BaseWorkflow(ABC):
    """Abstract base for all AceCG workflows.

    Attributes set in ``__init__``:
        config      – frozen ``ACGConfig``
        output_dir  – resolved ``Path``, created on disk
        topology    – ``TopologyArrays`` from the CG data file
    """

    config: ACGConfig
    output_dir: Path
    topology: TopologyArrays
    workflow_rng: random.Random

    def __init__(self, config: ACGConfig, **kwargs: Any) -> None:
        self.config = _apply_config_overrides(config, kwargs)
        self.workflow_rng = random.Random(int(self.config.training.seed))
        self.validation_rng = random.Random(int(self.config.training.seed) + 7919)
        self._validation_sampler: Optional[BaseSampler] = None
        self._validation_scheduler: Optional[TaskScheduler] = None
        self._validation_records: list[dict[str, Any]] = []
        self.output_dir = self._build_output_dir()
        self.scalar_log = ScalarLog(self.output_dir / "scalars.tsv")
        self.topology = self._build_topology()

    # ── builders ────────────────────────────────────────────────

    def _build_output_dir(self) -> Path:
        p = self._resolve_config_path(self.config.training.output_dir)
        if p is None:
            raise ValueError("training.output_dir is required.")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _build_topology(self) -> TopologyArrays:
        cfg = self.config
        vp_names: Optional[tuple] = None
        if cfg.vp is not None:
            vp_names = cfg.vp.vp_names or None
        topology_path = self._resolve_config_path(cfg.system.topology_file)
        if topology_path is None:
            raise ValueError("system.topology_file is required.")
        u = mda.Universe(str(topology_path))
        return collect_topology_arrays(
            u,
            exclude_bonded=cfg.system.exclude_bonded,
            exclude_option=cfg.system.exclude_option,
            atom_type_name_aliases=cfg.system.type_names,
            vp_names=vp_names,
        )

    def _config_base_dir(self) -> Path:
        if self.config.path is not None:
            return self.config.path.parent
        return Path.cwd().resolve()

    def _resolve_config_path(self, value: Any) -> Optional[Path]:
        return resolve_config_path(value, self._config_base_dir())

    def _glob_config_paths(self, pattern: Optional[str]) -> list[Path]:
        if pattern is None:
            return []
        raw = Path(pattern).expanduser()
        query = str(raw if raw.is_absolute() else self._config_base_dir() / raw)
        return [Path(match).resolve(strict=False) for match in sorted(glob.glob(query))]

    def _glob_config_path_groups(
        self,
        patterns: Optional[str | Path | Sequence[str | Path]],
    ) -> list[list[Path]]:
        if patterns is None:
            return []
        raw_patterns = (
            (patterns,)
            if isinstance(patterns, (str, Path))
            else tuple(patterns)
        )
        return [self._glob_config_paths(pattern) for pattern in raw_patterns]

    # ── validation helpers ──────────────────────────────────────

    def _validation_enabled(self) -> bool:
        return bool(getattr(self.config, "validation", None) and self.config.validation.enabled)

    def _validation_due_after_epoch(self, epoch: int) -> bool:
        if not self._validation_enabled():
            return False
        interval = self.config.validation.num_epochs_per_validation
        return interval is not None and (int(epoch) + 1) % int(interval) == 0

    def _validation_sim_cmd(self) -> list[str]:
        cmd = self.config.validation.engine_command
        if not cmd:
            raise ValueError("validation.engine_command is required.")
        return shlex.split(cmd)

    def _get_validation_sampler(self) -> BaseSampler:
        if self._validation_sampler is not None:
            return self._validation_sampler
        if not self._validation_enabled():
            raise ValueError("Validation is not enabled.")
        cfg = self.config.validation
        sim_input = self._resolve_config_path(cfg.input)
        if sim_input is None:
            raise ValueError("validation.input is required.")
        init_paths = self._glob_config_paths(cfg.init_config_pool)
        if cfg.init_config_pool is not None and not init_paths:
            raise ValueError(
                "validation.init_config_pool glob matched no files: "
                f"{cfg.init_config_pool!r}"
            )
        init_pool = [InitConfigRecord(path=p) for p in init_paths]
        self._validation_sampler = BaseSampler(
            sim_input=sim_input,
            sim_backend=cfg.sim_backend,
            init_config_pool=init_pool or None,
            replay_mode="off",
            rng=self.validation_rng,
        )
        return self._validation_sampler

    def _get_validation_scheduler(self) -> TaskScheduler:
        if self._validation_scheduler is not None:
            return self._validation_scheduler
        cfg = self.config.scheduler
        pool = self._build_resource_pool(sim_cmd=self._validation_sim_cmd())
        self._validation_scheduler = TaskScheduler(
            pool,
            task_timeout=cfg.task_timeout,
            min_success_zbx=None,
            python_exe=cfg.python_exe,
            rng_seed=self.validation_rng.randint(0, 2**31 - 1),
        )
        return self._validation_scheduler

    def _validation_forcefield_template_path(self) -> Path:
        raw = (
            self.config.validation.forcefield_template_path
            or self.config.system.forcefield_path
        )
        path = self._resolve_config_path(raw)
        if path is None:
            raise ValueError(
                "validation.forcefield_template_path is required when "
                "system.forcefield_path is absent."
            )
        return path

    def _write_lammps_forcefield_bundle(
        self,
        ff_dir: Path,
        *,
        forcefield: Optional[Forcefield] = None,
        template_path: Optional[Path] = None,
        runtime_relpath: Optional[Path] = None,
    ) -> Path:
        """Write a LAMMPS-compatible forcefield bundle under *ff_dir*.

        ``WriteLmpFF`` needs an existing settings/include file so it can
        preserve coefficient commands, table filenames, and hybrid styles.
        """
        cfg = self.config.system
        pair_style, sel_styles = parse_pair_style_options(cfg.pair_style)
        source = template_path or self._resolve_config_path(cfg.forcefield_path)
        if source is None:
            raise ValueError("A LAMMPS forcefield template path is required.")
        ff = forcefield if forcefield is not None else getattr(self, "forcefield", None)
        if ff is None:
            raise ValueError("No runtime forcefield is available to export.")
        ff_file = ff_dir / (runtime_relpath or Path(source).name)
        ff_file.parent.mkdir(parents=True, exist_ok=True)
        WriteLmpFF(
            str(source),
            str(ff_file),
            ff,
            pair_style,
            pair_typ_sel=sel_styles,
            topology_arrays=self.topology,
        )
        return ff_file

    def _validation_forcefield_runtime_relpath(self, template_path: Path) -> Path:
        sim_input = self._resolve_config_path(self.config.validation.input)
        if sim_input is not None:
            try:
                return template_path.relative_to(sim_input.parent)
            except ValueError:
                pass
        return Path(template_path.name)

    @staticmethod
    def _copy_forcefield_bundle_to_run(ff_dir: Path, run_dir: Path) -> None:
        for src in ff_dir.rglob("*"):
            if not src.is_file() or src.suffix == ".pkl":
                continue
            dst = run_dir / src.relative_to(ff_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    @staticmethod
    def _core_bounds_from_pool(
        resource_pool: ResourcePool,
        explicit_ncores: Optional[int],
    ) -> tuple[int, int, int]:
        hosts = resource_pool.hosts
        if not hosts:
            raise RuntimeError("resource_pool has no hosts")
        if explicit_ncores is not None:
            n = int(explicit_ncores)
            return n, n, n
        max_host = max(h.n_cpus for h in hosts)
        min_host = min(h.n_cpus for h in hosts)
        return max_host, min_host, max_host

    def _build_validation_task(
        self,
        *,
        label: str,
        epoch: Optional[int],
        forcefield: Optional[Forcefield] = None,
        resource_pool: Optional[ResourcePool] = None,
    ) -> TaskSpec:
        """Stage one validation replica and return its optional xz task."""
        if not self._validation_enabled():
            raise ValueError("Validation is not enabled.")

        scheduler_pool = resource_pool
        if scheduler_pool is None:
            scheduler = getattr(self, "scheduler", None)
            scheduler_pool = getattr(scheduler, "pool", None)
        if scheduler_pool is None:
            scheduler_pool = self._get_validation_scheduler().pool

        validation_dir = self.output_dir / "validation" / str(label)
        ff_dir = validation_dir / "ff"
        template_path = self._validation_forcefield_template_path()
        self._write_lammps_forcefield_bundle(
            ff_dir,
            forcefield=forcefield,
            template_path=template_path,
            runtime_relpath=self._validation_forcefield_runtime_relpath(
                template_path
            ),
        )

        sampler = self._get_validation_sampler()
        state = sampler.init_epoch(
            iteration_index=-1 if epoch is None else int(epoch),
            epoch_dir=validation_dir / "epoch",
            n_runs=1,
        )
        plan = state.replica_plans[0]
        self._copy_forcefield_bundle_to_run(ff_dir, plan.run_dir)

        cpu, min_cores, pref_cores = self._core_bounds_from_pool(
            scheduler_pool,
            self.config.validation.ncores,
        )
        trajectory_relpath = str(plan.trajectory_path.relative_to(plan.run_dir))
        return TaskSpec(
            task_class="xz",
            frame_id=None,
            run_dir=str(plan.run_dir.resolve()),
            cpu_cores=cpu,
            min_cores=min_cores,
            preferred_cores=pref_cores,
            sim_input=plan.input_script_path.name,
            sim_backend=self.config.validation.sim_backend,
            sim_var=dict(self.config.validation.sim_var),
            sim_cmd=self._validation_sim_cmd(),
            post_spec=None,
            post_exec=None,
            archive_trajectory=True,
            trajectory_files=[trajectory_relpath],
            role="validation",
            required=False,
            metadata={
                "validation_label": str(label),
                "epoch": None if epoch is None else int(epoch),
            },
            single_host_only=False,
        )

    def _run_validation_blocking(
        self,
        *,
        label: str,
        epoch: Optional[int],
        forcefield: Optional[Forcefield] = None,
        scheduler: Optional[TaskScheduler] = None,
    ) -> Any:
        if not self._validation_enabled():
            return None
        validation_scheduler = scheduler or self._get_validation_scheduler()
        task = self._build_validation_task(
            label=label,
            epoch=epoch,
            forcefield=forcefield,
            resource_pool=validation_scheduler.pool,
        )
        result = validation_scheduler.run_iteration(
            xz_tasks=[task],
            zbx_tasks=[],
            iter_dir=self.output_dir / "validation" / str(label),
        )
        self._record_validation_results(result)
        return result

    def _record_validation_results(self, iter_result: Any) -> list[dict[str, Any]]:
        results = getattr(iter_result, "results", None)
        if results is None:
            return []
        records: list[dict[str, Any]] = []
        for result in results:
            task = getattr(result, "task", None)
            if task is None or getattr(task, "role", "training") != "validation":
                continue
            metadata = dict(getattr(task, "metadata", {}) or {})
            record = {
                "label": metadata.get("validation_label"),
                "epoch": metadata.get("epoch"),
                "run_dir": task.run_dir,
                "ok": bool(getattr(result, "ok", False)),
                "returncode": int(getattr(result, "returncode", -1)),
                "elapsed": float(getattr(result, "elapsed", 0.0)),
                "timing": getattr(result, "timing", None),
            }
            self._validation_records.append(record)
            records.append(record)
        if records:
            self._write_validation_summary()
        return records

    def _validation_result_payload(self) -> dict[str, Any]:
        return {
            "enabled": self._validation_enabled(),
            "runs": list(self._validation_records),
        }

    def _write_validation_summary(self) -> None:
        if not self._validation_enabled():
            return
        path = self.output_dir / "validation_summary.json"
        path.write_text(
            json.dumps(self._validation_result_payload(), indent=2, default=str)
            + "\n",
            encoding="utf-8",
        )

    def _derive_beta(self) -> float:
        """Return beta = 1/(k_B T) in mol/kcal from ``training.temperature``."""
        temperature = self.config.training.temperature
        if temperature is None or temperature <= 0:
            raise ValueError(
                "training.temperature (or training.beta) must be positive for "
                f"{self.config.training.method} workflows."
            )
        return 1.0 / (K_B_KCAL_PER_MOL_K * float(temperature))

    def _apply_post_runtime_options(self, spec: dict[str, Any]) -> None:
        """Forward the sampling perf-trace switches to one post spec."""
        if self.config.sampling.perf_trace:
            spec["perf_trace"] = True
            interval = self.config.sampling.extras.get("heartbeat_interval", 25)
            spec["heartbeat_interval"] = int(interval)
        if bool(self.config.sampling.extras.get("perf_trace_all_ranks", False)):
            spec["perf_trace_all_ranks"] = True

    def _aa_reference_spec(
        self,
        *,
        work_dir: Path,
        forcefield_path: Path,
        steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Post spec over the ``[aa_ref]`` trajectories and frame window."""
        cfg = self.config
        trajectories = [str(self._resolve_config_path(t)) for t in cfg.aa_ref.trajectory_files]
        if not trajectories:
            raise ValueError("aa_ref.trajectory_files is required to compute AA statistics.")
        topology = self._resolve_config_path(cfg.aa_ref.ref_topo or cfg.system.topology_file)
        spec: dict[str, Any] = {
            "work_dir": str(work_dir),
            "forcefield_path": str(forcefield_path),
            "topology": str(topology),
            "trajectory": trajectories,
            "trajectory_format": cfg.aa_ref.trajectory_format,
            "exclude_bonded": cfg.system.exclude_bonded,
            "exclude_option": cfg.system.exclude_option,
            "cutoff": cfg.system.cutoff,
            "steps": steps,
        }
        if cfg.aa_ref.ref_resolved_aliases is not None:
            spec["atom_type_name_aliases"] = cfg.aa_ref.ref_resolved_aliases
        elif cfg.system.type_names is not None:
            spec["atom_type_name_aliases"] = cfg.system.type_names
        if cfg.aa_ref.ref_has_vp and cfg.vp is not None:
            spec["vp_names"] = list(cfg.vp.vp_names)
        if cfg.aa_ref.every != 1:
            spec["every"] = cfg.aa_ref.every
        if cfg.aa_ref.skip_frames > 0:
            spec["frame_start"] = cfg.aa_ref.skip_frames
        if cfg.aa_ref.n_frames > 0:
            spec["frame_end"] = cfg.aa_ref.skip_frames + cfg.aa_ref.n_frames
        self._apply_post_runtime_options(spec)
        return spec

    def _snapshot_forcefield(self, ff_dir: Path, forcefield: Optional[Forcefield] = None) -> Path:
        """Pickle a deep copy of the forcefield for MPI engine consumption."""
        snapshot_path = ff_dir / "forcefield_snapshot.pkl"
        ff_dir.mkdir(parents=True, exist_ok=True)
        with open(snapshot_path, "wb") as fh:
            pickle.dump(
                copy.deepcopy(self.forcefield if forcefield is None else forcefield), fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return snapshot_path

    def _trained_optimizer(self) -> BaseOptimizer:
        """The optimizer carrying the live training state (the trainer's own copy)."""
        return self.trainer.optimizer

    def _write_workflow_checkpoint(self, ff_dir: Path) -> Path:
        """Persist the completed-epoch forcefield, optimizer, and RNG states together."""
        checkpoint_path = ff_dir / "workflow_checkpoint.pkl"
        ff_dir.mkdir(parents=True, exist_ok=True)
        checkpoint: dict[str, Any] = {
            "forcefield": copy.deepcopy(self.forcefield),
            "optimizer_state": self._trained_optimizer().state_dict(),
            "workflow_rng_state": self.workflow_rng.getstate(),
            **self._checkpoint_state(),
        }
        with open(checkpoint_path, "wb") as fh:
            pickle.dump(checkpoint, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return checkpoint_path

    def _load_workflow_checkpoint(self, ff_dir: Path) -> Path:
        """Restore the state written by :meth:`_write_workflow_checkpoint`."""
        checkpoint_path = ff_dir / "workflow_checkpoint.pkl"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Workflow checkpoint {checkpoint_path} not found.")
        with open(checkpoint_path, "rb") as fh:
            checkpoint = pickle.load(fh)
        self.forcefield = checkpoint["forcefield"]
        self.optimizer = self._build_optimizer(self.forcefield)
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.workflow_rng.setstate(checkpoint["workflow_rng_state"])
        self._restore_checkpoint_state(checkpoint)
        return checkpoint_path

    def _checkpoint_state(self) -> dict[str, Any]:
        """Workflow-specific resume state stored beside the forcefield and optimizer."""
        return {}

    def _restore_checkpoint_state(self, checkpoint: dict[str, Any]) -> None:
        """Restore what :meth:`_checkpoint_state` stored."""

    def _run_post(self, spec: dict[str, Any], output_file: Path) -> Any:
        """Run one MPI post on ``self.resource_pool`` and load its pickle."""
        run_post(
            spec,
            self.resource_pool,
            run_dir=Path(spec["work_dir"]),
            python_exe=self.config.scheduler.python_exe or None,
        )
        if not output_file.exists():
            raise RuntimeError(f"Post-processing produced no output at {output_file}")
        with open(output_file, "rb") as handle:
            return pickle.load(handle)

    def _build_forcefield(self) -> Forcefield:
        """Load the runtime forcefield from ``system.forcefield_path`` via ``ReadLmpFF``."""
        cfg = self.config.system
        pair_style, sel_styles = parse_pair_style_options(cfg.pair_style)
        ff_path = self._resolve_config_path(cfg.forcefield_path)
        if ff_path is None:
            raise ValueError(
                f"system.forcefield_path is required for {self.config.training.method} workflows."
            )
        return ReadLmpFF(
            str(ff_path),
            pair_style,
            pair_typ_sel=sel_styles,
            cutoff=float(cfg.cutoff) if cfg.cutoff is not None else None,
            table_fit=cfg.table_fit or "multigaussian",
            table_fit_overrides=cfg.table_fit_overrides,
            topology_arrays=self.topology,
        )

    def _apply_forcefield_specs(self, forcefield: Forcefield) -> None:
        forcefield.apply_specs(
            mask_spec=self.config.system.forcefield_mask,
            bounds_spec=self.config.system.forcefield_bounds,
        )

    def _build_optimizer(
        self,
        forcefield: Forcefield,
        *,
        default_kind: str = "newton",
    ) -> BaseOptimizer:
        """Build an optimizer from ``self.config.training`` + forcefield params."""
        tcfg = self.config.training
        spec = str(
            tcfg.optimizer or tcfg.trainer or default_kind
        ).strip()
        token = spec.split()[0].lower() if spec else default_kind
        # Learning rate
        lr_raw = tcfg.lr
        if lr_raw is not None:
            lr = float(lr_raw)
        else:
            lr = 1.0 if default_kind == "newton" else 1.0e-3
        seed = tcfg.seed

        params = forcefield.param_array()
        mask = forcefield.param_mask

        # Parse weight_decay from spec string
        weight_decay = 0.0
        match = re.search(r"weight_decay\s*=?\s*([0-9.eE+-]+)", spec)
        if match is not None:
            weight_decay = float(match.group(1))
        elif token == "adamw":
            float_match = re.search(r"adamw\s+([0-9.eE+-]+)", spec.lower())
            if float_match is not None:
                weight_decay = float(float_match.group(1))

        clip_grad_value = None
        clip_match = re.search(
            r"clip_grad_value\s*=?\s*([0-9.eE+-]+)", spec
        )
        if clip_match is not None:
            clip_grad_value = float(clip_match.group(1))

        clip_grad_norm = None
        norm_clip_match = re.search(
            r"clip_grad_norm\s*=?\s*([0-9.eE+-]+)", spec
        )
        if norm_clip_match is not None:
            clip_grad_norm = float(norm_clip_match.group(1))

        if token in {"newton", "newtonraphson", "newton_raphson"}:
            return NewtonRaphsonOptimizer(L=params, mask=mask, lr=lr)
        if token in {"adam", "adammaskedoptimizer"}:
            return AdamMaskedOptimizer(L=params, mask=mask, lr=lr, seed=seed)
        if token in {"adamw", "adamwmaskedoptimizer"}:
            return AdamWMaskedOptimizer(
                L=params,
                mask=mask,
                lr=lr,
                seed=seed,
                weight_decay=weight_decay,
            )
        if token in {"rmsprop", "rmspropmaskedoptimizer"}:
            return RMSpropMaskedOptimizer(L=params, mask=mask, lr=lr)
        if token in {"sgd", "sgdmaskedoptimizer"}:
            clip_blocks = None
            if clip_grad_norm is not None:
                clip_blocks = [
                    (key.label(), block_slice.start, block_slice.stop)
                    for key, _potential, block_slice in forcefield.param_blocks()
                ]
            return SGDMaskedOptimizer(
                L=params,
                mask=mask,
                lr=lr,
                clip_grad_value=clip_grad_value,
                clip_grad_norm=clip_grad_norm,
                clip_blocks=clip_blocks,
            )
        raise ValueError(f"Unsupported optimizer/trainer spec: {spec!r}")

    def _build_resource_pool(
        self,
        *,
        sim_cmd: Optional[list] = None,
    ) -> ResourcePool:
        """Discover compute resources from environment.

        Parameters
        ----------
        sim_cmd : list of str, optional
            Simulation command tokens.  Sampling workflows derive this from
            ``sampling.engine_command``; FM workflows pass ``[]``.
        """
        cfg = self.config
        if sim_cmd is None:
            cmd = cfg.sampling.engine_command
            sim_cmd = shlex.split(cmd) if cmd else []
        mpirun_path = cfg.scheduler.mpirun_path or None
        raw_hosts = cfg.scheduler.extras.get("explicit_hosts")
        explicit_hosts = [
            (h["hostname"], tuple(h["cpu_ids"]))
            for h in raw_hosts
        ] if raw_hosts else None
        extra_env = cfg.scheduler.extras.get("extra_env")
        if extra_env is not None and not isinstance(extra_env, dict):
            extra_env = None
        intel_launch_mode = cfg.scheduler.extras.get(
            "intel_launch_mode", "mpmd",
        )
        return ResourcePool.discover(
            sim_cmd=sim_cmd,
            mpirun_path=mpirun_path,
            mpi_family=cfg.scheduler.mpi_family,
            explicit_hosts=explicit_hosts,
            extra_env=extra_env,
            intel_launch_mode=intel_launch_mode,
        )

    @abstractmethod
    def _build_trainer(self) -> Any:
        ...

    @abstractmethod
    def run(self) -> Any:
        """Run the workflow and return its workflow-specific result."""
        ...
