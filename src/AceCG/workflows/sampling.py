"""SamplingWorkflow — base for all sampling-based workflows (REM, CDREM, CDFM, IBI).

Adds the runtime forcefield, sampler and scheduler construction, sampled-
trajectory post specs, the AA-data strategy, and checkpoint I/O on top of
``BaseWorkflow``.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from ..configs.energy_mask import normalize_energy_mask_spec
from ..configs.models import ACGConfig
from ..io.logger import get_screen_logger
from ..io.trajectory import format_for_path
from ..samplers.base import BaseSampler, InitConfigRecord
from ..schedulers.task_scheduler import TaskScheduler, TaskSpec
from ..topology.forcefield import Forcefield
from .base import BaseWorkflow

logger = get_screen_logger("sampling")

# Keys of the AA statistics pickle the AA pass writes (``aa_precompute/aa_stats.pkl``);
# ``aa_ref.all_atom_data_path`` reads the same file format.
_AA_GRAD_KEY = "energy_grad_avg"
_AA_HESS_KEY = "d2U_avg"


def resolve_aa_noise_sigma(noise: Any, *, n_epochs: int, stage: int) -> float:
    sigma0 = float(noise.sigma)
    sigma1 = sigma0 if noise.sigma_final is None else float(noise.sigma_final)
    if sigma0 == sigma1:
        return sigma0
    interval = max(int(noise.update_interval), 1)
    n_stages = max((int(n_epochs) + interval - 1) // interval, 1)
    progress = 0.0 if n_stages <= 1 else min(max(int(stage), 0), n_stages - 1) / float(n_stages - 1)
    schedule = str(noise.schedule).strip().lower()
    if schedule == "constant":
        return sigma0
    if schedule == "cosine":
        return sigma1 + 0.5 * (sigma0 - sigma1) * (1.0 + np.cos(np.pi * progress))
    if schedule == "exponential":
        if sigma0 <= 0.0 or sigma1 <= 0.0:
            return sigma1 if progress >= 1.0 else sigma0
        return sigma0 * ((sigma1 / sigma0) ** progress)
    raise ValueError(f"Unsupported aa_ref noise schedule {schedule!r}.")


@dataclass(frozen=True)
class AAStats:
    """All-atom reference derivative statistics for sampling workflows."""

    energy_grad: np.ndarray
    d2U: Optional[np.ndarray] = None
    gradient_convention: str = "physical"
    unmasked_energy_grad: Optional[np.ndarray] = None

    @staticmethod
    def _normalize_gradient_convention(value: Any) -> Optional[str]:
        """Normalize serialized gradient-convention labels."""
        if value is None:
            return None
        convention = str(value).strip()
        if not convention:
            return None
        return convention.lower()

    @classmethod
    def from_payload(
        cls,
        payload: Dict[str, Any],
        *,
        grad_key: str,
        hess_key: str,
        need_hessian: bool,
        label: str,
        expected_gradient_convention: Optional[str] = None,
    ) -> "AAStats":
        """Build AA statistics from a serialized payload.

        Parameters
        ----------
        payload : dict
            Source dictionary containing gradient and optional Hessian arrays.
        grad_key : str
            Key used to read the energy-gradient vector.
        hess_key : str
            Key used to read the Hessian matrix.
        need_hessian : bool
            Whether missing Hessian data should raise an error.
        label : str
            Human-readable label included in validation errors.
        expected_gradient_convention : str, optional
            Required gradient convention for the serialized payload.
        """
        if not isinstance(payload, dict):
            raise ValueError(f"{label} must be a dict, got {type(payload).__name__}.")
        if grad_key not in payload:
            raise KeyError(f"{label} must contain {grad_key!r}.")
        d2u_raw = payload.get(hess_key)
        if need_hessian and d2u_raw is None:
            raise KeyError(f"{label} must contain {hess_key!r} when Hessian data is required.")
        gradient_convention = cls._normalize_gradient_convention(
            payload.get("gradient_convention")
        )
        expected_gradient_convention = cls._normalize_gradient_convention(
            expected_gradient_convention
        )
        if expected_gradient_convention == "gauge_free" and not gradient_convention:
            raise KeyError(
                f"{label} must contain 'gradient_convention' for cached REM statistics. "
                "Accepted value is 'gauge_free'."
            )
        if (
            expected_gradient_convention is not None
            and gradient_convention is not None
            and gradient_convention != expected_gradient_convention
        ):
            raise ValueError(
                f"{label} uses gradient_convention={gradient_convention!r}, "
                f"expected {expected_gradient_convention!r}."
            )
        return cls(
            energy_grad=np.asarray(payload[grad_key], dtype=np.float64),
            d2U=None if d2u_raw is None else np.asarray(d2u_raw, dtype=np.float64),
            gradient_convention=gradient_convention or expected_gradient_convention or "physical",
            unmasked_energy_grad=None
            if payload.get("unmasked_energy_grad_avg") is None
            else np.asarray(payload["unmasked_energy_grad_avg"], dtype=np.float64),
        )


class SamplingWorkflow(BaseWorkflow):
    """Base class for sampling-based workflows (REM, CDREM, CDFM).

    Adds on top of ``BaseWorkflow``:
        forcefield      – ``Forcefield`` loaded from LAMMPS settings
        resource_pool   – discovered compute resources
        scheduler       – ``TaskScheduler`` for running sim + post tasks
        sampler         – ``BaseSampler`` for xz sampling
        beta            – inverse temperature (kcal/mol)^{-1}
        aa_data_strategy – ``AAStats`` or an epoch-aware AAStats callable
    """

    def __init__(self, config: ACGConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.forcefield = self._build_forcefield()
        if self.config.vp is not None and self.config.vp.vp_names:
            self.forcefield.set_vp_masks(self.config.vp.vp_names)
        self._apply_forcefield_specs(self.forcefield)
        self.resource_pool = self._build_resource_pool()
        self.scheduler = self._build_scheduler()
        self.sampler = self._build_sampler()
        self.beta = self._derive_beta()
        self.aa_data_strategy: Optional[AAStats | Callable[..., AAStats]] = None

    # ── builders ────────────────────────────────────────────────

    def _build_scheduler(self) -> TaskScheduler:
        cfg = self.config.scheduler
        return TaskScheduler(
            self.resource_pool,
            task_timeout=cfg.task_timeout,
            min_success_zbx=cfg.min_success_zbx,
            python_exe=cfg.python_exe,
            rng_seed=self.workflow_rng.randint(0, 2**31 - 1),
        )

    def _build_sampler(self) -> BaseSampler:
        cfg = self.config.sampling
        init_pool_groups = [
            [InitConfigRecord(path=p) for p in paths]
            for paths in self._glob_config_path_groups(cfg.init_config_pool)
        ]
        if cfg.init_config_pool is not None:
            empty_indices = [
                index for index, pool in enumerate(init_pool_groups) if not pool
            ]
            if empty_indices:
                raise ValueError(
                    "sampling.init_config_pool glob matched no files for "
                    f"pool index {empty_indices[0]}: {cfg.init_config_pool!r}"
                )
        init_pool = None
        if init_pool_groups:
            init_pool = (
                init_pool_groups[0]
                if len(init_pool_groups) == 1
                else init_pool_groups
            )
        sim_input = self._resolve_config_path(cfg.input)
        if sim_input is None:
            raise ValueError("sampling.input is required for sampling workflows.")
        return BaseSampler(
            sim_input=sim_input,
            sim_backend=cfg.sim_backend,
            init_config_pool=init_pool,
            init_config_pool_rounds=cfg.init_config_pool_rounds,
            replay_mode=cfg.replay_mode,
            rng=self.workflow_rng,
        )

    def _apply_sampling_trajectory_format(
        self,
        post_spec: Dict[str, Any],
        plan: Any,
    ) -> None:
        fmt = format_for_path(
            None,
            explicit_format=self.config.sampling.trajectory_format,
        )
        if fmt is None:
            fmt = format_for_path(
                None,
                explicit_format=getattr(plan, "trajectory_format", None),
            )
        if fmt is not None and fmt.upper() != "LAMMPSDUMP":
            post_spec["trajectory_format"] = fmt

    def _sampled_post_spec(
        self,
        plan: Any,
        forcefield_path: Path,
        step: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Post spec over one replica's sampled CG trajectory."""
        cfg = self.config
        post_spec: Dict[str, Any] = {
            "work_dir": str(plan.run_dir),
            "forcefield_path": str(forcefield_path),
            "topology": str(self._resolve_config_path(cfg.system.topology_file)),
            "trajectory": str(plan.trajectory_path),
            "exclude_bonded": cfg.system.exclude_bonded,
            "exclude_option": cfg.system.exclude_option,
            "cutoff": cfg.system.cutoff,
            "steps": [step],
        }
        if cfg.system.type_names is not None:
            post_spec["atom_type_name_aliases"] = cfg.system.type_names
        if cfg.vp is not None:
            post_spec["vp_names"] = list(cfg.vp.vp_names)
        self._apply_sampling_trajectory_format(post_spec, plan)
        self._apply_post_runtime_options(post_spec)
        return post_spec

    def _build_xz_task(
        self,
        plan: Any,
        post_spec: Dict[str, Any],
        *,
        archive_trajectory: bool,
    ) -> TaskSpec:
        """Free-CG sampling task whose post step runs on the replica's allocation."""
        cfg = self.config
        cpu, min_cores, preferred = self._elastic_core_bounds(cfg.sampling.ncores)
        return TaskSpec(
            task_class="xz",
            frame_id=None,
            run_dir=str(plan.run_dir.resolve()),
            cpu_cores=cpu,
            min_cores=min_cores,
            preferred_cores=preferred,
            sim_input=plan.input_script_path.name,
            sim_backend=cfg.sampling.sim_backend,
            sim_var=dict(cfg.sampling.sim_var),
            post_spec=post_spec,
            post_exec={"mode": "mpi"},
            archive_trajectory=archive_trajectory,
            trajectory_files=[str(plan.trajectory_path.relative_to(plan.run_dir))],
            single_host_only=False,
        )

    def _write_final_forcefield(self) -> Path:
        """LAMMPS bundle and pickle of the forcefield after the last update."""
        final_dir = self.output_dir / "final_ff"
        self._write_forcefield(final_dir)
        self._snapshot_forcefield(final_dir)
        return final_dir

    def _resume(self, start_epoch: int) -> None:
        """Restore the state completed by epoch ``start_epoch - 1``."""
        ff_dir = self.output_dir / f"iter_{start_epoch - 1:04d}" / "ff"
        self._load_workflow_checkpoint(ff_dir)
        self.trainer = self._build_trainer()
        logger.info("Resuming from epoch %d (loaded %s)", start_epoch, ff_dir)

    def _build_aa_data_strategy(self) -> AAStats | Callable[..., AAStats]:
        """Build AA-reference data as a constant object or per-epoch callable."""
        if not hasattr(self, "trainer"):
            raise AttributeError("AA data strategy requires a constructed trainer.")

        need_hessian = bool(
            self.trainer.optimizer_accepts_hessian() or self.config.training.need_hessian
        )
        cache_path = self._resolve_config_path(self.config.aa_ref.all_atom_data_path)
        training_method = str(self.config.training.method).strip().lower()
        expected_gradient_convention = "gauge_free" if training_method == "rem" else "physical"
        # AA gauge-free and physical energy gradients are cacheable under the
        # same condition (all active parameters enter their potentials linearly).
        is_cacheable = self.trainer.is_optimization_linear()
        noise_enabled = bool(getattr(self.config.aa_ref.noise, "enabled", False))

        if noise_enabled:
            if not self.config.aa_ref.trajectory_files:
                raise ValueError(
                    "aa_ref.trajectory_files is required when aa_ref noise is enabled."
                )
            aa_cache: Dict[int, AAStats] = {}
            aa_counter = count()

            def compute_noisy_aa_stats(
                forcefield: Forcefield,
                epoch: Optional[int] = None,
            ) -> AAStats:
                stage = self._aa_noise_stage(epoch)
                use_stage_cache = is_cacheable and self.config.aa_ref.noise.cache_policy == "stage"
                if use_stage_cache and stage in aa_cache:
                    return aa_cache[stage]
                if epoch is None:
                    suffix = next(aa_counter)
                    work_dir = self.output_dir / f"aa_noise_stage_{stage:04d}_{suffix:04d}"
                elif is_cacheable:
                    work_dir = self.output_dir / f"aa_noise_stage_{stage:04d}"
                else:
                    work_dir = self.output_dir / f"aa_recompute_{int(epoch):04d}"
                stats = self._run_aa_post(
                    work_dir=work_dir,
                    forcefield=forcefield,
                    need_hessian=need_hessian,
                    noise_spec=self._aa_noise_runtime_spec(stage, epoch=epoch),
                    gradient_convention=expected_gradient_convention,
                )
                if use_stage_cache:
                    aa_cache[stage] = stats
                return stats

            return compute_noisy_aa_stats

        if is_cacheable:
            if cache_path is not None:
                if not cache_path.exists():
                    raise FileNotFoundError(f"all_atom_data_path {cache_path!s} does not exist.")
                with open(cache_path, "rb") as fh:
                    payload = pickle.load(fh)
                return AAStats.from_payload(
                    payload,
                    grad_key=_AA_GRAD_KEY,
                    hess_key=_AA_HESS_KEY,
                    need_hessian=need_hessian,
                    label=f"AA data at {cache_path!s}",
                    expected_gradient_convention=expected_gradient_convention,
                )
            return self._run_aa_post(
                work_dir=self.output_dir / "aa_precompute",
                forcefield=self.forcefield,
                need_hessian=need_hessian,
                gradient_convention=expected_gradient_convention,
            )

        if not self.config.aa_ref.trajectory_files:
            raise ValueError(
                "Non-cacheable REM requires aa_ref.trajectory_files so AA statistics "
                "can be recomputed for the current forcefield each epoch."
            )

        aa_counter = count()

        def compute_aa_stats(
            forcefield: Forcefield,
            epoch: Optional[int] = None,
        ) -> AAStats:
            step_index = next(aa_counter) if epoch is None else int(epoch)
            return self._run_aa_post(
                work_dir=self.output_dir / f"aa_recompute_{step_index:04d}",
                forcefield=forcefield,
                need_hessian=need_hessian,
                gradient_convention=expected_gradient_convention,
            )

        return compute_aa_stats

    # ── FF write / snapshot helpers ─────────────────────────────

    def _aa_noise_stage(self, epoch: Optional[int]) -> int:
        noise = self.config.aa_ref.noise
        if epoch is None:
            return 0
        return int(epoch) // int(noise.update_interval)

    def _aa_noise_runtime_spec(
        self,
        stage: int,
        *,
        epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        noise = self.config.aa_ref.noise
        runtime = noise.to_runtime_dict()
        runtime["sigma"] = self._aa_noise_sigma(stage)
        runtime["seed"] = int(noise.seed) + int(stage)
        if int(noise.subsample_per_epoch) > 0:
            subsample_stage = int(stage) if epoch is None else int(epoch)
            runtime["subsample_seed"] = int(noise.seed) + subsample_stage
        return runtime

    def _aa_noise_sigma(self, stage: int) -> float:
        return resolve_aa_noise_sigma(
            self.config.aa_ref.noise,
            n_epochs=int(self.config.training.n_epochs),
            stage=stage,
        )

    def _write_forcefield(self, ff_dir: Path) -> Path:
        """Write the current runtime forcefield bundle under *ff_dir*."""
        return self._write_lammps_forcefield_bundle(ff_dir)

    def _checkpoint_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {"scheduler_state": self.scheduler.state_dict()}
        if self.sampler is not None:
            state["sampler_state"] = self.sampler.state_dict()
        return state

    def _restore_checkpoint_state(self, checkpoint: Dict[str, Any]) -> None:
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        if self.sampler is not None:
            self.sampler.load_state_dict(checkpoint["sampler_state"])

    def _elastic_core_bounds(
        self, explicit_ncores: Optional[int],
    ) -> tuple[int, int, int]:
        """Derive (cpu_cores, min_cores, preferred_cores).

        When the user pins ``ncores`` in the config, all three collapse to the
        same value — fixed-width placement.  Otherwise the bounds span the
        pool: ``min`` = smallest host, ``preferred`` = largest host.  This lets
        the Placer shrink a task onto a smaller available host instead of
        wedging at ``max(host.n_cpus)``.

        ``cpu_cores`` is the nominal default written into ``TaskSpec`` — the
        Placer overrides it at launch time with the actual allocation.
        """
        return self._core_bounds_from_pool(self.resource_pool, explicit_ncores)

    # ── AA engine post-processing helpers ───────────────────────

    def _run_aa_post(
        self,
        *,
        work_dir: Path,
        forcefield: Forcefield,
        need_hessian: bool,
        noise_spec: Optional[Dict[str, Any]] = None,
        gradient_convention: str = "physical",
    ) -> AAStats:
        """Run MPI engine in ``rem`` mode on AA reference trajectory.

        Returns ``AAStats`` for the provided forcefield.
        """
        work_dir.mkdir(parents=True, exist_ok=True)
        output_file = work_dir / "aa_stats.pkl"
        step: Dict[str, Any] = {
            "step_mode": self.config.training.method,
            "need_hessian": need_hessian,
            "output_file": str(output_file),
        }
        self._apply_rem_statistics_options(step)
        spec = self._aa_reference_spec(
            work_dir=work_dir,
            forcefield_path=self._snapshot_forcefield(work_dir / "ff", forcefield),
            steps=[step],
        )
        if noise_spec is not None:
            spec["noise"] = dict(noise_spec)
        aa_stats = self._run_post(spec, output_file)
        return AAStats.from_payload(
            aa_stats,
            grad_key=_AA_GRAD_KEY,
            hess_key=_AA_HESS_KEY,
            need_hessian=need_hessian,
            label=f"AA engine result at {output_file!s}",
            expected_gradient_convention=gradient_convention,
        )

    def _energy_mask_runtime_spec(self) -> Optional[dict[str, dict[str, float | None]]]:
        raw = self.config.training.extras.get("energy_mask")
        if raw in (None, False):
            return None
        return normalize_energy_mask_spec(raw)

    def _optimizer_gradient_mode(self) -> str:
        return str(
            self.config.training.extras.get("optimizer_gradient_mode", "masked")
        ).strip().lower()

    def _outside_aux_weight(self) -> float:
        return float(self.config.training.extras.get("outside_aux_weight", 1.0))

    def _allow_unmasked_optimizer_gradient(self) -> bool:
        return bool(
            self.config.training.extras.get("allow_unmasked_optimizer_gradient", False)
        )

    def _apply_rem_statistics_options(self, step: Dict[str, Any]) -> None:
        energy_mask = self._energy_mask_runtime_spec()
        if energy_mask is not None:
            step["energy_mask"] = energy_mask
        # Only request auxiliary unmasked statistics when the trainer may use
        # them for the optimizer step. The default masked mode keeps the
        # post-processing payload small.
        mode = self._optimizer_gradient_mode()
        if mode in {"hybrid_aux", "unmasked"}:
            step["need_aux_unmasked_energy_grad"] = True
