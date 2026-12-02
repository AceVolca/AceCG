"""Inverse Boltzmann (IB) initialization and iterative Boltzmann inversion (IBI).

Both methods act on the ordinary force-basis Forcefield read from
``system.forcefield_path`` (with ``system.table_fit = bspline``); the LAMMPS
table grids come from the tables that settings file references.

* ``IBWorkflow`` fits the trainable interactions once to the inverse-Boltzmann
  mean forces of the target distributions and writes the LAMMPS bundle.
* ``IBIWorkflow`` is a sampling workflow like REM. Each epoch samples the
  current forcefield, accumulates the sampled distributions with the
  ``step_mode = "rdf"`` post step on the replica's allocation, and lets
  ``IBITrainerAnalytic`` take one damped IBI step (damping = ``training.lr``).

The target distributions are the AA reference statistics: computed once from
the ``[aa_ref]`` trajectories through the same distributed post, or read from
the pickle at ``aa_ref.all_atom_data_path`` (for example a previous run's
``aa_precompute/aa_distributions.pkl``).
"""

from __future__ import annotations

import pickle
import sys
from typing import Any, Dict, Optional, Sequence

from ..analysis.boltzmann import BoltzmannRegularization
from ..analysis.rdf import DistributionResult
from ..configs.models import ACGConfig, IBIConfig
from ..fitters.fit_inverse_boltzmann import fit_inverse_boltzmann
from ..io.logger import get_screen_logger
from ..topology.types import InteractionKey
from ..trainers.analytic.ibi import IBITrainerAnalytic
from .base import BaseWorkflow, _run_workflow_cli
from .sampling import SamplingWorkflow

logger = get_screen_logger("ibi")


def _regularization(ibi: IBIConfig) -> BoltzmannRegularization:
    return BoltzmannRegularization(
        probability_floor=ibi.probability_floor,
        minimum_count=ibi.minimum_count,
        smoothing_window=ibi.smoothing_window,
        smoothing_order=ibi.smoothing_order,
        maximum_force=ibi.maximum_force,
        legacy_coordinate_pmf=ibi.legacy_coordinate_pmf,
    )


def _distribution_step(
    ibi: IBIConfig, keys: Sequence[InteractionKey], output_file: str
) -> Dict[str, Any]:
    """The ``rdf`` post step that histograms ``keys`` (angles in degrees)."""
    return {
        "step_mode": "rdf",
        "interaction_keys": [key.label() for key in keys],
        "pair_r_min": ibi.pair_r_min,
        "bond_r_min": ibi.bond_r_min,
        "r_max": ibi.r_max,
        "nbins_pair": ibi.nbins_pair,
        "nbins_bond": ibi.nbins_bond,
        "nbins_angle": ibi.nbins_angle,
        "nbins_dihedral": ibi.nbins_dihedral,
        "output_file": output_file,
    }


def _target_distributions(
    workflow: BaseWorkflow,
) -> Dict[InteractionKey, DistributionResult]:
    """AA target distributions for every trainable interaction of ``workflow.forcefield``."""
    cfg = workflow.config
    forcefield = workflow.forcefield
    keys = [key for key, active in forcefield.derive_l1_mask(forcefield.param_mask).items() if active]
    if not keys:
        raise ValueError("IB/IBI found no trainable interaction in system.forcefield_path.")
    cache = workflow._resolve_config_path(cfg.aa_ref.all_atom_data_path)
    if cache is not None:
        with open(cache, "rb") as handle:
            target = pickle.load(handle)
    else:
        work_dir = workflow.output_dir / "aa_precompute"
        output_file = work_dir / "aa_distributions.pkl"
        spec = workflow._aa_reference_spec(
            work_dir=work_dir,
            forcefield_path=workflow._snapshot_forcefield(work_dir / "ff"),
            steps=[_distribution_step(cfg.ibi, keys, str(output_file))],
        )
        target = workflow._run_post(spec, output_file)
    missing = [key.label() for key in keys if key not in target]
    if missing:
        raise ValueError(f"target distributions miss trainable interactions: {missing}")
    return {key: target[key] for key in keys}


class IBWorkflow(BaseWorkflow):
    """One-shot inverse-Boltzmann fit of the trainable interactions."""

    def __init__(self, config: ACGConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.forcefield = self._build_forcefield()
        self._apply_forcefield_specs(self.forcefield)
        self.resource_pool = self._build_resource_pool(sim_cmd=[])

    def _build_trainer(self) -> None:
        """IB is a closed-form fit; there is no iterative trainer."""
        return None

    def run(self) -> Dict[str, Any]:
        cfg = self.config
        target = _target_distributions(self)
        fit_inverse_boltzmann(
            self.forcefield,
            target,
            temperature=float(cfg.training.temperature),
            regularization=_regularization(cfg.ibi),
            inner_repulsive_force=cfg.ibi.inner_repulsive_force,
        )
        ff_dir = self.output_dir / "ff"
        settings = self._write_lammps_forcefield_bundle(ff_dir)
        self._snapshot_forcefield(ff_dir)
        logger.info("IB forcefield for %d interactions written to %s", len(target), settings)
        return {"forcefield": str(settings), "interactions": [key.label() for key in target]}


class IBIWorkflow(SamplingWorkflow):
    """Iterative Boltzmann inversion on the sampling-workflow spine.

    Adds on top of ``SamplingWorkflow``:
        trainer           – ``IBITrainerAnalytic``
        aa_data_strategy  – the constant target distributions
        history           – per-epoch convergence records (kept in checkpoints)
    """

    def __init__(self, config: ACGConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.optimizer = self._build_optimizer(self.forcefield)
        self.trainer = self._build_trainer()
        self.aa_data_strategy = _target_distributions(self)
        self.history: list[Dict[str, Any]] = []
        self.consecutive_converged = 0

    def _build_optimizer(self, forcefield, *, default_kind: str = "sgd"):
        # Plain SGD with learning rate ``training.lr`` is damped IBI.
        return super()._build_optimizer(forcefield, default_kind=default_kind)

    def _build_trainer(self) -> IBITrainerAnalytic:
        ibi = self.config.ibi
        return IBITrainerAnalytic(
            forcefield=self.forcefield,
            optimizer=self.optimizer,
            beta=self.beta,
            regularization=_regularization(ibi),
            taper_bins=ibi.taper_bins,
            minimum_support_fraction=ibi.minimum_support_fraction,
        )

    def _checkpoint_state(self) -> Dict[str, Any]:
        return {
            **super()._checkpoint_state(),
            "ibi_history": list(self.history),
            "ibi_consecutive_converged": self.consecutive_converged,
        }

    def _restore_checkpoint_state(self, checkpoint: Dict[str, Any]) -> None:
        super()._restore_checkpoint_state(checkpoint)
        self.history = list(checkpoint["ibi_history"])
        self.consecutive_converged = int(checkpoint["ibi_consecutive_converged"])

    def run(self) -> Dict[str, Any]:
        cfg = self.config
        ibi = cfg.ibi
        start_epoch = cfg.training.start_epoch
        if start_epoch > 0:
            self._resume(start_epoch)
        target = self.aa_data_strategy
        status = "maximum_epochs"

        for epoch in range(start_epoch, cfg.training.n_epochs):
            iter_dir = self.output_dir / f"iter_{epoch:04d}"
            ff_dir = iter_dir / "ff"
            self._write_forcefield(ff_dir)
            ff_snapshot_path = self._snapshot_forcefield(ff_dir)

            state = self.sampler.init_epoch(
                iteration_index=epoch, epoch_dir=iter_dir / "epoch", n_runs=1
            )
            plan = state.replica_plans[0]
            self._copy_forcefield_bundle_to_run(ff_dir, plan.run_dir)
            step = _distribution_step(ibi, list(target), "result.pkl")
            task = self._build_xz_task(
                plan,
                self._sampled_post_spec(plan, ff_snapshot_path, step),
                archive_trajectory=cfg.sampling.archive_trajectory,
            )
            iter_result = self.scheduler.run_iteration(
                xz_tasks=[task], zbx_tasks=[], iter_dir=iter_dir
            )
            if not iter_result.xz_ok:
                raise RuntimeError(f"IBI sampling failed at epoch {epoch}")
            with open(plan.run_dir / "result.pkl", "rb") as handle:
                sampled = pickle.load(handle)

            out = self.trainer.step(
                IBITrainerAnalytic.make_batch(target, sampled, step_index=epoch)
            )
            self.forcefield.update_params(self.trainer.get_params())
            converged = (
                out["weighted_rms_distribution_error"] <= ibi.weighted_rms_tolerance
                and out["rms_potential_update"] <= ibi.update_rms_tolerance
            )
            self.consecutive_converged = self.consecutive_converged + 1 if converged else 0
            self.history.append(
                {
                    "epoch": epoch,
                    "weighted_rms_distribution_error": out["weighted_rms_distribution_error"],
                    "integrated_absolute_error": out["integrated_absolute_error"],
                    "rms_potential_update": out["rms_potential_update"],
                    "maximum_potential_update": out["maximum_potential_update"],
                    "minimum_support_fraction": out["minimum_support_fraction"],
                    "interactions": out["interactions"],
                    "consecutive_converged": self.consecutive_converged,
                }
            )
            for name in (
                "weighted_rms_distribution_error",
                "rms_potential_update",
                "minimum_support_fraction",
            ):
                self.scalar_log.add_scalar(f"IBI/{name}", out[name], epoch)
            logger.info(
                "Epoch %d: weighted RMS g error %.4g, RMS update %.4g kcal/mol, "
                "min support %.3f, converged %d/%d",
                epoch,
                out["weighted_rms_distribution_error"],
                out["rms_potential_update"],
                out["minimum_support_fraction"],
                self.consecutive_converged,
                ibi.consecutive_iterations,
            )

            self.sampler.clean_epoch(state)
            self._write_workflow_checkpoint(ff_dir)
            if self._validation_due_after_epoch(epoch):
                self._run_validation_blocking(
                    label=f"epoch_{epoch:04d}", epoch=epoch, scheduler=self.scheduler
                )
            if self.consecutive_converged >= ibi.consecutive_iterations:
                status = "converged"
                break

        final_dir = self._write_final_forcefield()
        last_epoch = self.history[-1]["epoch"] if self.history else start_epoch - 1
        if self._validation_enabled() and not self._validation_due_after_epoch(last_epoch):
            self._run_validation_blocking(
                label="final", epoch=last_epoch, scheduler=self.scheduler
            )
        return {
            "status": status,
            "epochs": len(self.history),
            "history": self.history,
            "final_forcefield": str(final_dir),
            "validation": self._validation_result_payload(),
        }


def ib_main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-ib`` entry point."""
    return _run_workflow_cli(
        IBWorkflow,
        prog="acg-ib",
        description="Inverse-Boltzmann fit of a force-basis forcefield to target distributions.",
        argv=argv,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-ibi`` entry point."""
    return _run_workflow_cli(
        IBIWorkflow,
        prog="acg-ibi",
        description="Iterative Boltzmann inversion over the standard sampling stack.",
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["IBWorkflow", "IBIWorkflow", "ib_main", "main"]
