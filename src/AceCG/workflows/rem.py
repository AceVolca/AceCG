"""REMWorkflow — Relative Entropy Minimization.

Single-sampler iteration loop: each epoch runs one free CG simulation,
computes CG energy-gradient statistics via MPI engine, and updates the
forcefield via ``REMTrainerAnalytic``.
"""

from __future__ import annotations

import pickle
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..configs.models import ACGConfig
from ..io.logger import get_screen_logger
from ..trainers.analytic.rem import REMTrainerAnalytic
from .base import _run_workflow_cli
from .sampling import AAStats, SamplingWorkflow

logger = get_screen_logger("rem")


class REMWorkflow(SamplingWorkflow):
    """Relative Entropy Minimization workflow.

    Adds on top of ``SamplingWorkflow``:
        trainer – ``REMTrainerAnalytic``
    """

    def __init__(self, config: ACGConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.optimizer = self._build_optimizer(self.forcefield)
        self.trainer = self._build_trainer()
        self.aa_data_strategy = self._build_aa_data_strategy()

    # ── builders ────────────────────────────────────────────────

    def _build_trainer(self) -> REMTrainerAnalytic:
        return REMTrainerAnalytic(
            forcefield=self.forcefield,
            optimizer=self.optimizer,
            beta=self.beta,
        )

    # ── run ─────────────────────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        """Execute the REM training loop."""
        cfg = self.config
        n_epochs = cfg.training.n_epochs
        start_epoch = cfg.training.start_epoch
        results = []
        need_hessian = bool(
            self.trainer.optimizer_accepts_hessian() or cfg.training.need_hessian
        )
        aa_data_strategy = self.aa_data_strategy
        if aa_data_strategy is None:
            raise RuntimeError("AA data strategy was not constructed.")
        constant_aa_stats = aa_data_strategy if isinstance(aa_data_strategy, AAStats) else None

        if start_epoch > 0:
            self._resume(start_epoch)

        for epoch in range(start_epoch, n_epochs):
            iter_dir = self.output_dir / f"iter_{epoch:04d}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            aa_stats = (
                constant_aa_stats
                if constant_aa_stats is not None
                else aa_data_strategy(self.forcefield, epoch=epoch)
            )

            # ── Phase 1: write FF ────────────────────────────────
            ff_dir = iter_dir / "ff"
            ff_dir.mkdir(exist_ok=True)
            self._write_forcefield(ff_dir)
            ff_snapshot_path = self._snapshot_forcefield(ff_dir)

            # ── Phase 2: sampler staging ─────────────────────────
            epoch_dir = iter_dir / "epoch"
            state = self.sampler.init_epoch(
                iteration_index=epoch,
                epoch_dir=epoch_dir,
                n_runs=1,
            )
            plan = state.replica_plans[0]
            self._copy_forcefield_bundle_to_run(ff_dir, plan.run_dir)

            # ── Phase 3: build task spec ─────────────────────────
            step: Dict[str, Any] = {
                "step_mode": "rem",
                "need_hessian": need_hessian,
                "output_file": "result.pkl",
            }
            self._apply_rem_statistics_options(step)
            xz_task = self._build_xz_task(
                plan,
                self._sampled_post_spec(plan, ff_snapshot_path, step),
                archive_trajectory=cfg.sampling.archive_trajectory,
            )

            # ── Phase 4: scheduler execution ─────────────────────
            iter_result = self.scheduler.run_iteration(
                xz_tasks=[xz_task],
                zbx_tasks=[],
                iter_dir=iter_dir,
            )
            if not iter_result.xz_ok:
                logger.error("REM xz sampling failed at epoch %d", epoch)
                break

            # ── Phase 5: read post result + train ────────────────
            output_path = plan.run_dir / "result.pkl"
            if not output_path.exists():
                raise RuntimeError(f"CG post-processing produced no output at {output_path}")
            with open(output_path, "rb") as fh:
                cg_stats = pickle.load(fh)

            batch = REMTrainerAnalytic.make_batch(
                energy_grad_CG=np.asarray(cg_stats["energy_grad_avg"], dtype=np.float64),
                energy_grad_AA=aa_stats.energy_grad,
                d2U_AA=aa_stats.d2U,
                d2U_CG=cg_stats.get("d2U_avg"),
                grad_outer_CG=cg_stats.get("grad_outer_avg"),
                unmasked_energy_grad_AA=aa_stats.unmasked_energy_grad,
                unmasked_energy_grad_CG=cg_stats.get("unmasked_energy_grad_avg"),
                optimizer_gradient_mode=self._optimizer_gradient_mode(),
                outside_aux_weight=self._outside_aux_weight(),
                allow_unmasked_optimizer_gradient=self._allow_unmasked_optimizer_gradient(),
                step_index=epoch,
            )
            step_out = self.trainer.step(batch, apply_update=True)
            self.forcefield.update_params(self.trainer.get_params())
            results.append(step_out)
            grad_norm = float(np.linalg.norm(step_out["grad"]))
            self.scalar_log.add_scalar("REM/grad_norm", grad_norm, epoch)
            logger.info("Epoch %d: grad_norm=%.6g", epoch, grad_norm)

            # ── Phase 6: sampler cleanup ─────────────────────────
            self.sampler.clean_epoch(state)
            self._write_workflow_checkpoint(ff_dir)
            if self._validation_due_after_epoch(epoch):
                self._run_validation_blocking(
                    label=f"epoch_{epoch:04d}",
                    epoch=epoch,
                    scheduler=self.scheduler,
                )

        self._write_final_forcefield()
        if self._validation_enabled():
            last_epoch = int(n_epochs) - 1
            if last_epoch < 0 or not self._validation_due_after_epoch(last_epoch):
                self._run_validation_blocking(
                    label="final",
                    epoch=last_epoch,
                    scheduler=self.scheduler,
                )

        return {
            "epochs": len(results),
            "results": results,
            "validation": self._validation_result_payload(),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-rem`` entry point."""
    return _run_workflow_cli(
        REMWorkflow,
        prog="acg-rem",
        description="Run the AceCG REM workflow.",
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
