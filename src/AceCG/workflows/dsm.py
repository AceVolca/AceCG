"""DSMWorkflow -- denoising score matching on noisy reference coordinates."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..configs.models import ACGConfig
from ..io.logger import get_screen_logger
from .base import _run_workflow_cli
from .fm import FMWorkflow
from .sampling import resolve_aa_noise_sigma

logger = get_screen_logger("dsm")


class DSMWorkflow(FMWorkflow):
    """Iterative DSM workflow using noisy-coordinate synthetic force targets."""

    def __init__(self, config: ACGConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.beta = self._derive_beta()

    def _should_use_solver(self) -> bool:
        if self.config.training.fm_method == "solver":
            raise ValueError("DSM is iterative and does not support training.fm_method='solver'.")
        return False

    def run(self) -> Dict[str, Any]:
        """Execute iterative DSM training."""
        cfg = self.config
        start_epoch = int(cfg.training.start_epoch)
        n_epochs = int(cfg.training.n_epochs)
        results = []
        if start_epoch > 0:
            prev_ff_dir = self._checkpoint_dir_for_epoch(start_epoch - 1)
            prev_snapshot = prev_ff_dir / "workflow_checkpoint.pkl"
            if not prev_snapshot.exists():
                raise FileNotFoundError(
                    f"Cannot resume DSM from epoch {start_epoch}: "
                    f"checkpoint {prev_snapshot} not found."
                )
            self._load_workflow_checkpoint(prev_ff_dir)
            self.trainer_or_solver = self._build_trainer()
            logger.info(
                "Resuming DSM from epoch %d (loaded %s)",
                start_epoch,
                prev_snapshot,
            )

        for epoch in range(start_epoch, n_epochs):
            batch = self._run_post_accumulation(step_index=epoch)
            batch["step_index"] = epoch
            out = self.trainer_or_solver.step(batch)
            self.forcefield.update_params(self.trainer_or_solver.get_params())
            results.append(out)
            logger.info("Epoch %d: %s", epoch, out)
            ff_dir = self._checkpoint_dir_for_epoch(epoch)
            self._write_workflow_checkpoint(ff_dir)
            if self._validation_due_after_epoch(epoch):
                self._run_validation_blocking(
                    label=f"epoch_{epoch:04d}",
                    epoch=epoch,
                )
        if self._validation_enabled():
            last_epoch = n_epochs - 1
            if last_epoch < 0 or not self._validation_due_after_epoch(last_epoch):
                self._run_validation_blocking(label="final", epoch=last_epoch)
        tables = self._export_table_bundle() if results else {}
        return {
            "epochs": len(results),
            "results": results,
            "table_dir": str(self.output_dir / "tables"),
            "tables": tables,
            "validation": self._validation_result_payload(),
        }

    def _run_post_accumulation(self, *, step_index: int = 0) -> Dict[str, Any]:
        """Run DSM accumulation and return an FM-style statistics batch."""
        cfg = self.config
        work_dir = self.output_dir / f"dsm_step_{step_index:04d}"
        work_dir.mkdir(parents=True, exist_ok=True)

        ff_path = work_dir / "forcefield.pkl"
        with open(ff_path, "wb") as handle:
            pickle.dump(self.forcefield, handle, protocol=pickle.HIGHEST_PROTOCOL)

        output_file = work_dir / "dsm_batch.pkl"
        spec = self._aa_reference_spec(
            work_dir=work_dir,
            forcefield_path=ff_path,
            steps=[{"step_mode": "dsm", "name": "dsm", "output_file": str(output_file)}],
        )
        spec["step_index"] = int(step_index)
        spec["noise"] = self._dsm_noise_runtime_spec(step_index)
        batch = self._run_post(spec, output_file)
        self._scale_dsm_batch(batch)
        return batch

    def _dsm_noise_runtime_spec(self, step_index: int) -> Dict[str, Any]:
        noise = self.config.aa_ref.noise
        stage = int(step_index) // int(noise.update_interval)
        runtime = noise.to_runtime_dict()
        runtime["sigma"] = resolve_aa_noise_sigma(
            noise,
            n_epochs=int(self.config.training.n_epochs),
            stage=stage,
        )
        if float(runtime["sigma"]) <= 0.0:
            raise ValueError("DSM requires resolved noise sigma > 0.")
        runtime["seed"] = int(noise.seed) + int(stage)
        runtime["target"] = "dsm"
        runtime["beta"] = float(self.beta)
        if int(noise.subsample_per_epoch) > 0:
            runtime["subsample_seed"] = int(noise.seed) + int(step_index)
        return runtime

    def _scale_dsm_batch(self, batch: Dict[str, Any]) -> None:
        scale = float(self.beta) * float(self.beta)
        for key in ("JtJ", "Jty", "Jtf"):
            if key in batch:
                arr = np.asarray(batch[key])
                dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
                batch[key] = arr.astype(dtype, copy=False) * np.asarray(scale, dtype=dtype)
        for key in ("y_sumsq", "f_sumsq", "fty"):
            if key in batch:
                batch[key] = float(batch[key]) * scale

    def _checkpoint_dir_for_epoch(self, epoch: int) -> Path:
        """Return the DSM per-epoch checkpoint directory."""
        return self.output_dir / f"dsm_step_{int(epoch):04d}" / "ff"

    def _trained_optimizer(self):
        return self.trainer_or_solver.optimizer


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``acg-dsm`` entry point."""
    return _run_workflow_cli(
        DSMWorkflow,
        prog="acg-dsm",
        description="Run the AceCG DSM workflow.",
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
