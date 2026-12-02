"""Iterative Boltzmann inversion (IBI) as an ordinary AceCG trainer.

The IBI update ``U <- U + lr * k_B T ln(g_CG / g_target)`` acts on the
Forcefield parameter vector. For each interaction the (filled, smoothed,
tapered) log-ratio correction is differentiated into a force correction and
least-squares projected onto that interaction's force basis (outside the
sampled overlap the potential is asked not to change); the optimizer
then steps with ``grad = -projection``, so plain SGD with learning rate ``lr``
is exactly damped IBI.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from ...analysis.boltzmann import (
    BoltzmannRegularization,
    distribution_coordinates,
    fill_unsupported,
    force_from_potential,
    is_periodic,
    smooth,
    supported_bins,
)
from ...analysis.rdf import DistributionResult
from ...fitters.fit_inverse_boltzmann import fit_force_coefficients, force_basis_blocks
from ...topology.types import InteractionKey
from ..base import BaseTrainer


class IBITrainerAnalytic(BaseTrainer):
    """Damped IBI update on the trainer-owned Forcefield.

    Parameters
    ----------
    forcefield, optimizer, beta
        As for :class:`BaseTrainer`; ``beta = 1/(k_B T)`` sets the update scale.
    regularization
        Probability floor, count threshold, and Savitzky-Golay smoothing of the
        log ratio (``maximum_force`` and ``legacy_coordinate_pmf`` only affect IB).
    taper_bins
        Pairs only: taper the correction linearly to zero over the last
        supported target bins (the cutoff side).
    minimum_support_fraction
        Fail when the sampled ensemble covers less of the target support.
    """

    def __init__(
        self,
        forcefield,
        optimizer,
        beta: float,
        *,
        regularization: BoltzmannRegularization = BoltzmannRegularization(),
        taper_bins: int = 0,
        minimum_support_fraction: float = 0.0,
        logger=None,
    ) -> None:
        super().__init__(forcefield, optimizer, beta=beta, logger=logger)
        if taper_bins < 0:
            raise ValueError("taper_bins must be non-negative")
        if not 0.0 <= minimum_support_fraction <= 1.0:
            raise ValueError("minimum_support_fraction must be between zero and one")
        self.regularization = regularization
        self.taper_bins = int(taper_bins)
        self.minimum_support_fraction = float(minimum_support_fraction)

    @staticmethod
    def make_batch(
        target: Mapping[InteractionKey, DistributionResult],
        sampled: Mapping[InteractionKey, DistributionResult],
        *,
        step_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        missing = set(target) - set(sampled)
        if missing:
            raise ValueError(
                "sampled distributions miss target interactions: "
                f"{sorted(key.label() for key in missing)}"
            )
        return {"target": dict(target), "sampled": dict(sampled), "step_index": step_index}

    def step(self, batch: Dict[str, Any], apply_update: bool = True) -> Dict[str, Any]:
        target: Mapping[InteractionKey, DistributionResult] = batch["target"]
        sampled: Mapping[InteractionKey, DistributionResult] = batch["sampled"]
        keys = sorted(target, key=lambda key: key.label())
        blocks = force_basis_blocks(self.forcefield, keys)
        kT = 1.0 / float(self.beta)

        grad = np.zeros(self.forcefield.n_params(), dtype=np.float64)
        reports: dict[str, dict[str, float]] = {}
        before: dict[InteractionKey, np.ndarray] = {}
        for key in keys:
            potential, block = blocks[key]
            x, correction, overlap, report = self._correction(
                key, target[key], sampled[key], kT
            )
            periodic = is_periodic(target[key])
            grad[block] = -fit_force_coefficients(
                potential,
                x,
                force_from_potential(x, correction, periodic=periodic),
                overlap,
                periodic=periodic,
                exterior="zero",
            )
            before[key] = potential.value(x)
            reports[key.label()] = report

        update = self._optimizer_step(grad, apply_update=apply_update)

        for key in keys:
            potential, _ = blocks[key]
            x = distribution_coordinates(target[key])
            support = supported_bins(target[key], self.regularization.minimum_count)
            delta = (potential.value(x) - before[key])[support]
            if key.style != "pair":
                delta = delta - np.mean(delta)  # bonded gauge is arbitrary
            reports[key.label()]["rms_potential_update"] = float(np.sqrt(np.mean(delta**2)))
            reports[key.label()]["maximum_potential_update"] = float(np.max(np.abs(delta)))

        values = list(reports.values())
        return {
            "grad": grad,
            "update": update,
            "step_index": batch.get("step_index"),
            "interactions": reports,
            "weighted_rms_distribution_error": max(
                r["weighted_rms_distribution_error"] for r in values
            ),
            "integrated_absolute_error": max(r["integrated_absolute_error"] for r in values),
            "rms_potential_update": max(r["rms_potential_update"] for r in values),
            "maximum_potential_update": max(r["maximum_potential_update"] for r in values),
            "minimum_support_fraction": min(r["support_fraction"] for r in values),
        }

    def _correction(
        self,
        key: InteractionKey,
        target: DistributionResult,
        sampled: DistributionResult,
        kT: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """Undamped correction ``k_B T ln(g_CG / g_target)`` and the bins that support it."""
        x = distribution_coordinates(target)
        if (
            target.mode != sampled.mode
            or target.variable != sampled.variable
            or distribution_coordinates(sampled).shape != x.shape
            or not np.allclose(distribution_coordinates(sampled), x, rtol=0.0, atol=1.0e-9)
        ):
            raise ValueError(f"{key.label()}: target and sampled distributions use different grids")
        reg = self.regularization
        tv = np.asarray(target.values, dtype=np.float64)
        sv = np.asarray(sampled.values, dtype=np.float64)
        target_support = supported_bins(target, reg.minimum_count)
        overlap = target_support & supported_bins(sampled, reg.minimum_count)
        target_bins = int(np.count_nonzero(target_support))
        if target_bins == 0:
            raise ValueError(f"{key.label()}: target distribution has no support")
        support_fraction = float(np.count_nonzero(overlap)) / target_bins
        if not np.any(overlap) or support_fraction < self.minimum_support_fraction:
            raise ValueError(
                f"{key.label()}: sampled support overlap {support_fraction:.6f} is below "
                f"{self.minimum_support_fraction:.6f}"
            )

        periodic = is_periodic(target)
        floor = reg.probability_floor
        log_ratio = np.log(np.maximum(sv, floor)) - np.log(np.maximum(tv, floor))
        log_ratio = fill_unsupported(x, log_ratio, overlap, periodic=periodic)
        log_ratio = smooth(
            log_ratio, window=reg.smoothing_window, order=reg.smoothing_order, periodic=periodic
        )
        if self.taper_bins and key.style == "pair":
            tail = np.flatnonzero(target_support)[-self.taper_bins:]
            log_ratio[tail] *= np.linspace(1.0, 0.0, tail.size + 1)[1:]

        widths = np.diff(np.asarray(target.edges, dtype=np.float64))
        weights = np.where(target_support, tv * widths, 0.0)
        error = sv - tv
        report = {
            # Relative to the target, so pair RDFs and per-Angstrom or per-degree
            # bonded PDFs share one dimensionless convergence gate.
            "weighted_rms_distribution_error": float(
                np.sqrt(np.sum(weights * error**2) / np.sum(weights * tv**2))
            ),
            "integrated_absolute_error": float(
                np.sum(np.abs(error[target_support]) * widths[target_support])
                / np.sum(tv[target_support] * widths[target_support])
            ),
            "support_fraction": support_fraction,
        }
        return x, kT * log_ratio, overlap, report


__all__ = ["IBITrainerAnalytic"]
