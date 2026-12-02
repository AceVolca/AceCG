"""Bound-constrained fluctuation matching for heterogeneous elastic networks.

The network energy is ``U = sum_e 0.5 k_e (r_e - r0_e)^2`` with ``r0`` the
distances in the average structure of the aligned reference trajectory, so the
average structure is the zero-force minimum for every set of springs: the
geometry is fixed and the model edge variances are ``v_e = u_e^T C u_e`` with
``C = kBT H^+`` at that structure (:mod:`AceCG.compute.henm`). The fit seeks
``k`` in ``[minimum_spring, maximum_spring]`` with ``v_e = t_e``, the reference
distance variance, on every free edge. An edge is pinned when its mismatch
pushes it further out of the bounds: at ``maximum_spring`` and still too
floppy (``v_e > t_e``), or at ``minimum_spring`` and still too stiff
(``v_e < t_e``).

These are the KKT conditions of the strictly convex problem

    min_k  Phi(k) = 0.5 sum_e k_e t_e - 0.5 kBT log det' H(k),

because ``dPhi/dk_e = (t_e - v_e) / 2``, so the fitted network is unique and
independent of the starting springs. With ``P = K^1/2 U^T H^+ U K^1/2``
(``P_ee = k_e v_e / kBT``) the variance sensitivity is
``k_e d v_e / d log k_f = -kBT (P o P)_ef``. Each iteration takes the
Newton-Raphson step of ``v(log k) = t`` over the free edges,
``(P o P) d log k = k (v - t) / kBT``. ``P o P`` is positive semidefinite, so
the step is a descent direction of ``Phi``; the full ``log k`` Hessian of
``Phi`` is ``(kBT/2) P o P + diag(k (t - v) / 2)``, whose second term
vanishes at a solution. Every spring changes by at most ``max_spring_ratio``
and the step is backtracked (Armijo) on ``Phi``. OpenMSCG's fixed point
``1/k <- 1/k - alpha (v - t)`` is a ``k^2``-scaled gradient step on the same
conditions and needs 1e4-1e5 times more iterations.

OpenMSCG instead takes ``r0`` as the mean pair distances, which no structure
realizes, and re-minimizes the geometry every iteration; that network energy
has several minima, and its fit depends on the starting springs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy import linalg, sparse

from ..compute.henm import (
    HeteroENMReference,
    connected_components,
    csr_times_dense,
    edge_covariance,
    edge_extension_matrix,
    grounded_coordinates,
    network_covariance,
    network_hessian,
    predicted_edge_variances,
    predicted_site_rmsf,
)
from ..configs.henm_config import HeteroENMSettings
from ..potentials.harmonic import HarmonicPotential
from ..topology.forcefield import Forcefield
from ..topology.types import InteractionKey
from ..units import K_B_KCAL_PER_MOL_K


# Armijo sufficient-decrease fraction and the halvings before "no_descent".
_ARMIJO = 1.0e-4
_MAX_HALVINGS = 40


@dataclass
class HeteroENMResult:
    """One fitted network: springs on the edges of ``reference``.

    The edges, rest lengths, reference fluctuations and average structure are
    those of ``reference``. ``pinned`` is ``-1`` for edges pinned at
    ``minimum_spring``, ``+1`` at
    ``maximum_spring``, ``0`` for free edges. ``termination`` is
    ``"converged"`` (every free edge matches its reference variance),
    ``"max_iterations"``, or ``"no_descent"`` (the line search found no
    decrease of ``Phi``). ``mismatch_history`` holds the largest relative
    variance mismatch ``|v_e - t_e| / t_e`` over the free edges, per iteration.
    ``floppy_modes`` counts zero modes beyond the rigid-body motion of each
    connected component; ``underconstrained_sites`` are the sites with fewer
    than three edges.
    """

    reference: HeteroENMReference
    spring_constants: np.ndarray
    matched_fluctuations: np.ndarray
    predicted_site_rmsf: np.ndarray
    pinned: np.ndarray
    termination: str
    iterations: int
    mismatch_history: Tuple[float, ...]
    nullity: int
    floppy_modes: int
    underconstrained_sites: Tuple[int, ...]
    component_sizes: Tuple[int, ...]

    @property
    def converged(self) -> bool:
        return self.termination == "converged"

    @property
    def pinned_at_minimum(self) -> int:
        return int(np.count_nonzero(self.pinned < 0))

    @property
    def pinned_at_maximum(self) -> int:
        return int(np.count_nonzero(self.pinned > 0))


@dataclass
class _Network:
    """The harmonic model of one spring set at the average structure."""

    coordinates: np.ndarray
    covariance: np.ndarray
    edge_variance: np.ndarray


def fit_hetero_enm(
    reference: HeteroENMReference,
    settings: Optional[HeteroENMSettings] = None,
    initial_k: Optional[np.ndarray] = None,
    progress: Optional[Callable[[int, float, np.ndarray], None]] = None,
) -> HeteroENMResult:
    """Fit bounded network springs to the reference edge variances.

    ``initial_k`` restarts a previous fit. ``progress(iteration, mismatch,
    pinned)`` is called once per iteration with the largest free-edge relative
    mismatch and the per-edge pin state.
    """
    settings = settings or HeteroENMSettings()
    lower, upper = settings.minimum_spring, settings.maximum_spring
    if initial_k is None:
        springs = np.full(reference.edges.shape[0], settings.initial_spring, dtype=np.float64)
    else:
        # Restart springs come from a file written under possibly other bounds.
        springs = np.array(initial_k, dtype=np.float64)
        if not np.all((springs >= lower) & (springs <= upper)):
            raise ValueError("initial_k lies outside [minimum_spring, maximum_spring]")

    edges = reference.edges
    temperature = reference.temperature
    kbt = K_B_KCAL_PER_MOL_K * temperature
    target = np.square(reference.distance_std)
    coordinates = reference.average_structure - np.mean(reference.average_structure, axis=0)
    keep = grounded_coordinates(
        network_hessian(coordinates, edges, springs), settings.null_tolerance
    )
    network = _network(coordinates, edges, springs, keep, temperature)
    history = []
    termination = "max_iterations"
    for iteration in range(settings.max_iterations + 1):
        mismatch = network.edge_variance - target
        pinned = _pinned_edges(springs, mismatch, lower, upper)
        free = pinned == 0
        worst = float(np.max(np.abs(mismatch[free]) / target[free], initial=0.0))
        history.append(worst)
        if progress is not None:
            progress(iteration, worst, pinned)
        if worst <= settings.fluctuation_tolerance:
            termination = "converged"
            break
        if iteration == settings.max_iterations:
            break
        updated = _newton_update(edges, network, springs, target, free, kbt, settings)
        if updated is None:
            termination = "no_descent"
            break
        springs = updated
        network = _network(coordinates, edges, springs, keep, temperature)

    components = connected_components(reference.n_sites, edges)
    rigid_modes = sum(_rigid_body_modes(coordinates[component]) for component in components)
    nullity = coordinates.size - keep.size
    degree = np.bincount(edges.reshape(-1), minlength=reference.n_sites)
    return HeteroENMResult(
        reference=reference,
        spring_constants=springs,
        matched_fluctuations=np.sqrt(network.edge_variance),
        predicted_site_rmsf=predicted_site_rmsf(
            network.covariance, network_hessian(coordinates, edges, springs), keep, temperature
        ),
        pinned=pinned,
        termination=termination,
        iterations=len(history) - 1,
        mismatch_history=tuple(history),
        nullity=nullity,
        floppy_modes=nullity - rigid_modes,
        underconstrained_sites=tuple(int(site) for site in np.flatnonzero(degree < 3)),
        component_sizes=tuple(int(component.size) for component in components),
    )


def hetero_enm_forcefield(result: HeteroENMResult) -> Forcefield:
    """The fitted network as an ordinary AceCG Forcefield, one bond key per edge.

    Every site is its own type ``CG<i>`` (1-based), so the endpoint key
    ``bond(CG<i>, CG<j>)`` already gives each edge its own spring. Keys follow
    edge order. ``HarmonicPotential`` uses the LAMMPS ``E = K (r - r0)^2``
    convention, hence ``K = k / 2`` for the network's ``0.5 k (r - r0)^2``.
    """
    data = {}
    for (left, right), spring, rest in zip(
        result.reference.edges, result.spring_constants, result.reference.rest_length
    ):
        key = InteractionKey.bond(f"CG{int(left) + 1}", f"CG{int(right) + 1}")
        data[key] = [HarmonicPotential(*key.types, k=float(spring) / 2.0, r0=float(rest))]
    return Forcefield(data)


def _rigid_body_modes(positions: np.ndarray) -> int:
    """3 for a lone site, 5 for collinear sites (no spin about their line), else 6."""
    if positions.shape[0] == 1:
        return 3
    spread = np.linalg.svd(positions - positions.mean(axis=0), compute_uv=False)
    return 5 if spread[1] <= 1.0e-8 * spread[0] else 6


def _pinned_edges(
    springs: np.ndarray, mismatch: np.ndarray, lower: float, upper: float
) -> np.ndarray:
    """``-1`` at the lower bound and too stiff, ``+1`` at the upper bound and too floppy."""
    pinned = np.zeros(springs.size, dtype=np.int8)
    pinned[(springs <= lower) & (mismatch < 0.0)] = -1
    pinned[(springs >= upper) & (mismatch > 0.0)] = 1
    return pinned


def _newton_update(
    edges: np.ndarray,
    network: _Network,
    springs: np.ndarray,
    target: np.ndarray,
    free: np.ndarray,
    kbt: float,
    settings: HeteroENMSettings,
) -> Optional[np.ndarray]:
    """Projected, step-limited Newton update of ``log k``; ``None`` without descent.

    The free block solves ``(P o P) d log k = k (v - t) / kBT``; pinned edges
    stay put, so ``P`` is formed for the free edges only. Each component of
    the step is limited to ``log(max_spring_ratio)`` and the result is clipped
    to the bounds.
    """
    root = np.sqrt(springs[free])
    system = edge_covariance(network.coordinates, edges[free], network.covariance)
    system *= root[:, None]
    system *= root[None, :] / kbt
    np.square(system, out=system)
    log_step = np.zeros_like(springs)
    # The system is symmetric: its transpose is the same matrix in the
    # Fortran order LAPACK solves in place, without a copy.
    log_step[free] = linalg.solve(
        system.T,
        (springs * (network.edge_variance - target) / kbt)[free],
        assume_a="pos",
        overwrite_a=True,
    )
    del system
    step_limit = float(np.log(settings.max_spring_ratio))
    gradient = 0.5 * (target - network.edge_variance)
    scale = 1.0
    for _ in range(_MAX_HALVINGS):
        trial = np.clip(
            springs * np.exp(np.clip(scale * log_step, -step_limit, step_limit)),
            settings.minimum_spring,
            settings.maximum_spring,
        )
        decrease = float(gradient @ (trial - springs))
        if decrease < 0.0 and (
            _objective_change(network, edges, trial - springs, target, kbt) <= _ARMIJO * decrease
        ):
            return trial
        scale *= 0.5
    return None


def _objective_change(
    network: _Network, edges: np.ndarray, change: np.ndarray, target: np.ndarray, kbt: float
) -> float:
    """``Phi(k + change) - Phi(k)`` at the network's geometry.

    The null space of ``H`` belongs to the geometry, so by the matrix
    determinant lemma ``log det'`` changes by ``log det(I + dH C / kBT)``,
    with ``C / kBT`` any generalized inverse of ``H``: Sylvester's identity
    turns it into ``det(I + diag(change) U^T C U / kBT)``, and ``U^T C U`` is
    the same for all of them. This keeps full precision however small the
    step, where the difference of two log-determinants loses it near
    convergence. ``dH = U diag(change) U^T`` is sparse, so forming ``dH C``
    costs a few sparse rows per edge instead of a dense ``3n`` product.
    """
    moved = np.flatnonzero(change)
    extension = edge_extension_matrix(network.coordinates, edges[moved])
    hessian_change = (extension.T @ sparse.diags(change[moved]) @ extension).tocsr()
    jump = csr_times_dense(hessian_change, network.covariance)
    jump /= kbt
    jump[np.diag_indices_from(jump)] += 1.0
    sign, log_ratio = np.linalg.slogdet(jump)
    if sign <= 0.0:
        # Only round-off on a step that nearly removes a mode; reject it.
        return np.inf
    return 0.5 * float(change @ target) - 0.5 * kbt * log_ratio


def _network(
    coordinates: np.ndarray,
    edges: np.ndarray,
    springs: np.ndarray,
    keep: np.ndarray,
    temperature: float,
) -> _Network:
    covariance = network_covariance(coordinates, edges, springs, keep, temperature)
    return _Network(
        coordinates=coordinates,
        covariance=covariance,
        edge_variance=predicted_edge_variances(coordinates, edges, covariance),
    )


__all__ = ["HeteroENMResult", "fit_hetero_enm", "hetero_enm_forcefield"]
