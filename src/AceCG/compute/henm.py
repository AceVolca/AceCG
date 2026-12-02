"""Streaming reference moments and linear-algebra kernels for HeteroENM.

The reference is the average structure of the rigidly aligned trajectory
plus, for every candidate pair, the variance of its distance. The network
energy is ``U = sum_e 0.5 * k_e * (r_e - r0_e)^2`` with ``r0`` the
average-structure distances, so the average structure is a zero-force
minimum for every set of springs and the network geometry never changes.

Candidate pairs come from one neighbor search on a reference frame at the
largest cutoff plus a skin (:func:`henm_reference_moments`), so one read of
the trajectory suffices; the pair moments take O(pairs) storage, not O(n^2),
and the average structure is iterated over the frames held in memory
(:func:`procrustes_average`).

The elastic Hessian ``H = sum_e k_e g_e g_e^T`` has, per edge ``e = (i, j)``
with unit vector ``d_e = (x_i - x_j) / r_e``, the 3x3 block ``k_e d_e d_e^T``
on the ``(i, i)`` and ``(j, j)`` site blocks and its negative on ``(i, j)`` and
``(j, i)``. Its null space (rigid-body and floppy modes) is that of the
extension matrix ``U^T``, independent of the springs, so a fixed set of
coordinates (:func:`grounded_coordinates`) leaves a positive definite block
for every ``k`` and the covariance is one Cholesky inverse.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numba
import numpy as np
from scipy.linalg import lapack
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components as _graph_components

from ..io.trajectory import raise_if_rank_failed
from ..topology.neighbor import neighbor_pairs
from ..units import K_B_KCAL_PER_MOL_K


@dataclass
class HeteroENMMomentState:
    """Candidate-pair distance moments and the average structure of the trajectory.

    The moments are shifted by the reference-frame pair lengths for precision.
    :func:`henm_reference_moments` sets ``average_structure`` once every frame
    is read, after ``alignment_sweeps`` Procrustes sweeps.
    """

    pairs: np.ndarray
    shift: np.ndarray
    frame_count: int
    shifted_sum: np.ndarray
    shifted_square_sum: np.ndarray
    average_structure: Optional[np.ndarray] = None
    alignment_sweeps: int = 0


@dataclass
class HeteroENMReference:
    """Average structure, network edges, rest lengths, and distance fluctuations."""

    edges: np.ndarray
    average_structure: np.ndarray
    rest_length: np.ndarray
    distance_std: np.ndarray
    frame_count: int
    temperature: float

    @property
    def n_sites(self) -> int:
        return int(self.average_structure.shape[0])


def rigid_align(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Kabsch-align every frame of ``mobile`` ``(B, m, 3)`` onto ``reference`` ``(m, 3)``."""
    reference_center = np.mean(reference, axis=0)
    centered_mobile = mobile - np.mean(mobile, axis=1, keepdims=True)
    covariance = np.einsum("bmi,mj->bij", centered_mobile, reference - reference_center)
    left, _, right = np.linalg.svd(covariance)
    # left @ diag(1, 1, sign(det)) @ right is the proper rotation.
    left[:, :, -1] *= np.sign(np.linalg.det(left @ right))[:, None]
    return centered_mobile @ (left @ right) + reference_center


def init_henm_moments(pairs: np.ndarray, shift: np.ndarray) -> HeteroENMMomentState:
    return HeteroENMMomentState(
        pairs=np.asarray(pairs, dtype=np.int64),
        shift=np.asarray(shift, dtype=np.float64),
        frame_count=0,
        shifted_sum=np.zeros(len(pairs), dtype=np.float64),
        shifted_square_sum=np.zeros(len(pairs), dtype=np.float64),
    )


def accumulate_henm_frame(state: HeteroENMMomentState, positions: np.ndarray) -> None:
    """Add the distances of every candidate pair in one frame."""
    _accumulate_pair_moments(
        np.asarray(positions, dtype=np.float64),
        state.pairs, state.shift, state.shifted_sum, state.shifted_square_sum,
    )
    state.frame_count += 1


@numba.njit(cache=True, nogil=True)
def _accumulate_pair_moments(coordinates, pairs, shift, shifted_sum, shifted_square_sum):
    for p in range(pairs.shape[0]):
        i, j = pairs[p, 0], pairs[p, 1]
        dx = coordinates[j, 0] - coordinates[i, 0]
        dy = coordinates[j, 1] - coordinates[i, 1]
        dz = coordinates[j, 2] - coordinates[i, 2]
        deviation = np.sqrt(dx * dx + dy * dy + dz * dz) - shift[p]
        shifted_sum[p] += deviation
        shifted_square_sum[p] += deviation * deviation


def reduce_henm_moments(
    state: HeteroENMMomentState,
    comm: Optional[Any],
) -> HeteroENMMomentState:
    """Sum local moments over an MPI communicator."""
    if comm is None or int(comm.Get_size()) == 1:
        return state
    from mpi4py import MPI

    sums = [np.empty_like(state.shifted_sum), np.empty_like(state.shifted_square_sum)]
    comm.Allreduce(state.shifted_sum, sums[0], op=MPI.SUM)
    comm.Allreduce(state.shifted_square_sum, sums[1], op=MPI.SUM)
    return HeteroENMMomentState(
        pairs=state.pairs,
        shift=state.shift,
        frame_count=int(comm.allreduce(state.frame_count, op=MPI.SUM)),
        shifted_sum=sums[0],
        shifted_square_sum=sums[1],
    )


def procrustes_average(
    frames: np.ndarray,
    start: np.ndarray,
    *,
    comm: Optional[Any] = None,
    tolerance: float = 1.0e-6,
    max_sweeps: int = 100,
) -> tuple[np.ndarray, int]:
    """Average structure of the frames Kabsch-aligned onto it (generalized Procrustes).

    Starting from ``start``, every sweep aligns each frame onto the current
    average and averages the aligned frames again, until the average moves by
    less than ``tolerance`` A RMS (MDAnalysis ``iterative_average`` stops on the
    same test). The fixed point does not depend on ``start`` beyond a rigid
    motion. ``frames`` ``(B, m, 3)`` are this rank's frames; the sum over
    ranks is one ``(m, 3)`` Allreduce per sweep. Returns the average, centered
    on the centroid of ``start``, and the number of sweeps.
    """
    start = np.asarray(start, dtype=np.float64)
    center = start.mean(axis=0)
    average = start - center
    frame_count = frames.shape[0] if comm is None else int(comm.allreduce(frames.shape[0]))
    for sweep in range(1, max_sweeps + 1):
        total = np.zeros_like(average)
        _aligned_frame_sum(frames, average, total)
        if comm is not None and int(comm.Get_size()) > 1:
            from mpi4py import MPI

            comm.Allreduce(MPI.IN_PLACE, total, op=MPI.SUM)
        total /= frame_count
        change = float(np.sqrt(np.mean(np.sum(np.square(total - average), axis=1))))
        average = total
        if change < tolerance:
            return average + center, sweep
    raise RuntimeError(
        f"HeteroENM average structure moved {change:.2e} A RMS in sweep {max_sweeps}, "
        f"not below {tolerance:g} A"
    )


@numba.njit(cache=True, nogil=True)
def _aligned_frame_sum(frames, target, total):
    """Add every frame, centered and Kabsch-rotated onto the centered ``target``, to ``total``.

    ``target`` sums to zero, so the cross-covariance of a frame needs no
    centering and shares one sweep with its centroid; scalar accumulators keep
    that sweep in registers.
    """
    n_sites = frames.shape[1]
    for f in range(frames.shape[0]):
        s0 = s1 = s2 = 0.0
        c00 = c01 = c02 = c10 = c11 = c12 = c20 = c21 = c22 = 0.0
        for a in range(n_sites):
            x0 = np.float64(frames[f, a, 0])
            x1 = np.float64(frames[f, a, 1])
            x2 = np.float64(frames[f, a, 2])
            t0, t1, t2 = target[a, 0], target[a, 1], target[a, 2]
            s0 += x0
            s1 += x1
            s2 += x2
            c00 += x0 * t0
            c01 += x0 * t1
            c02 += x0 * t2
            c10 += x1 * t0
            c11 += x1 * t1
            c12 += x1 * t2
            c20 += x2 * t0
            c21 += x2 * t1
            c22 += x2 * t2
        covariance = np.array([[c00, c01, c02], [c10, c11, c12], [c20, c21, c22]])
        left, _, right = np.linalg.svd(covariance)
        # left @ diag(1, 1, sign(det)) @ right is the proper rotation.
        if np.linalg.det(left @ right) < 0.0:
            left[:, 2] = -left[:, 2]
        r = left @ right
        m0, m1, m2 = s0 / n_sites, s1 / n_sites, s2 / n_sites
        for a in range(n_sites):
            y0 = frames[f, a, 0] - m0
            y1 = frames[f, a, 1] - m1
            y2 = frames[f, a, 2] - m2
            total[a, 0] += y0 * r[0, 0] + y1 * r[1, 0] + y2 * r[2, 0]
            total[a, 1] += y0 * r[0, 1] + y1 * r[1, 1] + y2 * r[2, 1]
            total[a, 2] += y0 * r[0, 2] + y1 * r[1, 2] + y2 * r[2, 2]


def henm_reference_moments(
    frames: Iterable[Any],
    reference: np.ndarray,
    *,
    cutoff: float,
    skin: float,
    comm: Optional[Any] = None,
) -> HeteroENMMomentState:
    """One read of a distributed trajectory.

    The candidate edges are the pairs within ``cutoff + skin`` of the
    ``reference`` structure (one trajectory frame), and every candidate's
    distance moments are accumulated as the frames are read. This rank's
    frames stay in memory, in the reader's precision (two copies while they
    are stacked), for :func:`procrustes_average`, which starts from
    ``reference``. Edges are
    later chosen within ``cutoff`` of the average, so every such pair must be
    a candidate; that is checked here.

    ``frames`` yields this rank's frames, each with a ``positions`` array;
    ``reference`` is the same on every rank.
    """
    reference = np.asarray(reference, dtype=np.float64)
    n_sites = reference.shape[0]
    pairs = neighbor_pairs(reference, cutoff + skin)
    shift = np.linalg.norm(reference[pairs[:, 1]] - reference[pairs[:, 0]], axis=1)
    state = init_henm_moments(pairs, shift)
    positions = []
    # A rank that fails here must not leave the others in the reductions and
    # alignment sweeps that follow.
    error = None
    try:
        for frame in frames:
            if not np.isfinite(frame.positions).all():
                raise ValueError(f"HeteroENM frame {frame.frame_id} has non-finite coordinates")
            accumulate_henm_frame(state, frame.positions)
            positions.append(frame.positions)
        positions = np.array(positions).reshape(-1, n_sites, 3)
    except Exception as exc:
        error = exc
    raise_if_rank_failed(error, comm=comm)
    state = reduce_henm_moments(state, comm)
    if state.frame_count < 2:
        raise ValueError("HeteroENM needs at least two frames")
    state.average_structure, state.alignment_sweeps = procrustes_average(
        positions, reference, comm=comm
    )
    average = state.average_structure
    # The search is single precision: widen it by 1e-3 A, then select in double.
    edges = neighbor_pairs(average, cutoff + 1.0e-3)
    edges = edges[np.linalg.norm(average[edges[:, 1]] - average[edges[:, 0]], axis=1) <= cutoff]
    missing = edges[~np.isin(edges[:, 0] * n_sites + edges[:, 1], pairs[:, 0] * n_sites + pairs[:, 1])]
    if missing.size:
        apart = np.max(np.linalg.norm(reference[missing[:, 1]] - reference[missing[:, 0]], axis=1))
        # Rounded up to 0.1 A, at least 0.01 A above the gap.
        needed = np.ceil((apart - cutoff + 0.01) * 10.0) / 10.0
        raise ValueError(
            f"{missing.shape[0]} HeteroENM edges within {cutoff:g} A in the average structure "
            f"are up to {apart:.2f} A apart in the reference frame, beyond cutoff + skin; "
            f"set [henm_input] skin to at least {needed:.1f} A or choose a reference_frame "
            "closer to the average"
        )
    return state


def finalize_henm_reference(
    state: HeteroENMMomentState,
    *,
    cutoff: float,
    temperature: float,
) -> HeteroENMReference:
    """Edges within ``cutoff`` in the average structure, with their fluctuations."""
    average = state.average_structure
    pairs = state.pairs
    rest = np.linalg.norm(average[pairs[:, 1]] - average[pairs[:, 0]], axis=1)
    selected = np.flatnonzero(rest <= float(cutoff))
    if selected.size == 0:
        raise ValueError(f"HeteroENM cutoff {cutoff} selects no edges")
    mean = state.shifted_sum[selected] / state.frame_count
    variance = state.shifted_square_sum[selected] / state.frame_count - np.square(mean)
    if np.any(variance <= 0.0):
        raise ValueError(
            f"HeteroENM cutoff {cutoff} selects edges whose length never fluctuates; "
            "fluctuation matching needs at least two distinct frames"
        )
    return HeteroENMReference(
        edges=pairs[selected].astype(np.int32),
        average_structure=average,
        rest_length=rest[selected],
        distance_std=np.sqrt(variance),
        frame_count=state.frame_count,
        temperature=float(temperature),
    )


def save_henm_reference(reference: HeteroENMReference, path: str | Path) -> Path:
    output = Path(path)
    np.savez(
        output,
        edges=reference.edges,
        average_structure=reference.average_structure,
        rest_length=reference.rest_length,
        distance_std=reference.distance_std,
        frame_count=np.asarray(reference.frame_count, dtype=np.int64),
        temperature=np.asarray(reference.temperature, dtype=np.float64),
    )
    return output


def load_henm_reference(path: str | Path) -> HeteroENMReference:
    """Read a reference written by :func:`save_henm_reference`."""
    with np.load(path, allow_pickle=False) as data:
        return HeteroENMReference(
            edges=np.asarray(data["edges"], dtype=np.int32),
            average_structure=data["average_structure"],
            rest_length=data["rest_length"],
            distance_std=data["distance_std"],
            frame_count=int(data["frame_count"]),
            temperature=float(data["temperature"]),
        )


def edge_directions(coordinates: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Unit vectors ``(x_i - x_j) / |x_i - x_j|`` of every edge, shape ``(E, 3)``."""
    displacement = coordinates[edges[:, 0]] - coordinates[edges[:, 1]]
    distance = np.linalg.norm(displacement, axis=1)
    if np.any(distance <= 0.0):
        raise ValueError("HeteroENM geometry contains a zero-length edge")
    return displacement / distance[:, None]


def network_hessian(
    coordinates: np.ndarray,
    edges: np.ndarray,
    spring_constants: np.ndarray,
) -> np.ndarray:
    """ENM Hessian ``sum_e k_e g_e g_e^T`` scattered as 3x3 site blocks, ``(3n, 3n)``."""
    hessian = np.zeros((3 * coordinates.shape[0], 3 * coordinates.shape[0]))
    _scatter_hessian_blocks(
        edge_directions(coordinates, edges),
        np.asarray(edges, dtype=np.int64),
        np.asarray(spring_constants, dtype=np.float64),
        hessian,
    )
    return hessian


@numba.njit(cache=True)
def _scatter_hessian_blocks(direction, edges, springs, hessian):
    # k d_a d_b reaches (a, b) and (b, a) through the same sums in the same
    # order, so the Hessian is exactly symmetric.
    for e in range(edges.shape[0]):
        i = 3 * edges[e, 0]
        j = 3 * edges[e, 1]
        for a in range(3):
            for b in range(3):
                block = springs[e] * (direction[e, a] * direction[e, b])
                hessian[i + a, i + b] += block
                hessian[j + a, j + b] += block
                hessian[i + a, j + b] -= block
                hessian[j + a, i + b] -= block


def csr_times_dense(matrix: csr_matrix, dense: np.ndarray) -> np.ndarray:
    """``matrix @ dense`` for a sparse CSR matrix, rows in parallel."""
    out = np.empty((matrix.shape[0], dense.shape[1]))
    _csr_rows_times_dense(matrix.indptr, matrix.indices, matrix.data, np.ascontiguousarray(dense), out)
    return out


@numba.njit(parallel=True, cache=True)
def _csr_rows_times_dense(indptr, indices, data, dense, out):
    for row in numba.prange(indptr.size - 1):
        target = out[row]
        target[:] = 0.0
        for k in range(indptr[row], indptr[row + 1]):
            weight = data[k]
            source = dense[indices[k]]
            for column in range(source.size):
                target[column] += weight * source[column]


@numba.njit(parallel=True, cache=True)
def _dense_times_csr_transpose(dense, indptr, indices, data, out):
    # out[e, f] = sum_k matrix[f, k] dense[e, k]: one cached dense row per e.
    for e in numba.prange(dense.shape[0]):
        source = dense[e]
        for f in range(indptr.size - 1):
            total = 0.0
            for k in range(indptr[f], indptr[f + 1]):
                total += data[k] * source[indices[k]]
            out[e, f] = total


def grounded_coordinates(hessian: np.ndarray, null_tolerance: float) -> np.ndarray:
    """Sorted coordinates whose Hessian block is positive definite.

    LAPACK's pivoted Cholesky (``pstrf``) stops at the first pivot below
    ``null_tolerance`` times the largest diagonal entry; the coordinates it
    eliminated span a complement of the null space. The null space belongs to
    the geometry, so the same coordinates serve every set of springs, and the
    number left out is the nullity.
    """
    scale = float(np.max(np.diag(hessian)))
    _, pivots, rank, info = lapack.dpstrf(
        np.array(hessian, order="F"), tol=float(null_tolerance) * scale, lower=1
    )
    if info < 0:
        raise ValueError(f"LAPACK dpstrf rejected argument {-info}")
    return np.sort(pivots[:rank] - 1)


def network_covariance(
    coordinates: np.ndarray,
    edges: np.ndarray,
    spring_constants: np.ndarray,
    keep: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """``kBT`` times a generalized inverse of ``H``, shape ``(3n, 3n)``.

    The inverse of the grounded block ``H[keep, keep]`` (one Cholesky
    factorization and ``potri``), zero on the other coordinates. Every
    extension vector lies in the range of ``H``, so edge variances and the
    edge covariance :func:`edge_covariance` equal those of ``kBT H^+``; site
    RMSF needs the null space projected out (:func:`predicted_site_rmsf`).
    """
    hessian = network_hessian(coordinates, edges, spring_constants)
    # The block is symmetric, so its transpose is the same matrix in the
    # Fortran order LAPACK factors in place.
    factor, info = lapack.dpotrf(hessian[np.ix_(keep, keep)].T, lower=1, clean=1, overwrite_a=1)
    if info != 0:
        raise ValueError(f"HeteroENM grounded Hessian is not positive definite (dpotrf info {info})")
    inverse, info = lapack.dpotri(factor, lower=1, overwrite_c=1)
    if info != 0:
        raise ValueError(f"HeteroENM grounded Hessian inverse failed (dpotri info {info})")
    # potri fills the lower triangle; the factor left zeros above it.
    inverse += np.tril(inverse, -1).T
    inverse *= K_B_KCAL_PER_MOL_K * float(temperature)
    covariance = np.zeros_like(hessian)
    covariance[np.ix_(keep, keep)] = inverse
    return covariance


def predicted_edge_variances(
    coordinates: np.ndarray,
    edges: np.ndarray,
    covariance: np.ndarray,
) -> np.ndarray:
    """``var_e = d_e^T (C_ii + C_jj - C_ij - C_ji) d_e`` from 3x3 covariance blocks."""
    n_sites = coordinates.shape[0]
    blocks = covariance.reshape(n_sites, 3, n_sites, 3)
    left, right = edges[:, 0], edges[:, 1]
    relative = (
        blocks[left, :, left, :]
        + blocks[right, :, right, :]
        - blocks[left, :, right, :]
        - blocks[right, :, left, :]
    )
    direction = edge_directions(coordinates, edges)
    return np.einsum("ea,eab,eb->e", direction, relative, direction)


def edge_extension_matrix(coordinates: np.ndarray, edges: np.ndarray) -> csr_matrix:
    """Sparse rigidity matrix ``U^T``, shape ``(n_edges, 3 n_sites)``.

    Row ``e`` is the extension vector ``u_e``: ``+d_e`` on the three coordinates
    of site ``i`` and ``-d_e`` on those of site ``j``, so ``U^T dx`` is the
    first-order change of every edge length and ``H = U K U^T``.
    """
    n_edges = edges.shape[0]
    direction = edge_directions(coordinates, edges)
    axes = np.arange(3)
    columns = np.concatenate((3 * edges[:, :1] + axes, 3 * edges[:, 1:] + axes), axis=1)
    return csr_matrix(
        (
            np.concatenate((direction, -direction), axis=1).reshape(-1),
            (np.repeat(np.arange(n_edges), 6), columns.reshape(-1)),
        ),
        shape=(n_edges, 3 * coordinates.shape[0]),
    )


def edge_covariance(
    coordinates: np.ndarray,
    edges: np.ndarray,
    covariance: np.ndarray,
) -> np.ndarray:
    """Covariance of the edge extensions, ``G = U^T C U``, shape ``(n_edges, n_edges)``.

    ``G[e, f] = u_e^T C u_f``; its diagonal is :func:`predicted_edge_variances`.
    With ``C = kBT H^+`` and the null space of ``H`` fixed by the geometry, the
    spring sensitivity of the edge variances is
    ``d var_e / d k_f = -G[e, f]^2 / kBT``. Costs one ``n_edges x 3 n_sites``
    intermediate; both sparse products run over rows in parallel.
    """
    extension = edge_extension_matrix(coordinates, edges)
    product = csr_times_dense(extension, covariance)
    out = np.empty((edges.shape[0], edges.shape[0]))
    _dense_times_csr_transpose(product, extension.indptr, extension.indices, extension.data, out)
    return out


def predicted_site_rmsf(
    covariance: np.ndarray, hessian: np.ndarray, keep: np.ndarray, temperature: float
) -> np.ndarray:
    """Site RMSF of ``kBT H^+`` from the grounded covariance of :func:`network_covariance`.

    The null space is ``N = [-H_kk^-1 H_kr; I]`` over kept (k) and removed (r)
    coordinates; with ``Q`` its orthonormal basis, ``kBT H^+ = P C P`` with
    ``P = I - Q Q^T``, whose diagonal needs only ``C Q``.
    """
    removed = np.setdiff1d(np.arange(covariance.shape[0]), keep)
    diagonal = np.diag(covariance).copy()
    if removed.size:
        null = np.zeros((covariance.shape[0], removed.size))
        null[removed, np.arange(removed.size)] = 1.0
        null[keep] = -(covariance @ hessian[:, removed])[keep] / (K_B_KCAL_PER_MOL_K * temperature)
        basis, _ = np.linalg.qr(null)
        projected = covariance @ basis
        diagonal += -2.0 * np.einsum("im,im->i", basis, projected) + np.einsum(
            "im,mn,in->i", basis, basis.T @ projected, basis
        )
    return np.sqrt(diagonal.reshape(-1, 3).sum(axis=1))


def connected_components(n_sites: int, edges: np.ndarray) -> tuple[np.ndarray, ...]:
    """Sorted site indices of every connected component, ordered by smallest site.

    SciPy labels components in order of their smallest member, so the tuple
    order needs no relabelling.
    """
    edge_array = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(edge_array.shape[0], dtype=np.int8), (edge_array[:, 0], edge_array[:, 1])),
        shape=(n_sites, n_sites),
    )
    _, labels = _graph_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    splits = np.flatnonzero(np.diff(labels[order])) + 1
    return tuple(part.astype(np.int32) for part in np.split(order, splits))


__all__ = [
    "HeteroENMMomentState",
    "HeteroENMReference",
    "accumulate_henm_frame",
    "connected_components",
    "csr_times_dense",
    "edge_covariance",
    "edge_directions",
    "edge_extension_matrix",
    "finalize_henm_reference",
    "grounded_coordinates",
    "henm_reference_moments",
    "init_henm_moments",
    "load_henm_reference",
    "network_covariance",
    "network_hessian",
    "predicted_edge_variances",
    "predicted_site_rmsf",
    "reduce_henm_moments",
    "rigid_align",
    "save_henm_reference",
]
