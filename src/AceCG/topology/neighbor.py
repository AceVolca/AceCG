"""Topology-aware pair-search helpers.

This module lives in the topology layer. It consumes raw coordinates and a
``TopologyArrays`` snapshot, applies topology-defined exclusions, and returns
atom-index pairs. It does not compute distances, energies, forces, or
``FrameGeometry``.

Current boundary:

- bonded exclusions (1-2, 1-3, 1-4) come from ``TopologyArrays`` and are
  always applied here;
- additional nonbonded exclusion is selected by ``exclude_option``;
- returned indices are always global atom indices, even when ``sel_indices``
  narrows the neighbor search;
- pair distances and per-key cutoff filtering happen later in
  ``compute_frame_geometry()`` and the registered compute kernels.

Canonical public entry points:

- ``compute_pairs_by_type()``: current engine path for pair interactions;
- ``compute_neighbor_list()``: generic adjacency helper, not used by the
  current compute core;
- ``neighbor_pairs()``: the same ``FastNS`` self-search without topology,
  sorted, also non-periodic, for coordinate-only consumers (HeteroENM
  candidate edges).
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from MDAnalysis.lib.nsgrid import FastNS
import numpy as np

from .topology_array import TopologyArrays, _encode_pairs
from .types import InteractionKey

VALID_EXCLUDE_OPTIONS = frozenset({"resid", "molid", "none"})

def neighbor_pairs(
    positions: np.ndarray, cutoff: float, box: Optional[np.ndarray] = None
) -> np.ndarray:
    """All pairs ``i < j`` within ``cutoff``, shape ``(n_pairs, 2)``, sorted, int64.

    One ``FastNS`` cell-list self-search in single precision. With ``box`` the
    search is periodic; without it the coordinates are shifted, in double
    precision, into a padded orthogonal pseudo-box searched without
    periodicity, as MDAnalysis prescribes for non-periodic input, so a
    structure far from the origin keeps its precision.
    """
    if box is None:
        coordinates = np.asarray(positions, dtype=np.float64)
        lower = coordinates.min(axis=0)
        pseudo_box = np.zeros(6, dtype=np.float32)
        # Padding of one cutoff on each side, and FastNS needs a box wider
        # than twice the cutoff.
        pseudo_box[:3] = (coordinates.max(axis=0) - lower) + 3.0 * float(cutoff)
        pseudo_box[3:] = 90.0
        shifted = (coordinates - lower + float(cutoff)).astype(np.float32)
        search = FastNS(float(cutoff), shifted, box=pseudo_box, pbc=False)
    else:
        coordinates = np.asarray(positions, dtype=np.float32)
        search = FastNS(float(cutoff), coordinates, box=np.asarray(box, dtype=np.float32))
    pairs = np.asarray(search.self_search().get_pairs(), dtype=np.int64).reshape(-1, 2)
    pairs.sort(axis=1)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


# ---------------------------------------------------------------------------
# Exclusion helpers
# ---------------------------------------------------------------------------

def parse_exclude_option(exclude_option: str) -> str:
    """Normalize nonbonded exclusion option to one of the canonical strings."""
    token = str(exclude_option).strip().lower()
    aliases = {
        "residue": "resid",
        "same_resid": "resid",
        "same-resid": "resid",
        "molecule": "molid",
        "mol": "molid",
        "same_molid": "molid",
        "same-molid": "molid",
        "none": "none",
    }
    token = aliases.get(token, token)
    if token not in VALID_EXCLUDE_OPTIONS:
        raise ValueError(f"Invalid exclude_option: {exclude_option}")
    return token


def _normalize_selection_indices(
    topology_arrays: TopologyArrays,
    sel_indices: Optional[np.ndarray],
) -> np.ndarray:
    """Return a validated, duplicate-free global atom selection."""
    if sel_indices is None:
        return np.arange(topology_arrays.n_atoms, dtype=np.int32)
    indices = np.asarray(sel_indices, dtype=np.int32)
    if indices.ndim != 1:
        raise ValueError(f"sel_indices must be one-dimensional, got shape {indices.shape}")
    if np.any(indices < 0) or np.any(indices >= int(topology_arrays.n_atoms)):
        raise ValueError("sel_indices contains atom indices outside the topology")
    if np.unique(indices).size != indices.size:
        raise ValueError("sel_indices must not contain duplicate atom indices")
    return indices


def _bonded_exclusion_pairs(topology_arrays: TopologyArrays) -> np.ndarray:
    """Return unique canonical bonded-exclusion pairs as ``(i, j)`` rows."""
    parts = [
        np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        for pairs in (
            topology_arrays.exclude_12,
            topology_arrays.exclude_13,
            topology_arrays.exclude_14,
        )
        if np.asarray(pairs).size
    ]
    if not parts:
        return np.empty((0, 2), dtype=np.int32)
    encoded = np.unique(
        np.concatenate(
            [_encode_pairs(pairs, topology_arrays.n_atoms) for pairs in parts]
        )
    )
    return np.column_stack(
        (
            encoded // topology_arrays.n_atoms,
            encoded % topology_arrays.n_atoms,
        )
    ).astype(np.int32, copy=False)


def _group_labels_for_exclusion(
    topology_arrays: TopologyArrays,
    exclude_option: str,
) -> np.ndarray | None:
    """Return per-atom group labels for the canonical exclusion mode."""
    mode = parse_exclude_option(exclude_option)
    if mode == "resid":
        return np.asarray(topology_arrays.resids)[
            np.asarray(topology_arrays.atom_resindex, dtype=np.int32)
        ]
    if mode == "molid":
        return np.asarray(topology_arrays.molnums)
    return None


def count_eligible_pairs_by_type(
    topology_arrays: TopologyArrays,
    pair_type_list: Iterable[InteractionKey],
    *,
    sel_indices: Optional[np.ndarray] = None,
    exclude_option: str = "resid",
) -> dict[InteractionKey, int]:
    """Count topology-eligible unordered pairs without building an ``N^2`` table.

    The result follows the same selection, bonded-exclusion, residue, and
    molecule contract as :func:`compute_pairs_by_type`.  Group exclusions are
    counted combinatorially from per-group type populations.  Only the sparse
    bonded-exclusion arrays are materialized, and overlap with a group
    exclusion is removed before subtraction.
    """
    mode = parse_exclude_option(exclude_option)
    indices = _normalize_selection_indices(topology_arrays, sel_indices)
    keys = list(dict.fromkeys(pair_type_list))
    for key in keys:
        if key.style != "pair" or len(key.types) != 2:
            raise ValueError(f"Expected pair InteractionKey, got {key!r}")

    selected = np.zeros(topology_arrays.n_atoms, dtype=bool)
    selected[indices] = True
    type_codes = np.asarray(topology_arrays.atom_type_codes, dtype=np.int32)
    name_to_code = topology_arrays.atom_type_name_to_code
    selected_codes = type_codes[indices]

    counts_by_code = {
        int(code): int(count)
        for code, count in zip(*np.unique(selected_codes, return_counts=True))
    }
    eligible: dict[InteractionKey, int] = {}
    code_pairs: dict[InteractionKey, tuple[int | None, int | None]] = {}
    for key in keys:
        code_a = name_to_code.get(str(key.types[0]))
        code_b = name_to_code.get(str(key.types[1]))
        code_pairs[key] = (code_a, code_b)
        if code_a is None or code_b is None:
            eligible[key] = 0
            continue
        n_a = counts_by_code.get(int(code_a), 0)
        n_b = counts_by_code.get(int(code_b), 0)
        if int(code_a) == int(code_b):
            eligible[key] = n_a * max(n_a - 1, 0) // 2
        else:
            eligible[key] = n_a * n_b

    group_labels = _group_labels_for_exclusion(topology_arrays, mode)

    if group_labels is not None and indices.size:
        selected_groups = group_labels[indices]
        for group in np.unique(selected_groups):
            group_codes = selected_codes[selected_groups == group]
            group_counts = {
                int(code): int(count)
                for code, count in zip(*np.unique(group_codes, return_counts=True))
            }
            for key, (code_a, code_b) in code_pairs.items():
                if code_a is None or code_b is None:
                    continue
                n_a = group_counts.get(int(code_a), 0)
                n_b = group_counts.get(int(code_b), 0)
                if int(code_a) == int(code_b):
                    eligible[key] -= n_a * max(n_a - 1, 0) // 2
                else:
                    eligible[key] -= n_a * n_b

    bonded_pairs = _bonded_exclusion_pairs(topology_arrays)
    if bonded_pairs.size:
        in_selection = selected[bonded_pairs[:, 0]] & selected[bonded_pairs[:, 1]]
        bonded_pairs = bonded_pairs[in_selection]
        if group_labels is not None and bonded_pairs.size:
            already_group_excluded = (
                group_labels[bonded_pairs[:, 0]] == group_labels[bonded_pairs[:, 1]]
            )
            bonded_pairs = bonded_pairs[~already_group_excluded]

        if bonded_pairs.size:
            first_codes = type_codes[bonded_pairs[:, 0]]
            second_codes = type_codes[bonded_pairs[:, 1]]
            for key, (code_a, code_b) in code_pairs.items():
                if code_a is None or code_b is None:
                    continue
                if int(code_a) == int(code_b):
                    excluded = np.count_nonzero(
                        (first_codes == int(code_a)) & (second_codes == int(code_a))
                    )
                else:
                    excluded = np.count_nonzero(
                        ((first_codes == int(code_a)) & (second_codes == int(code_b)))
                        | ((first_codes == int(code_b)) & (second_codes == int(code_a)))
                    )
                eligible[key] -= int(excluded)

    for key, count in eligible.items():
        if count < 0:
            raise RuntimeError(
                f"Eligible pair count became negative for {key}: {count}; "
                "selection/exclusion metadata is inconsistent"
            )
    return eligible




def _excluded_pairs(pair_indices: np.ndarray, n_atoms: int, excluded_ids: np.ndarray) -> np.ndarray:
    """Whether each unordered pair's ``_encode_pairs`` id is in ``excluded_ids``.

    An excluded pair ``(i, j)`` has ``|i - j|`` no larger than the widest
    excluded pair, so only candidates within that index gap are looked up.
    Bonded and same-group partners sit close in index order, which leaves a
    small fraction of the neighbour pairs for ``np.isin``. ``min * n + max``
    is the ``_encode_pairs`` id without sorting every row.
    """
    gap = np.abs(pair_indices[:, 0] - pair_indices[:, 1])
    widest = int(np.max(excluded_ids % n_atoms - excluded_ids // n_atoms))
    candidates = np.flatnonzero(gap <= widest)
    first = pair_indices[candidates, 0].astype(np.int64)
    second = pair_indices[candidates, 1].astype(np.int64)
    ids = np.minimum(first, second) * np.int64(n_atoms) + np.maximum(first, second)
    mask = np.zeros(pair_indices.shape[0], dtype=bool)
    mask[candidates] = np.isin(ids, excluded_ids)
    return mask


def _build_exclusion_mask(
    topo: TopologyArrays,
    pair_indices: np.ndarray,
    exclude_option: str,
) -> np.ndarray:
    """Return boolean mask of pairs to exclude.

    Bonded exclusions (from TopologyArrays) are always applied.
    Additional nonbonded exclusion via *exclude_option*:
      - ``"resid"`` : exclude same-residue pairs
      - ``"molid"`` : exclude same-molecule pairs
      - ``"none"``  : no additional nonbonded exclusion
    """
    n = len(pair_indices)
    if n == 0:
        return np.zeros(0, dtype=bool)

    exclude_option = parse_exclude_option(exclude_option)
    cached_mode = getattr(topo, "excluded_nb_mode", None)
    cached_all = bool(getattr(topo, "excluded_nb_all", False))
    cached_ids = getattr(topo, "excluded_nb", None)
    if cached_mode == exclude_option and cached_ids is not None:
        if cached_all:
            return np.ones(n, dtype=bool)
        if cached_ids.size == 0:
            return np.zeros(n, dtype=bool)
        return _excluded_pairs(pair_indices, topo.n_atoms, cached_ids)

    # bonded exclusions — always applied
    parts = [
        _encode_pairs(arr, topo.n_atoms)
        for arr in (topo.exclude_12, topo.exclude_13, topo.exclude_14)
        if arr.size > 0
    ]
    excl_ids = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    if excl_ids.size > 0:
        mask = _excluded_pairs(pair_indices, topo.n_atoms, excl_ids)
    else:
        mask = np.zeros(n, dtype=bool)

    # nonbonded exclusion
    group_labels = _group_labels_for_exclusion(topo, exclude_option)
    if group_labels is not None:
        mask |= group_labels[pair_indices[:, 0]] == group_labels[pair_indices[:, 1]]

    return mask

def compute_neighbor_list(
    positions: np.ndarray,
    box: np.ndarray,
    cutoff: float,
    topology_arrays: TopologyArrays,
    sel_indices: Optional[np.ndarray] = None,
    exclude_option: str = "resid",
) -> List[List[int]]:
    """Return per-atom adjacency lists after topology-aware exclusion filtering.

    This is a generic helper around one global ``FastNS`` self-search. It is
    not part of the current ``MPIComputeEngine`` path, but it follows the same
    exclusion contract as ``compute_pairs_by_type()``.

    Parameters
    ----------
    positions : (n_atoms, 3) array
    box : MDAnalysis dimensions-like array
    cutoff : float
        Distance cutoff (same units as your coordinates) for neighbors.
    topology_arrays : TopologyArrays
        Immutable topology data (exclusions, resids, etc.).
    sel_indices : int64 array, optional
        Global atom indices to include in the neighbor construction.
    exclude_option : str
        Nonbonded exclusion mode: ``"resid"``, ``"molid"``, or ``"none"``.

    Returns
    -------
    list[list[int]]
        Symmetric neighbor lists in global atom indices.
    """
    exclude_option = parse_exclude_option(exclude_option)
    pos = np.asarray(positions, dtype=np.float32)
    bx = np.asarray(box, dtype=np.float32)
    n_atoms = pos.shape[0]
    indices = _normalize_selection_indices(topology_arrays, sel_indices)
    if indices.size == 0:
        return [[] for _ in range(n_atoms)]

    ns = FastNS(cutoff, pos[indices], box=bx)
    pairs = ns.self_search().get_pairs()
    if len(pairs) == 0:
        return [[] for _ in range(n_atoms)]

    pairs = np.asarray(pairs, dtype=np.int32)
    global_pairs = indices[pairs]
    exclude_mask = _build_exclusion_mask(
        topology_arrays,
        global_pairs,
        exclude_option,
    )
    keep_pairs = global_pairs[~exclude_mask]

    neighbor_list = [[] for _ in range(n_atoms)]
    for i, j in keep_pairs:
        neighbor_list[i].append(j)
        neighbor_list[j].append(i)

    return neighbor_list


def compute_pairs_by_type(
    positions: np.ndarray,
    box: np.ndarray,
    pair_type_list: list[InteractionKey],
    cutoff: float,
    topology_arrays: TopologyArrays,
    sel_indices: Optional[np.ndarray] = None,
    exclude_option: str = "resid",
) -> dict:
    """Return pair candidates grouped by canonical ``InteractionKey``.

    This is the current pair-search entry point used by
    ``MPIComputeEngine._compute_local_frames()``. It performs one conservative
    global neighbor search, applies topology-aware exclusions, then bins the
    surviving pairs by pair-type key using integer atom-type codes.

    No distances are computed here. The output is only a routing structure for
    downstream ``compute_frame_geometry()``.

    Parameters
    ----------
    positions : (n_atoms, 3) array
    box : MDAnalysis dimensions-like array
    cutoff : float
        Maximum cutoff for neighbor search (should be max over all pair pots).
    topology_arrays : TopologyArrays
        Immutable topology data (exclusions, resids, type codes, etc.).
    sel_indices : int64 array, optional
        Global atom indices to include in the neighbor construction.
    exclude_option : str
        Nonbonded exclusion mode: ``"resid"``, ``"molid"``, or ``"none"``.

    Returns
    -------
    dict
        ``{InteractionKey: (a_idx, b_idx)}`` with global atom-index arrays.

    Notes
    -----
    Caller contract:

    - pass one global cutoff, usually the maximum over all pair potentials;
    - pass ``sel_indices`` only to narrow the search domain, not to renumber
      atoms;
    - keep per-key masking and downstream observable logic out of this module.
    """
    exclude_option = parse_exclude_option(exclude_option)
    empty = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
    out: dict = {k: empty for k in pair_type_list}

    pos = np.asarray(positions, dtype=np.float32)
    bx = np.asarray(box, dtype=np.float32)
    indices = _normalize_selection_indices(topology_arrays, sel_indices)
    if indices.size == 0:
        return out

    ns = FastNS(cutoff, pos[indices], box=bx)
    # NOTICE TO AGENTS: Don't use double/float64 here.

    pairs = ns.self_search().get_pairs()
    if len(pairs) == 0:
        return out

    pairs = np.asarray(pairs, dtype=np.int32)
    global_pairs = indices[pairs]
    exclude_mask = _build_exclusion_mask(topology_arrays, global_pairs, exclude_option)
    kept = pairs[~exclude_mask]
    if len(kept) == 0:
        return out

    # Integer type-code routing. One stable sort of the directed (ci, cj)
    # code replaces one full boolean mask per key: O(P log P) — numpy's
    # stable integer sort is radix, so effectively O(P) — instead of
    # O(P * n_keys). The stable sort preserves the neighbor-search pair
    # order inside every key, and unlike-type keys keep the historical
    # forward-matches-then-swapped-reverse-matches layout, so the routing
    # output is bitwise identical to the per-key masking it replaces.
    type_codes = topology_arrays.atom_type_codes
    name_to_code = topology_arrays.atom_type_name_to_code
    ci = type_codes[indices[kept[:, 0]]]
    cj = type_codes[indices[kept[:, 1]]]
    gi = indices[kept[:, 0]]
    gj = indices[kept[:, 1]]

    code_base = int(type_codes.max()) + 1
    directed = ci.astype(np.int64) * code_base + cj
    order = np.argsort(directed, kind="stable")
    sorted_codes = directed[order]
    gi_sorted = gi[order]
    gj_sorted = gj[order]

    def _block(code: int) -> slice:
        lower = int(np.searchsorted(sorted_codes, code, side="left"))
        upper = int(np.searchsorted(sorted_codes, code, side="right"))
        return slice(lower, upper)

    for key in pair_type_list:
        if key.style != "pair": continue
        c0 = name_to_code.get(str(key.types[0]))
        c1 = name_to_code.get(str(key.types[1]))
        if c0 is None or c1 is None: continue
        if c0 >= code_base or c1 >= code_base:
            # No atom carries such a code, so the key stays empty.
            continue
        if c0 == c1:
            block = _block(c0 * code_base + c1)
            if block.stop > block.start:
                out[key] = (gi_sorted[block].copy(), gj_sorted[block].copy())
        else:
            forward = _block(c0 * code_base + c1)
            reverse = _block(c1 * code_base + c0)
            if forward.stop > forward.start or reverse.stop > reverse.start:
                out[key] = (
                    np.concatenate([gi_sorted[forward], gj_sorted[reverse]]),
                    np.concatenate([gj_sorted[forward], gi_sorted[reverse]]),
                )

    return out
