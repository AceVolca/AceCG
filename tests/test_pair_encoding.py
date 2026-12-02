"""Unordered pair ids stay exact beyond the int32 range (n_atoms**2 > 2**31)."""

import numpy as np

from AceCG.topology.topology_array import _encode_pairs


def test_pair_ids_decode_exactly_for_large_systems():
    n_atoms = 70_000
    pairs = np.array([[69_999, 0], [69_998, 69_999], [46_341, 46_340], [1, 2]])
    ids = _encode_pairs(pairs, n_atoms)
    assert ids.dtype == np.int64
    assert np.unique(ids).size == len(pairs)
    np.testing.assert_array_equal(
        np.column_stack((ids // n_atoms, ids % n_atoms)), np.sort(pairs, axis=1)
    )
