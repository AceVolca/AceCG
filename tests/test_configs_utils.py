"""Unit tests for :mod:`AceCG.configs.utils` scalar and frame-id helpers."""

from __future__ import annotations

import pytest

from AceCG.configs.utils import (
    config_bool,
    config_paths,
    extract_frame_id_from_data_file,
    extract_frame_id_from_force_file,
    optional_str,
    parse_frame_ids,
)


def test_extract_frame_id_from_data_file_accepts_canonical_name():
    assert extract_frame_id_from_data_file("frame_000123.data") == 123
    assert extract_frame_id_from_data_file("path/to/frame_7.data") == 7


def test_extract_frame_id_from_data_file_rejects_noncanonical_name():
    with pytest.raises(ValueError, match="frame_<integer>.data"):
        extract_frame_id_from_data_file("subsample_01.data")


def test_extract_frame_id_from_force_file_accepts_single_digit_run():
    assert extract_frame_id_from_force_file("frame_000035.forces.npy") == 35
    assert extract_frame_id_from_force_file("frame_7.npy") == 7


def test_extract_frame_id_from_force_file_accepts_duplicate_consistent_digits():
    assert extract_frame_id_from_force_file("frame_35_rep35.npy") == 35


def test_extract_frame_id_from_force_file_rejects_no_digits():
    with pytest.raises(ValueError, match="no frame-id digit run"):
        extract_frame_id_from_force_file("no_digits_here.npy")


def test_extract_frame_id_from_force_file_rejects_ambiguous_digits():
    with pytest.raises(ValueError, match="ambiguous"):
        extract_frame_id_from_force_file("frame_35_rep36.npy")


def test_optional_str_strips_and_maps_blank_to_none():
    assert optional_str(None) is None
    assert optional_str("") is None
    assert optional_str("   ") is None
    assert optional_str(" cg.data ") == "cg.data"
    assert optional_str(5) == "5"


def test_config_bool_accepts_tokens_and_rejects_other_values():
    assert config_bool(True, "x") is True
    assert config_bool("yes", "x") is True
    assert config_bool("Off", "x") is False
    assert config_bool(1, "x") is True
    assert config_bool(0, "x") is False
    for bad in ("", "maybe", 2, 1.0, None):
        with pytest.raises(ValueError, match="x must be a boolean"):
            config_bool(bad, "x")


def test_config_paths_normalizes_one_path_or_a_list():
    assert config_paths(None, "files") == ()
    assert config_paths("  ", "files") == ()
    assert config_paths(" a.trr ", "files") == ("a.trr",)
    assert config_paths(["a.trr", " b.trr"], "files") == ("a.trr", "b.trr")
    with pytest.raises(ValueError, match="files must be a path or a list of paths"):
        config_paths(5, "files")


def test_parse_frame_ids_forms():
    assert parse_frame_ids(None, "ids") is None
    assert parse_frame_ids("all", "ids") is None
    assert parse_frame_ids("", "ids") is None
    assert parse_frame_ids(7, "ids") == (7,)
    assert parse_frame_ids([5, 0, 2], "ids") == (5, 0, 2)
    assert parse_frame_ids("2-5", "ids") == (2, 3, 4, 5)
    with pytest.raises(ValueError, match="ids range needs lo <= hi"):
        parse_frame_ids("5-2", "ids")
    with pytest.raises(ValueError, match="ids is not an integer list"):
        parse_frame_ids("0 1 2", "ids")
