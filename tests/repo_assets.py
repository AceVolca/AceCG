"""Inputs that a public AceCG clone may lack, and the skip markers of the tests that read them.

- ``tests/test_data/openmscg``: OpenMSCG example data, which AceCG does not
  redistribute.
- ``data/``: the source data of ``configs/pipelines``, to be published
  separately (see ``configs/pipelines/README.md``).
- An OpenMSCG source checkout (https://github.com/uchicago-voth/OpenMSCG),
  named by the ``OPENMSCG_SOURCE`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OPENMSCG_FIXTURES = ROOT / "tests" / "test_data" / "openmscg"
PIPELINE_DATA = ROOT / "data"
OPENMSCG_SOURCE = Path(os.environ.get("OPENMSCG_SOURCE", "OPENMSCG_SOURCE-is-unset"))

needs_openmscg_fixtures = pytest.mark.skipif(
    not OPENMSCG_FIXTURES.is_dir(),
    reason="OpenMSCG example data (tests/test_data/openmscg) are not distributed with AceCG",
)
needs_pipeline_data = pytest.mark.skipif(
    not (PIPELINE_DATA / "catalog.yaml").is_file(),
    reason="pipeline source data (data/) are not distributed with AceCG yet",
)
