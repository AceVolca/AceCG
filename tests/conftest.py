"""Make the package under test and repository-local test helpers importable.

An AceCG on ``PYTHONPATH`` (a source snapshot) is the one under test;
otherwise this checkout's ``src`` goes ahead of any installed copy.
"""
import os
import sys
from pathlib import Path

_on_path = [Path(entry) for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
if not any((entry / "AceCG").is_dir() for entry in _on_path):
    _src = Path(__file__).resolve().parent.parent / "src"
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

_tests = Path(__file__).resolve().parent
if str(_tests) not in sys.path:
    sys.path.insert(0, str(_tests))
