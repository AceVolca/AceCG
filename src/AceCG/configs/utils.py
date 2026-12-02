"""Stateless config-parsing utilities.

Pure functions with no config-object dependency — safe to use in notebooks,
scripts, and workflow ``_build_*`` methods alike.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, Tuple

from ..potentials import POTENTIAL_REGISTRY


_FRAME_DATA_FILE_RE = re.compile(r"^frame_(\d+)\.data$")

_FORCE_FILE_DIGIT_RUN_RE = re.compile(r"\d+")


def extract_frame_id_from_data_file(path: str | Path) -> int:
    """Return the integer frame id from a ``frame_<id>.data`` filename."""
    candidate = Path(path)
    match = _FRAME_DATA_FILE_RE.fullmatch(candidate.name)
    if match is None:
        raise ValueError(
            f"Expected a frame data file named 'frame_<integer>.data', got {candidate!s}"
        )
    return int(match.group(1))


def extract_frame_id_from_force_file(path: str | Path) -> int:
    """Return the integer frame id from a reference-force npy filename.

    Force-pool files may be named ``frame_000035.forces.npy``,
    ``frame_000035_forces.npy``, ``forces_35.npy`` etc.  The only contract is
    that exactly one frame-id digit run appears in the filename stem; multiple
    *distinct* digit runs, or none, are rejected.  Duplicate digit runs with
    identical value (e.g. ``frame_35_rep35.npy``) are accepted.
    """
    candidate = Path(path)
    stem = candidate.name
    for suffix in (".npy",):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    digit_runs = _FORCE_FILE_DIGIT_RUN_RE.findall(stem)
    if not digit_runs:
        raise ValueError(
            f"Force-pool filename {candidate.name!r} contains no frame-id digit run."
        )
    unique = {int(run) for run in digit_runs}
    if len(unique) != 1:
        raise ValueError(
            f"Force-pool filename {candidate.name!r} contains ambiguous frame-id "
            f"digit runs {sorted(unique)}; expected a single frame id."
        )
    return next(iter(unique))


def parse_exclude_setting(
    exclude: Optional[str],
) -> Tuple[str, str]:
    """Map an ``.acg`` ``exclude`` token to ``(exclude_bonded, exclude_option)``.

    ======== =============== ==============
    .acg     exclude_bonded  exclude_option
    ======== =============== ==============
    ``100``  ``"100"``       ``"none"``
    ``110``  ``"110"``       ``"none"``
    ``111``  ``"111"``       ``"none"``
    ``resid````"111"``       ``"resid"``
    ``molid````"111"``       ``"molid"``
    *None*   ``"111"``       ``"resid"``
    ======== =============== ==============
    """
    if exclude is None:
        return ("111", "resid")
    token = str(exclude).strip().lower()
    if token in ("100", "110", "111"):
        return (token, "none")
    if token in ("resid", "molid"):
        return ("111", token)
    raise ValueError(
        f"Unsupported exclude value {exclude!r}; "
        "expected one of '100', '110', '111', 'resid', 'molid'."
    )


def parse_pair_style_options(
    pair_style_command: Optional[str],
) -> Tuple[str, Optional[list]]:
    """Translate a user-facing ``pair_style`` command into Read/WriteLmpFF args.

    Returns ``(style, sel_styles)`` where *sel_styles* is ``None`` unless the
    pair style is ``hybrid``.
    """
    if not pair_style_command:
        return "table", None
    tokens = str(pair_style_command).split()
    if not tokens:
        return "table", None
    head = tokens[0].strip().lower()
    if head.startswith("hybrid"):
        known_styles = {str(style).strip().lower() for style in POTENTIAL_REGISTRY}
        sel_styles = [
            token.strip().lower()
            for token in tokens[1:]
            if token.strip().lower() in known_styles
        ]
        return "hybrid", sel_styles or None
    return head, None


def resolve_config_path(value: Any, base_dir: str | Path) -> Optional[Path]:
    """Resolve a possibly-relative config path against *base_dir*.

    Returns ``None`` for ``None``; otherwise expands ``~``, joins to *base_dir*
    when the value is relative, and resolves it (non-strict).
    """
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve(strict=False)


_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


def parse_bool_token(token: Any, default: Optional[bool] = None) -> Optional[bool]:
    """Map a string token to ``True``/``False`` via the canonical token sets.

    Recognizes ``1/true/yes/on`` and ``0/false/no/off`` (case-insensitive,
    stripped); returns *default* for anything else.
    """
    lowered = str(token).strip().lower()
    if lowered in _TRUE_TOKENS:
        return True
    if lowered in _FALSE_TOKENS:
        return False
    return default


def optional_str(value: Any) -> Optional[str]:
    """Return ``None`` for a missing or blank config value, else the stripped string."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def optional_int(value: Any) -> Optional[int]:
    """Return ``None`` for blank config values, else the integer."""
    return None if value in (None, "") else int(value)


def config_tuple(value: Any) -> Tuple[Any, ...]:
    """Return a scalar-or-list config value as a tuple; blank values give ``()``."""
    if value in (None, ""):
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def config_bool(value: Any, label: str) -> bool:
    """Return a boolean config value spelled ``true/false``, ``yes/no``, ``on/off``, or ``1/0``."""
    if isinstance(value, bool):
        return value
    parsed = parse_bool_token(value) if isinstance(value, (str, int)) else None
    if parsed is None:
        raise ValueError(f"{label} must be a boolean; got {value!r}.")
    return parsed


def config_paths(value: Any, label: str) -> Tuple[str, ...]:
    """Return a path or list of paths as stripped strings; a missing or blank value gives ``()``."""
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item).strip() for item in value)
    raise ValueError(f"{label} must be a path or a list of paths; got {type(value).__name__}.")


def parse_frame_ids(value: Any, label: str) -> Optional[Tuple[int, ...]]:
    """Parse a frame selection: ``None``/``"all"``, an int, a list, or an inclusive ``"lo-hi"``.

    ``None`` means "no explicit selection" (the caller's frame window applies).
    """
    if value is None:
        return None
    if isinstance(value, int):
        return (int(value),)
    if isinstance(value, (list, tuple)):
        return tuple(int(item) for item in value)
    text = str(value).strip()
    if not text or text.lower() == "all":
        return None
    if "-" in text and "," not in text and not text.startswith("["):
        lo_text, hi_text = text.split("-", 1)
        lo, hi = int(lo_text), int(hi_text)
        if hi < lo:
            raise ValueError(f"{label} range needs lo <= hi, got {text!r}.")
        return tuple(range(lo, hi + 1))
    raise ValueError(f"{label} is not an integer list: {text!r}.")
