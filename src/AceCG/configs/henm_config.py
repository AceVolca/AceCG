"""Parser for the HeteroENM config (``acg-henm``).

One ``.acg`` file describes one heterogeneous elastic-network fit of a CG
trajectory, swept over average-structure cutoffs::

    [henm_input]
    trajectory_files = ["cg.xtc"]           # one logical trajectory, in segments
    topology         = cg.data              # optional; supplies per-site masses
    trajectory_format = XTC
    topology_format  = DATA
    start = 0
    every = 1
    n_frames = 0                            # 0: to the end
    temperature = 310.0
    cutoffs = [25.0, 30.0]                  # unique, increasing (Angstrom)
    reference_frame =                       # neighbor-search frame; first selected by default
    skin = 15.0                             # neighbor-search margin (Angstrom)

    [henm_fit]
    initial_spring = 2.0                    # see HeteroENMSettings
    ...

    [henm_output]
    output_dir = results/henm
    default_mass = 1.0                      # per-site mass when no topology is given
    restart_root =                          # earlier run whose springs seed the fit

The trajectory must be whole (no periodic wrapping). The average structure is
the iterated (Procrustes) average of the aligned frames and does not depend on
``reference_frame`` (a trajectory frame index), where the iteration starts.
Candidate edges come from one neighbor search on that frame at the largest
cutoff plus ``skin``; an average-structure edge outside the candidates is an
error that names the skin it needs. A trajectory that drifts far from its
average (a structure relaxing during the run) needs a wider skin or a
reference frame near the middle. The fit settings record lives here,
below the solver that consumes it. The tokenizer is the shared
:func:`~AceCG.configs.parser.parse_acg_text`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .parser import ACGConfigError, parse_acg_text
from .utils import config_bool, config_tuple, optional_int, optional_str


_SECTIONS = frozenset({"henm_input", "henm_fit", "henm_output"})


@dataclass(frozen=True)
class HeteroENMSettings:
    """Spring bounds and iteration controls of the HeteroENM fit.

    The fit converges when every free edge matches its reference variance to
    ``fluctuation_tolerance`` relative (``|v_e - t_e| / t_e``); see
    :mod:`AceCG.solvers.henm`. ``max_spring_ratio`` bounds the change of any
    spring per Newton iteration. ``null_tolerance`` is the relative pivot size
    below which a Hessian direction counts as a zero mode.
    """

    initial_spring: float = 2.0
    minimum_spring: float = 0.002
    maximum_spring: float = 2000.0
    max_iterations: int = 200
    fluctuation_tolerance: float = 1.0e-6
    max_spring_ratio: float = 10.0
    null_tolerance: float = 1.0e-10

    def __post_init__(self) -> None:
        if not (0.0 < self.minimum_spring <= self.initial_spring <= self.maximum_spring):
            raise ValueError("HeteroENM spring bounds must contain the positive initial spring")
        if self.max_iterations < 1:
            raise ValueError("HeteroENM iteration limits must be positive")
        if self.fluctuation_tolerance <= 0.0 or self.max_spring_ratio <= 1.0:
            raise ValueError(
                "HeteroENM fluctuation_tolerance must be positive and max_spring_ratio above 1"
            )


@dataclass(frozen=True)
class HeteroENMInputConfig:
    trajectory_files: Tuple[str, ...] = ()
    topology: Optional[str] = None
    trajectory_format: Optional[str] = None
    topology_format: Optional[str] = None
    start: int = 0
    every: int = 1
    n_frames: int = 0
    temperature: float = 310.0
    cutoffs: Tuple[float, ...] = (30.0,)
    reference_frame: Optional[int] = None
    skin: float = 15.0

    # Here rather than in the parser, so command-line overrides are checked too.
    def __post_init__(self) -> None:
        if self.start < 0 or self.every < 1 or self.n_frames < 0:
            raise ACGConfigError("invalid HeteroENM frame window")
        if self.reference_frame is not None and self.reference_frame < 0:
            raise ACGConfigError("HeteroENM reference_frame must be a frame index")
        if self.skin <= 0.0:
            raise ACGConfigError("HeteroENM skin must be positive")
        if self.temperature <= 0.0 or any(value <= 0.0 for value in self.cutoffs):
            raise ACGConfigError("HeteroENM temperature and cutoffs must be positive")
        if tuple(sorted(set(self.cutoffs))) != tuple(self.cutoffs):
            raise ACGConfigError("HeteroENM cutoffs must be unique and increasing")


@dataclass(frozen=True)
class HeteroENMOutputConfig:
    output_dir: str = ""
    overwrite: bool = False
    default_mass: float = 1.0
    restart_root: Optional[str] = None

    def __post_init__(self) -> None:
        if self.default_mass <= 0.0:
            raise ACGConfigError("HeteroENM default_mass must be positive")


@dataclass(frozen=True)
class HeteroENMWorkflowConfig:
    path: Optional[Path] = None
    input: HeteroENMInputConfig = field(default_factory=HeteroENMInputConfig)
    fit: HeteroENMSettings = field(default_factory=HeteroENMSettings)
    output: HeteroENMOutputConfig = field(default_factory=HeteroENMOutputConfig)


# ─── Public API ───────────────────────────────────────────────────────


def parse_henm_file(path: str | Path) -> HeteroENMWorkflowConfig:
    """Load a HeteroENM ``.acg`` file into a validated :class:`HeteroENMWorkflowConfig`."""
    config_path = Path(path).expanduser().resolve()
    raw = parse_acg_text(
        config_path.read_text(encoding="utf-8"),
        source=str(config_path),
        extra_sections=_SECTIONS,
    )
    return _build_henm_config(raw, path=config_path)


def parse_henm_text(text: str, *, source: str = "<memory>") -> HeteroENMWorkflowConfig:
    """Parse a HeteroENM config from raw text; the result has ``path=None``."""
    raw = parse_acg_text(text, source=source, extra_sections=_SECTIONS)
    return replace(_build_henm_config(raw, path=Path.cwd() / "<inline>.acg"), path=None)


# ─── Core builder ─────────────────────────────────────────────────────


def _build_henm_config(
    raw: Mapping[str, Mapping[str, Any]], *, path: Path
) -> HeteroENMWorkflowConfig:
    unknown_sections = set(raw) - _SECTIONS
    if unknown_sections:
        raise ACGConfigError(f"unsupported HeteroENM sections: {sorted(unknown_sections)}")
    input_raw = dict(raw.get("henm_input", {}))
    fit_raw = dict(raw.get("henm_fit", {}))
    output_raw = dict(raw.get("henm_output", {}))

    input_cfg = HeteroENMInputConfig(
        trajectory_files=tuple(
            str(value) for value in config_tuple(input_raw.pop("trajectory_files", ()))
        ),
        topology=optional_str(input_raw.pop("topology", None)),
        trajectory_format=optional_str(input_raw.pop("trajectory_format", None)),
        topology_format=optional_str(input_raw.pop("topology_format", None)),
        start=int(input_raw.pop("start", 0)),
        every=int(input_raw.pop("every", 1)),
        n_frames=int(input_raw.pop("n_frames", 0)),
        temperature=float(input_raw.pop("temperature", 310.0)),
        cutoffs=tuple(float(value) for value in config_tuple(input_raw.pop("cutoffs", (30.0,)))),
        reference_frame=optional_int(input_raw.pop("reference_frame", None)),
        skin=float(input_raw.pop("skin", 15.0)),
    )
    defaults = HeteroENMSettings()
    fit = HeteroENMSettings(
        initial_spring=float(fit_raw.pop("initial_spring", defaults.initial_spring)),
        minimum_spring=float(fit_raw.pop("minimum_spring", defaults.minimum_spring)),
        maximum_spring=float(fit_raw.pop("maximum_spring", defaults.maximum_spring)),
        max_iterations=int(fit_raw.pop("max_iterations", defaults.max_iterations)),
        fluctuation_tolerance=float(
            fit_raw.pop("fluctuation_tolerance", defaults.fluctuation_tolerance)
        ),
        max_spring_ratio=float(fit_raw.pop("max_spring_ratio", defaults.max_spring_ratio)),
        null_tolerance=float(fit_raw.pop("null_tolerance", defaults.null_tolerance)),
    )
    output = HeteroENMOutputConfig(
        output_dir=str(output_raw.pop("output_dir", "")),
        overwrite=config_bool(output_raw.pop("overwrite", False), "[henm_output] overwrite"),
        default_mass=float(output_raw.pop("default_mass", 1.0)),
        restart_root=optional_str(output_raw.pop("restart_root", None)),
    )
    for section, leftovers in (
        ("henm_input", input_raw),
        ("henm_fit", fit_raw),
        ("henm_output", output_raw),
    ):
        if leftovers:
            raise ACGConfigError(f"unknown [{section}] keys: {sorted(leftovers)}")
    if not input_cfg.trajectory_files:
        raise ACGConfigError("[henm_input] trajectory_files is required")
    if not output.output_dir:
        raise ACGConfigError("[henm_output] output_dir is required")
    return HeteroENMWorkflowConfig(path=path, input=input_cfg, fit=fit, output=output)


__all__ = [
    "HeteroENMInputConfig",
    "HeteroENMOutputConfig",
    "HeteroENMSettings",
    "HeteroENMWorkflowConfig",
    "parse_henm_file",
    "parse_henm_text",
]
