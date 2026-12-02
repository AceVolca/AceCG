"""Parser for the ED-CG / KMC-CG mapping optimization config (``acg-mapopt``).

One ``.acg`` file describes one mapping optimization::

    [mapping_input]
    topology_files   = ["a.pdb", "b.pdb"]     # one topology per trajectory
    trajectory_files = ["a.xtc", "b.xtc"]     # independent ensembles of one molecule
    selection        = protein and name CA    # one mapped item per selected atom
    representation   = trajectory             # trajectory | pca
    frame_start      = 0
    frame_stop       =                        # blank: to the end
    frame_stride     = 1
    already_aligned  = true
    alignment_selection =                     # required when already_aligned = false
    ensemble_weighting = equal_trajectory     # equal_trajectory | equal_frame
    item_weighting   = ones                   # ones | mass

    [mapping_objective]
    dynamic_weight   = 1.0
    geometry_weight  = 0.0
    fragment_weight  = 0.0
    normalization    = weighted_scatter       # weighted_scatter | legacy_pairwise

    [mapping_solver]
    method           = contiguous             # contiguous (ED-CG) | unrestricted (KMC-CG)
    n_sites          = 20
    # contiguous:   min_site_size, max_site_size, required_cuts, forbidden_cuts,
    #               fixed_singletons
    # unrestricted: n_starts, seeds, max_lloyd_passes, max_refinement_passes,
    #               objective_tolerance, retain_top, retain_relative_objective

    [mapping_output]
    output_dir       = results/mapping
    site_prefix      = CG
    coordinate_policy = ones                  # ones | mass
    force_policy     = sum                    # sum | none

The objective and solver option records live here, below the analysis and
solver layers that consume them. The tokenizer is the shared
:func:`~AceCG.configs.parser.parse_acg_text`, reused through its
``extra_sections`` hook.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .parser import ACGConfigError, parse_acg_text
from .utils import config_bool, config_tuple, optional_int, optional_str


_SECTIONS = frozenset(
    {"mapping_input", "mapping_objective", "mapping_solver", "mapping_output"}
)


@dataclass(frozen=True)
class MappingObjectiveConfig:
    """Named terms and normalization of the common ED-CG / KMC-CG objective.

    ``weighted_scatter`` is the AceCG default centroid-scatter form.
    ``legacy_pairwise`` multiplies each cluster scatter by its total item
    weight; for unit weights this is the pairwise-distance form used inside
    legacy ``cged.py``.
    """

    dynamic_weight: float = 1.0
    geometry_weight: float = 0.0
    fragment_weight: float = 0.0
    normalization: str = "weighted_scatter"

    def __post_init__(self) -> None:
        if self.normalization not in {"weighted_scatter", "legacy_pairwise"}:
            raise ValueError(
                "mapping objective normalization must be 'weighted_scatter' "
                "or 'legacy_pairwise'"
            )
        values = (self.dynamic_weight, self.geometry_weight, self.fragment_weight)
        if not all(value >= 0.0 and value < float("inf") for value in values):
            raise ValueError("mapping objective weights must be finite and non-negative")
        if not any(value > 0.0 for value in values):
            raise ValueError("at least one mapping objective term must be active")


@dataclass(frozen=True)
class ContiguousMappingConstraints:
    """Hard constraints of the exact contiguous (ED-CG) solver."""

    min_site_size: int = 1
    max_site_size: Optional[int] = None
    required_cuts: Mapping[Any, Tuple[int, ...]] = field(default_factory=dict)
    forbidden_cuts: Mapping[Any, Tuple[int, ...]] = field(default_factory=dict)
    fixed_singletons: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.min_site_size < 1:
            raise ValueError("min_site_size must be positive")
        if self.max_site_size is not None and self.max_site_size < self.min_site_size:
            raise ValueError("max_site_size must be at least min_site_size")


@dataclass(frozen=True)
class UnrestrictedMappingOptions:
    """Seeded multistart controls of the unrestricted (KMC-CG) solver."""

    n_starts: int = 1
    seeds: Tuple[int, ...] = ()
    max_lloyd_passes: int = 100
    max_refinement_passes: int = 20
    objective_tolerance: float = 1.0e-10
    retain_top: int = 5
    retain_relative_objective: float = 0.01

    def __post_init__(self) -> None:
        if self.n_starts < 1:
            raise ValueError("n_starts must be positive")
        if self.seeds and len(self.seeds) != self.n_starts:
            raise ValueError("when supplied, seeds must contain exactly n_starts values")
        if self.max_lloyd_passes < 1 or self.max_refinement_passes < 1:
            raise ValueError("mapping pass limits must be positive")
        if self.retain_top < 1 or self.retain_relative_objective < 0.0:
            raise ValueError("mapping retention controls must be positive/non-negative")


@dataclass(frozen=True)
class MappingInputConfig:
    topology_files: Tuple[str, ...] = ()
    trajectory_files: Tuple[str, ...] = ()
    selection: str = "protein and name CA"
    representation: str = "trajectory"
    pca_eigenvectors: Optional[str] = None
    pca_eigenvalues: Optional[str] = None
    pca_modes: int = 0
    frame_start: int = 0
    frame_stop: Optional[int] = None
    frame_stride: int = 1
    already_aligned: bool = True
    alignment_selection: Optional[str] = None
    ensemble_weighting: str = "equal_trajectory"
    item_weighting: str = "ones"


@dataclass(frozen=True)
class MappingSolverConfig:
    method: str = "contiguous"
    n_sites: int = 2
    contiguous: ContiguousMappingConstraints = field(default_factory=ContiguousMappingConstraints)
    unrestricted: UnrestrictedMappingOptions = field(default_factory=UnrestrictedMappingOptions)


@dataclass(frozen=True)
class MappingOutputConfig:
    output_dir: str = ""
    result_name: str = "mapping_result.json"
    mapping_yaml_name: str = "mapping.yaml"
    site_prefix: str = "CG"
    coordinate_policy: str = "ones"
    force_policy: str = "sum"
    overwrite: bool = False


@dataclass(frozen=True)
class MappingWorkflowConfig:
    path: Optional[Path] = None
    input: MappingInputConfig = field(default_factory=MappingInputConfig)
    objective: MappingObjectiveConfig = field(default_factory=MappingObjectiveConfig)
    solver: MappingSolverConfig = field(default_factory=MappingSolverConfig)
    output: MappingOutputConfig = field(default_factory=MappingOutputConfig)


# ─── Public API ───────────────────────────────────────────────────────


def parse_mapping_file(path: str | Path) -> MappingWorkflowConfig:
    """Load a mapping ``.acg`` file into a validated :class:`MappingWorkflowConfig`."""
    config_path = Path(path).expanduser().resolve()
    raw = parse_acg_text(
        config_path.read_text(encoding="utf-8"),
        source=str(config_path),
        extra_sections=_SECTIONS,
    )
    return _build_mapping_config(raw, path=config_path)


def parse_mapping_text(text: str, *, source: str = "<memory>") -> MappingWorkflowConfig:
    """Parse a mapping config from raw text; the result has ``path=None``."""
    raw = parse_acg_text(text, source=source, extra_sections=_SECTIONS)
    return replace(_build_mapping_config(raw, path=Path.cwd() / "<inline>.acg"), path=None)


# ─── Core builder ─────────────────────────────────────────────────────


def _build_mapping_config(
    raw: Mapping[str, Mapping[str, Any]], *, path: Path
) -> MappingWorkflowConfig:
    unknown_sections = set(raw) - _SECTIONS
    if unknown_sections:
        raise ACGConfigError(f"unsupported mapping sections: {sorted(unknown_sections)}")
    input_raw = dict(raw.get("mapping_input", {}))
    objective_raw = dict(raw.get("mapping_objective", {}))
    solver_raw = dict(raw.get("mapping_solver", {}))
    output_raw = dict(raw.get("mapping_output", {}))

    input_cfg = MappingInputConfig(
        topology_files=tuple(str(item) for item in config_tuple(input_raw.pop("topology_files", ()))),
        trajectory_files=tuple(str(item) for item in config_tuple(input_raw.pop("trajectory_files", ()))),
        selection=str(input_raw.pop("selection", "protein and name CA")),
        representation=str(input_raw.pop("representation", "trajectory")).lower(),
        pca_eigenvectors=optional_str(input_raw.pop("pca_eigenvectors", None)),
        pca_eigenvalues=optional_str(input_raw.pop("pca_eigenvalues", None)),
        pca_modes=int(input_raw.pop("pca_modes", 0)),
        frame_start=int(input_raw.pop("frame_start", 0)),
        frame_stop=optional_int(input_raw.pop("frame_stop", None)),
        frame_stride=int(input_raw.pop("frame_stride", 1)),
        already_aligned=config_bool(
            input_raw.pop("already_aligned", True), "[mapping_input] already_aligned"
        ),
        alignment_selection=optional_str(input_raw.pop("alignment_selection", None)),
        ensemble_weighting=str(input_raw.pop("ensemble_weighting", "equal_trajectory")),
        item_weighting=str(input_raw.pop("item_weighting", "ones")),
    )
    objective_defaults = MappingObjectiveConfig()
    objective = MappingObjectiveConfig(
        dynamic_weight=float(objective_raw.pop("dynamic_weight", objective_defaults.dynamic_weight)),
        geometry_weight=float(objective_raw.pop("geometry_weight", objective_defaults.geometry_weight)),
        fragment_weight=float(objective_raw.pop("fragment_weight", objective_defaults.fragment_weight)),
        normalization=str(objective_raw.pop("normalization", objective_defaults.normalization)),
    )
    unrestricted_defaults = UnrestrictedMappingOptions()
    solver = MappingSolverConfig(
        method=str(solver_raw.pop("method", "contiguous")).lower(),
        n_sites=int(solver_raw.pop("n_sites", 2)),
        contiguous=ContiguousMappingConstraints(
            min_site_size=int(solver_raw.pop("min_site_size", 1)),
            max_site_size=optional_int(solver_raw.pop("max_site_size", None)),
            required_cuts=_cut_constraints(solver_raw.pop("required_cuts", {})),
            forbidden_cuts=_cut_constraints(solver_raw.pop("forbidden_cuts", {})),
            fixed_singletons=tuple(
                int(item) for item in config_tuple(solver_raw.pop("fixed_singletons", ()))
            ),
        ),
        unrestricted=UnrestrictedMappingOptions(
            n_starts=int(solver_raw.pop("n_starts", unrestricted_defaults.n_starts)),
            seeds=tuple(int(seed) for seed in config_tuple(solver_raw.pop("seeds", ()))),
            max_lloyd_passes=int(
                solver_raw.pop("max_lloyd_passes", unrestricted_defaults.max_lloyd_passes)
            ),
            max_refinement_passes=int(
                solver_raw.pop("max_refinement_passes", unrestricted_defaults.max_refinement_passes)
            ),
            objective_tolerance=float(
                solver_raw.pop("objective_tolerance", unrestricted_defaults.objective_tolerance)
            ),
            retain_top=int(solver_raw.pop("retain_top", unrestricted_defaults.retain_top)),
            retain_relative_objective=float(
                solver_raw.pop(
                    "retain_relative_objective", unrestricted_defaults.retain_relative_objective
                )
            ),
        ),
    )
    # The tokenizer reads a bare ``none`` as None.
    force_policy = output_raw.pop("force_policy", "sum")
    output = MappingOutputConfig(
        output_dir=str(output_raw.pop("output_dir", "")),
        result_name=str(output_raw.pop("result_name", "mapping_result.json")),
        mapping_yaml_name=str(output_raw.pop("mapping_yaml_name", "mapping.yaml")),
        site_prefix=str(output_raw.pop("site_prefix", "CG")),
        coordinate_policy=str(output_raw.pop("coordinate_policy", "ones")),
        force_policy="none" if force_policy is None else str(force_policy).lower(),
        overwrite=config_bool(output_raw.pop("overwrite", False), "[mapping_output] overwrite"),
    )
    for section, leftovers in (
        ("mapping_input", input_raw),
        ("mapping_objective", objective_raw),
        ("mapping_solver", solver_raw),
        ("mapping_output", output_raw),
    ):
        if leftovers:
            raise ACGConfigError(f"unknown [{section}] keys: {sorted(leftovers)}")
    _validate_mapping_config(input_cfg, solver, output)
    return MappingWorkflowConfig(
        path=path,
        input=input_cfg,
        objective=objective,
        solver=solver,
        output=output,
    )


def _validate_mapping_config(
    input_cfg: MappingInputConfig,
    solver: MappingSolverConfig,
    output: MappingOutputConfig,
) -> None:
    if not input_cfg.topology_files:
        raise ACGConfigError("[mapping_input] topology_files is required")
    if input_cfg.representation not in {"trajectory", "pca"}:
        raise ACGConfigError("mapping representation must be trajectory or pca")
    if input_cfg.representation == "trajectory":
        if len(input_cfg.topology_files) != len(input_cfg.trajectory_files):
            raise ACGConfigError("trajectory mapping needs one topology per trajectory")
    elif input_cfg.pca_eigenvectors is None or input_cfg.pca_eigenvalues is None:
        raise ACGConfigError("PCA mapping needs pca_eigenvectors and pca_eigenvalues")
    if input_cfg.frame_start < 0 or input_cfg.frame_stride < 1:
        raise ACGConfigError("invalid mapping frame window")
    if not input_cfg.already_aligned and not input_cfg.alignment_selection:
        raise ACGConfigError("unaligned input requires alignment_selection")
    if input_cfg.ensemble_weighting not in {"equal_trajectory", "equal_frame"}:
        raise ACGConfigError("ensemble_weighting must be equal_trajectory or equal_frame")
    if input_cfg.item_weighting not in {"ones", "mass"}:
        raise ACGConfigError("item_weighting must be ones or mass")
    if solver.method not in {"contiguous", "unrestricted"}:
        raise ACGConfigError("mapping solver method must be contiguous or unrestricted")
    if solver.method == "unrestricted" and not solver.unrestricted.seeds:
        raise ACGConfigError(
            "unrestricted mapping requires one explicit seed per start"
        )
    if not output.output_dir:
        raise ACGConfigError("[mapping_output] output_dir is required")
    if output.coordinate_policy not in {"ones", "mass"}:
        raise ACGConfigError("coordinate_policy must be ones or mass")
    if output.force_policy not in {"sum", "none"}:
        raise ACGConfigError("force_policy must be sum or none")


def _cut_constraints(value: Any) -> Mapping[Any, Tuple[int, ...]]:
    """``{chain: cut positions}`` for ``required_cuts`` / ``forbidden_cuts``."""
    if value in (None, ""):
        return {}
    if not isinstance(value, Mapping):
        raise ACGConfigError("cut constraints must be mappings of chain to cut positions")
    return {
        key: tuple(int(item) for item in config_tuple(items))
        for key, items in value.items()
    }


__all__ = [
    "ContiguousMappingConstraints",
    "MappingInputConfig",
    "MappingObjectiveConfig",
    "MappingOutputConfig",
    "MappingSolverConfig",
    "MappingWorkflowConfig",
    "UnrestrictedMappingOptions",
    "parse_mapping_file",
    "parse_mapping_text",
]
