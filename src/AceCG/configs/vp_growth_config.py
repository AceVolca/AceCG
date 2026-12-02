"""Parser for standalone VP Growth workflow config files.

A VP Growth ``.acg`` file is a pre-flight descriptor consumed by
:mod:`AceCG.workflows.vp_growth`. It declares only what the grower needs:

- ``[aa_ref]``: CG-only (no VP) reference topology, AA-mapped trajectory,
  frame selection, and whether to persist reference forces.
- ``[vp]``: output location, runtime knobs, and static topology knobs
  (selection, atomtype_order, clash parameters).
- ``[vp_atoms | vp_bonds | vp_angles | vp_dihedrals | vp_pairs]``: VP atom
  types and bonded/pair interactions. ``[vp_dihedrals]`` is accepted
  for forward compatibility even though the current model does not
  use dihedrals.

The trainer config stack (``parse_acg_file``) is untouched; this module
reuses the low-level ``parse_acg_text`` tokenizer via its
``extra_sections`` parameter so no syntax forking occurs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Tuple

from .parser import ACGConfigError, _parse_type_names, parse_acg_text
from .utils import config_bool, config_paths, optional_str, parse_frame_ids
from .vp_config import VPConfig, parse_vp_config
from ..io.trajectory import format_for_path


_VP_GROWTH_SECTIONS: frozenset[str] = frozenset(
    {"aa_ref", "vp", "vp_atoms", "vp_bonds", "vp_angles", "vp_dihedrals", "vp_pairs"}
)

_AA_REF_KEYS: frozenset[str] = frozenset(
    {
        "trajectory_files",
        "trajectory_format",
        "ref_topo",
        "ref_topo_type_names",
        "skip_frames",
        "every",
        "n_frames",
        "include_forces",
    }
)

_VP_RUN_KEYS: frozenset[str] = frozenset(
    {
        "output_dir",
        "frame_ids",
        "orientation_seed_base",
        "latent_settings_name",
        "table_points",
        "table_rmin",
        "table_rmax",
        "overwrite",
    }
)

_VP_TOPOLOGY_KEYS: frozenset[str] = frozenset(
    {"selection", "atomtype_order", "clash_max_passes", "clash_min_distance"}
)


@dataclass(frozen=True)
class VPGrowthAARef:
    """AA-reference spec for the VP Growth workflow.

    Attributes
    ----------
    trajectory_files
        One or more AA-mapped CG trajectory files (no VP atoms).
    trajectory_format
        Canonical MDAnalysis format inferred from the first trajectory path or
        supplied explicitly. ``None`` when neither is available.
    ref_topo
        CG-only LAMMPS data file. Treated as the "CG (non-VP)" base;
        whatever atoms are present are treated as non-VP.
    ref_topo_type_names
        ``{lammps_type_id: bead_name}`` mapping. Required whenever any
        ``[vp_*]`` key uses bead-name aliases such as ``VP-HG``. Absent
        ⇒ ``[vp_*]`` keys must use bare stringified LAMMPS ids.
    skip_frames, every, n_frames
        Frame window: start at ``skip_frames``, stride ``every``, take
        ``n_frames`` (0 ⇒ until end of trajectory).
    include_forces
        When ``True`` and the trajectory carries forces, the grower
        writes ``frame_{fid:06d}.forces.npy`` alongside each frame data.
    """

    trajectory_files: Tuple[str, ...] = ()
    trajectory_format: Optional[str] = None
    ref_topo: Optional[str] = None
    ref_topo_type_names: Optional[Dict[int, str]] = None
    skip_frames: int = 0
    every: int = 1
    n_frames: int = 0
    include_forces: bool = False


@dataclass(frozen=True)
class VPGrowthRun:
    """Runtime knobs for the VP Growth workflow.

    All paths are resolved relative to the ``.acg`` file's directory when
    the workflow runs; fields stored here are raw strings as authored.
    """

    output_dir: str = ""
    frame_ids: Optional[Tuple[int, ...]] = None
    orientation_seed_base: int = 0
    latent_settings_name: str = "latent.settings"
    table_points: int = 2500
    table_rmin: float = 0.01
    table_rmax: float = 25.0
    overwrite: bool = False


@dataclass(frozen=True)
class VPGrowthConfig:
    """Top-level VP Growth workflow config.

    The three components mirror the three kinds of information the
    grower needs: what to read (``aa_ref``), what to build (``vp``),
    and where to put it (``run``).
    """

    path: Optional[Path] = None
    aa_ref: VPGrowthAARef = field(default_factory=VPGrowthAARef)
    vp: VPConfig = field(default_factory=VPConfig)
    run: VPGrowthRun = field(default_factory=VPGrowthRun)


# ─── Public API ───────────────────────────────────────────────────────


def parse_vp_growth_file(path: str | Path) -> VPGrowthConfig:
    """Load a VP Growth ``.acg`` file into a validated ``VPGrowthConfig``."""
    config_path = Path(path).expanduser().resolve()
    raw = parse_acg_text(
        config_path.read_text(encoding="utf-8"),
        source=str(config_path),
        extra_sections=_VP_GROWTH_SECTIONS,
    )
    return _build_vp_growth_config(raw, path=config_path)


def parse_vp_growth_text(
    text: str, *, source: str = "<memory>", base_dir: Optional[Path] = None
) -> VPGrowthConfig:
    """Parse VP Growth config from raw text (used by tests)."""
    raw = parse_acg_text(text, source=source, extra_sections=_VP_GROWTH_SECTIONS)
    probe_path = (base_dir or Path.cwd()) / "<inline>.acg"
    cfg = _build_vp_growth_config(raw, path=probe_path)
    # In-memory configs keep a ``None`` path so consumers know the file
    # does not exist on disk; base_dir-rooted resolution is callers' job.
    return replace(cfg, path=None)


# ─── Core builder ─────────────────────────────────────────────────────


def _build_vp_growth_config(
    raw: Mapping[str, Mapping[str, Any]], *, path: Path
) -> VPGrowthConfig:
    unknown = set(raw) - _VP_GROWTH_SECTIONS
    if unknown:
        raise ACGConfigError(
            f"VP Growth config {path} has unsupported sections: "
            f"{sorted(unknown)}. Allowed: {sorted(_VP_GROWTH_SECTIONS)}"
        )

    aa_raw: MutableMapping[str, Any] = dict(raw.get("aa_ref", {}))
    vp_raw: MutableMapping[str, Any] = dict(raw.get("vp", {}))
    vp_sub: Dict[str, Dict[str, Any]] = {
        name: dict(raw.get(name, {}))
        for name in ("vp_atoms", "vp_bonds", "vp_angles", "vp_dihedrals", "vp_pairs")
    }

    aa_ref = _build_aa_ref(aa_raw, base_dir=path.parent)
    run = _build_run(vp_raw)
    vp_core = parse_vp_config(vp_sub)
    vp = _apply_vp_topology_overrides(vp_core, vp_raw)

    # Any leftover keys in vp_raw that we didn't recognize?
    if vp_raw:
        raise ACGConfigError(
            f"Unknown [vp] keys in {path}: {sorted(vp_raw)}. "
            f"Allowed: {sorted(_VP_RUN_KEYS | _VP_TOPOLOGY_KEYS)}"
        )

    _validate_alias_consistency(vp, aa_ref)

    return VPGrowthConfig(path=path, aa_ref=aa_ref, vp=vp, run=run)


def _build_aa_ref(
    aa_raw: MutableMapping[str, Any], *, base_dir: Path
) -> VPGrowthAARef:
    unknown = set(aa_raw) - _AA_REF_KEYS
    if unknown:
        raise ACGConfigError(
            f"Unknown [aa_ref] keys: {sorted(unknown)}. "
            f"Allowed: {sorted(_AA_REF_KEYS)}"
        )

    trajectory_files = config_paths(
        aa_raw.pop("trajectory_files", None), "[aa_ref] trajectory_files"
    )
    ref_topo = optional_str(aa_raw.pop("ref_topo", None))
    if ref_topo is None:
        raise ACGConfigError("[aa_ref] ref_topo is required.")

    type_names = _parse_type_names(
        aa_raw.pop("ref_topo_type_names", None),
        base_dir=base_dir,
        field_label="[aa_ref] ref_topo_type_names",
    )

    return VPGrowthAARef(
        trajectory_files=trajectory_files,
        trajectory_format=format_for_path(
            trajectory_files[0] if trajectory_files else None,
            explicit_format=aa_raw.pop("trajectory_format", None),
        ),
        ref_topo=ref_topo,
        ref_topo_type_names=type_names,
        skip_frames=int(aa_raw.pop("skip_frames", 0)),
        every=int(aa_raw.pop("every", 1)),
        n_frames=int(aa_raw.pop("n_frames", 0)),
        # VP growth reads a blank boolean value (``include_forces =``) as false.
        include_forces=config_bool(
            aa_raw.pop("include_forces", False) or False, "[aa_ref] include_forces"
        ),
    )


def _build_run(vp_raw: MutableMapping[str, Any]) -> VPGrowthRun:
    output_dir = optional_str(vp_raw.pop("output_dir", None))
    if output_dir is None:
        raise ACGConfigError("[vp] output_dir is required.")

    return VPGrowthRun(
        output_dir=output_dir,
        frame_ids=parse_frame_ids(vp_raw.pop("frame_ids", None), "[vp] frame_ids"),
        orientation_seed_base=int(vp_raw.pop("orientation_seed_base", 0)),
        latent_settings_name=str(
            vp_raw.pop("latent_settings_name", "latent.settings")
        ),
        table_points=int(vp_raw.pop("table_points", 2500)),
        table_rmin=float(vp_raw.pop("table_rmin", 0.01)),
        table_rmax=float(vp_raw.pop("table_rmax", 25.0)),
        # A blank ``overwrite =`` reads as false, as for ``include_forces``.
        overwrite=config_bool(vp_raw.pop("overwrite", False) or False, "[vp] overwrite"),
    )


def _apply_vp_topology_overrides(
    vp_core: VPConfig, vp_raw: MutableMapping[str, Any]
) -> VPConfig:
    """Pull static-topology keys out of the ``[vp]`` section into ``VPConfig``.

    Consumes keys in ``_VP_TOPOLOGY_KEYS`` from ``vp_raw``; leaves
    run-time keys (``_VP_RUN_KEYS``) alone for :func:`_build_run`.
    """
    kwargs: Dict[str, Any] = {}
    if "selection" in vp_raw:
        kwargs["selection"] = optional_str(vp_raw.pop("selection"))
    if "atomtype_order" in vp_raw:
        order = str(vp_raw.pop("atomtype_order")).strip().lower()
        if order not in {"front", "back"}:
            raise ACGConfigError(
                f"[vp] atomtype_order must be 'front' or 'back', got {order!r}."
            )
        kwargs["atomtype_order"] = order
    if "clash_max_passes" in vp_raw:
        kwargs["clash_max_passes"] = int(vp_raw.pop("clash_max_passes"))
    if "clash_min_distance" in vp_raw:
        kwargs["clash_min_distance"] = float(vp_raw.pop("clash_min_distance"))
    return replace(vp_core, **kwargs) if kwargs else vp_core


# ─── Cross-section validation ─────────────────────────────────────────


def _validate_alias_consistency(vp: VPConfig, aa_ref: VPGrowthAARef) -> None:
    """Ensure ``[vp_*]`` type labels are consistently named or numbered.

    With an alias mapping present, every type label must be either a VP
    atom name (from ``[vp_atoms]``) or a value in
    ``aa_ref.ref_topo_type_names``. Without an alias mapping, every
    non-VP label must be a bare stringified positive integer. Mixed mode
    is forbidden: a single config cannot use both aliases and bare ids.
    """
    vp_names = set(vp.vp_names)
    alias_values = (
        set(aa_ref.ref_topo_type_names.values())
        if aa_ref.ref_topo_type_names is not None
        else set()
    )

    all_labels: set[str] = set()
    for group in (vp.bonds, vp.angles, vp.pairs):
        for ix in group:
            all_labels.update(ix.type_keys)
    if vp.default_pair is not None:
        all_labels.discard("default")  # sentinel, not a type label

    non_vp_labels = all_labels - vp_names - {"default"}
    if not non_vp_labels:
        return

    if aa_ref.ref_topo_type_names is None:
        # No alias table → every non-VP label must be a bare positive integer.
        for lbl in non_vp_labels:
            if not (lbl.isdigit() and int(lbl) > 0):
                raise ACGConfigError(
                    f"[vp_*] references non-VP type label {lbl!r}, but "
                    f"[aa_ref] ref_topo_type_names is not set. Either add "
                    f"an alias mapping or use bare LAMMPS type ids "
                    f"(e.g. '1', '2')."
                )
        return

    # Alias table present: labels must either match an alias value or be
    # a VP name. Bare integers are disallowed in this mode.
    bad = non_vp_labels - alias_values
    bare_ints = {lbl for lbl in bad if lbl.isdigit()}
    if bare_ints:
        raise ACGConfigError(
            f"[vp_*] mixes alias names with bare integer type ids "
            f"{sorted(bare_ints)}; mixed mode is not allowed. Either "
            f"replace them with alias names from ref_topo_type_names "
            f"or drop the alias table entirely."
        )
    unresolved = bad - bare_ints
    if unresolved:
        raise ACGConfigError(
            f"[vp_*] references unknown type labels {sorted(unresolved)}. "
            f"Known VP names: {sorted(vp_names)}. "
            f"Known alias values: {sorted(alias_values)}."
        )
