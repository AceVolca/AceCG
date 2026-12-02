"""AceCG configuration loading and parsing.

Public API
----------
parse_acg_file          – ``.acg`` → ``ACGConfig`` model
parse_acg_text          – raw text  → section dicts
build_acg_config        – section dicts → ``ACGConfig`` model
parse_vp_growth_file    – VP Growth ``.acg`` → ``VPGrowthConfig`` model
"""

from __future__ import annotations

from .models import ACGConfig, IBIConfig
from .parser import (
    ACGConfigError,
    build_acg_config,
    parse_acg_file,
    parse_acg_text,
)
from .trajmap_config import (
    TrajMapAA,
    TrajMapConfig,
    TrajMapForceMapping,
    TrajMapMapping,
    TrajMapRun,
    parse_trajmap_file,
    parse_trajmap_text,
)
from .vp_config import VPConfig, parse_vp_config
from .vp_growth_config import (
    VPGrowthAARef,
    VPGrowthConfig,
    VPGrowthRun,
    parse_vp_growth_file,
    parse_vp_growth_text,
)
from .mapping_config import (
    ContiguousMappingConstraints,
    MappingInputConfig,
    MappingObjectiveConfig,
    MappingOutputConfig,
    MappingSolverConfig,
    MappingWorkflowConfig,
    UnrestrictedMappingOptions,
    parse_mapping_file,
    parse_mapping_text,
)
from .henm_config import (
    HeteroENMInputConfig,
    HeteroENMOutputConfig,
    HeteroENMSettings,
    HeteroENMWorkflowConfig,
    parse_henm_file,
    parse_henm_text,
)

__all__ = [
    "ACGConfig",
    "ACGConfigError",
    "IBIConfig",
    "TrajMapAA",
    "TrajMapConfig",
    "TrajMapForceMapping",
    "TrajMapMapping",
    "TrajMapRun",
    "VPConfig",
    "VPGrowthAARef",
    "VPGrowthConfig",
    "VPGrowthRun",
    "ContiguousMappingConstraints",
    "MappingInputConfig",
    "MappingObjectiveConfig",
    "MappingOutputConfig",
    "MappingSolverConfig",
    "MappingWorkflowConfig",
    "UnrestrictedMappingOptions",
    "HeteroENMInputConfig",
    "HeteroENMOutputConfig",
    "HeteroENMSettings",
    "HeteroENMWorkflowConfig",
    "build_acg_config",
    "parse_acg_file",
    "parse_acg_text",
    "parse_trajmap_file",
    "parse_trajmap_text",
    "parse_vp_config",
    "parse_vp_growth_file",
    "parse_vp_growth_text",
    "parse_mapping_file",
    "parse_mapping_text",
    "parse_henm_file",
    "parse_henm_text",
]
