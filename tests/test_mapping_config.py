from __future__ import annotations

import pytest

from AceCG.configs.parser import ACGConfigError
from AceCG.configs.mapping_config import parse_mapping_text


def test_mapping_config_parses_common_objective_and_seed_list():
    config = parse_mapping_text(
        """
[mapping_input]
topology_files = ["a.pdb", "b.pdb"]
trajectory_files = ["a.xtc", "b.xtc"]
selection = protein and name CA
already_aligned = true
ensemble_weighting = equal_trajectory

[mapping_objective]
dynamic_weight = 1.0
geometry_weight = 0.25
fragment_weight = 0.5
normalization = weighted_scatter

[mapping_solver]
method = unrestricted
n_sites = 20
n_starts = 2
seeds = [14902, 20437]

[mapping_output]
output_dir = results/mapping
coordinate_policy = ones
force_policy = sum
"""
    )
    assert config.solver.method == "unrestricted"
    assert config.solver.unrestricted.seeds == (14902, 20437)
    assert config.objective.geometry_weight == 0.25


def test_unrestricted_mapping_config_requires_recorded_seeds():
    with pytest.raises(ACGConfigError, match="requires one explicit seed"):
        parse_mapping_text(
            """
[mapping_input]
topology_files = ["a.pdb"]
trajectory_files = ["a.xtc"]

[mapping_solver]
method = unrestricted
n_sites = 2

[mapping_output]
output_dir = results/mapping
"""
        )
