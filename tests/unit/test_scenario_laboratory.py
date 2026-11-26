"""Stage 2 Phase 2 tests: Scenario Laboratory (8 primary + 5 extensible) and tagger."""

from __future__ import annotations

import numpy as np
import pytest

from mobi05.core.schemas import AgentType
from mobi05.studio import (
    ALL_SCENARIOS,
    EXTENSIBLE_SCENARIOS,
    PRIMARY_SCENARIOS,
    assert_valid_road_network,
    generate_scenario,
    tag_scene,
)


def test_scenario_counts_cover_primary_and_extensible() -> None:
    assert len(PRIMARY_SCENARIOS) == 8
    assert len(EXTENSIBLE_SCENARIOS) == 5
    assert len(ALL_SCENARIOS) == 13


@pytest.mark.parametrize("scenario_name", ALL_SCENARIOS)
def test_all_scenarios_generate_consistent_synthetic_scenes(scenario_name: str) -> None:
    scene_a = generate_scenario(scenario_name, seed=101)
    scene_b = generate_scenario(scenario_name, seed=101)

    assert scene_a.source == "synthetic"
    assert scene_a.is_synthetic is True
    assert scene_a.metadata.get("label") == "SYNTHETIC"
    assert scenario_name in scene_a.scenario_tags
    assert scene_a.dt == pytest.approx(0.1)
    assert scene_a.t_obs == 50 and scene_a.t_pred == 60
    assert len(scene_a.agents) >= 3
    assert_valid_road_network(scene_a.road_network)

    # Focal agent must exist and have full valid future & finite kinematics
    focal = [a for a in scene_a.agents if a.agent_id == scene_a.focal_agent_id]
    assert len(focal) == 1
    f_track = focal[0]
    assert f_track.is_focal is True
    assert f_track.positions.shape == (110, 2)
    assert f_track.velocities.shape == (110, 2)
    assert f_track.headings.shape == (110,)
    assert f_track.valid_mask.all()
    assert np.isfinite(f_track.positions).all()
    assert np.isfinite(f_track.velocities).all()

    # Deterministic reproducibility under fixed seed
    f_track_b = next(a for a in scene_b.agents if a.agent_id == scene_b.focal_agent_id)
    assert np.allclose(f_track.positions, f_track_b.positions)

    # Scenario tagger works cleanly
    tags = tag_scene(scene_a)
    assert scenario_name in tags


def test_pedestrian_and_braking_dynamics_checks() -> None:
    ped_scene = generate_scenario("pedestrian_crossing", seed=7)
    assert any(a.agent_type == AgentType.PEDESTRIAN for a in ped_scene.agents)

    brake_scene = generate_scenario("sudden_braking", seed=7)
    lead = next(a for a in brake_scene.agents if a.agent_id == "lead_braker")
    speeds = np.linalg.norm(lead.velocities, axis=1)
    # Lead braker slows down significantly after t=4.2s (step 42)
    assert speeds[40] > speeds[80] + 4.0

    emerge_scene = generate_scenario("pedestrian_emergence", seed=7)
    em_ped = next(a for a in emerge_scene.agents if a.agent_id == "emergent_ped")
    assert not em_ped.valid_mask[:25].all()
    assert em_ped.valid_mask[25:].all()
