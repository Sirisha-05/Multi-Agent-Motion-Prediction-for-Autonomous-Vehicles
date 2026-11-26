"""Stage 1 Phase 2 tests: Road Environment Studio layouts and lane-graph connectivity."""

from __future__ import annotations

import numpy as np
import pytest

from mobi05.core.schemas import TrafficLightState
from mobi05.studio import (
    LAYOUT_BUILDERS,
    assert_valid_road_network,
    build_layout,
    validate_road_network,
)


@pytest.mark.parametrize("layout_name", sorted(LAYOUT_BUILDERS.keys()))
def test_all_road_layouts_pass_connectivity_and_geometry_validation(layout_name: str) -> None:
    network = build_layout(layout_name)
    assert network.layout_name == layout_name
    errors = validate_road_network(network)
    assert errors == [], f"{layout_name} validation errors: {errors}"
    assert_valid_road_network(network)

    for seg in network.lanes.values():
        assert seg.left_boundary is not None and seg.right_boundary is not None
        assert seg.left_boundary.shape == seg.centerline.shape
        assert seg.right_boundary.shape == seg.centerline.shape


def test_intersection_and_roundabout_metadata_and_controls() -> None:
    inter = build_layout("four_way_intersection", signalized=True)
    assert any(seg.is_intersection for seg in inter.lanes.values())
    assert any(seg.is_crosswalk for seg in inter.lanes.values())
    assert any(ctrl.control_type == "traffic_light" for ctrl in inter.controls)
    assert any(ctrl.control_type == "crosswalk" for ctrl in inter.controls)

    inter_stop = build_layout("four_way_intersection", signalized=False)
    assert any(ctrl.control_type == "stop_sign" for ctrl in inter_stop.controls)
    assert any(seg.has_stop_sign for seg in inter_stop.lanes.values())

    tj = build_layout("t_junction", stop_controlled=True)
    assert "S_in" in tj.lanes and tj.lanes["S_in"].has_stop_sign is True
    assert "conn_S_to_E" in tj.lanes and "conn_W_to_S" in tj.lanes

    rb = build_layout("roundabout")
    ring_segs = [lid for lid in rb.lanes if lid.startswith("ring_")]
    assert len(ring_segs) == 8
    # Every ring segment must have 1 ring successor (and possibly an exit connector)
    for lid in ring_segs:
        assert any(s.startswith("ring_") for s in rb.lanes[lid].successors)

    merge = build_layout("merging_lane")
    assert "main_outer_post" in merge.lanes["ramp_merge"].successors
    assert "main_outer_post" in merge.lanes["main_outer_pre"].successors

    straight = build_layout("straight_multilane", signal_state=TrafficLightState.RED)
    assert straight.lanes["eb_lane_0"].right_neighbor_id == "eb_lane_1"
    assert straight.lanes["eb_lane_1"].left_neighbor_id == "eb_lane_0"
    assert np.isfinite(straight.lanes["eb_lane_0"].centerline).all()
