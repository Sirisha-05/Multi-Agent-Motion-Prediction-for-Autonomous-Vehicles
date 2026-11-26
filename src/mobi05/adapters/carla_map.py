"""Converter from CARLA map topology and waypoints to MOBI-05 RoadNetwork/LaneSegment.

Works with any CARLA-compatible map object exposing ``get_topology()`` without
requiring the ``carla`` Python package to be installed at import time.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mobi05.core.schemas import LaneMarkingType, LaneSegment, RoadNetwork


def _wp_xy(wp: Any, convert_lh_to_rh: bool = True) -> tuple[float, float]:
    loc = wp.transform.location
    x = float(loc.x)
    y = -float(loc.y) if convert_lh_to_rh else float(loc.y)
    return x, y


def _wp_lane_key(wp: Any) -> str:
    return f"r{wp.road_id}_l{wp.lane_id}_s{getattr(wp, 'section_id', 0)}"


def _compute_boundaries(centerline: np.ndarray, lane_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Offset centerline by +/- half_width along local normal."""
    n = len(centerline)
    half_w = 0.5 * max(float(lane_width), 1.0)
    tangents = np.zeros_like(centerline)
    if n >= 2:
        tangents[:-1] = centerline[1:] - centerline[:-1]
        tangents[-1] = tangents[-2]
    norms = np.linalg.norm(tangents, axis=-1, keepdims=True).clip(min=1e-6)
    tangents = tangents / norms
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)
    left = (centerline + half_w * normals).astype(np.float32)
    right = (centerline - half_w * normals).astype(np.float32)
    return left, right


def convert_carla_map_to_road_network(
    carla_map: Any,
    town_name: str = "Town01",
    step_m: float = 2.0,
    max_points_per_segment: int = 100,
    convert_lh_to_rh: bool = True,
) -> RoadNetwork:
    """Convert a CARLA ``carla.Map`` (or mock) into a MOBI-05 ``RoadNetwork``.

    Preserves lane centerlines, left/right boundaries, intersection flags,
    predecessor/successor connectivity, and left/right lane neighbors.
    """
    topology = carla_map.get_topology()
    lanes: dict[str, LaneSegment] = {}
    segment_by_start_key: dict[str, str] = {}
    raw_edges: list[tuple[str, Any, Any]] = []

    for idx, (wp_start, wp_end) in enumerate(topology):
        lane_id = f"{_wp_lane_key(wp_start)}_{idx}"
        pts: list[tuple[float, float]] = [_wp_xy(wp_start, convert_lh_to_rh)]
        curr = wp_start
        end_xy = _wp_xy(wp_end, convert_lh_to_rh)

        for _ in range(max_points_per_segment):
            if math.hypot(pts[-1][0] - end_xy[0], pts[-1][1] - end_xy[1]) <= step_m * 0.75:
                break
            nxt_list = curr.next(step_m)
            if not nxt_list:
                break
            curr = nxt_list[0]
            xy = _wp_xy(curr, convert_lh_to_rh)
            if math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) < 1e-3:
                break
            pts.append(xy)

        if math.hypot(pts[-1][0] - end_xy[0], pts[-1][1] - end_xy[1]) > 1e-2:
            pts.append(end_xy)
        if len(pts) < 2:
            pts.append((pts[0][0] + 0.5, pts[0][1]))

        cl = np.asarray(pts, dtype=np.float32)
        lane_width = float(getattr(wp_start, "lane_width", 3.5))
        left_b, right_b = _compute_boundaries(cl, lane_width)

        left_wp = wp_start.get_left_lane() if hasattr(wp_start, "get_left_lane") else None
        right_wp = wp_start.get_right_lane() if hasattr(wp_start, "get_right_lane") else None

        lanes[lane_id] = LaneSegment(
            lane_id=lane_id,
            centerline=cl,
            left_boundary=left_b,
            right_boundary=right_b,
            left_marking=LaneMarkingType.DASHED_WHITE,
            right_marking=LaneMarkingType.DASHED_WHITE,
            is_intersection=bool(getattr(wp_start, "is_junction", False)),
            speed_limit_mps=float(getattr(wp_start, "speed_limit", 13.89)),
            left_neighbor_id=_wp_lane_key(left_wp) if left_wp is not None else None,
            right_neighbor_id=_wp_lane_key(right_wp) if right_wp is not None else None,
        )
        segment_by_start_key.setdefault(_wp_lane_key(wp_start), lane_id)
        raw_edges.append((lane_id, wp_start, wp_end))

    # Wire predecessor / successor connectivity from topology endpoints
    for lane_id, _, wp_end in raw_edges:
        end_key = _wp_lane_key(wp_end)
        succ_id = segment_by_start_key.get(end_key)
        if succ_id and succ_id != lane_id:
            if succ_id not in lanes[lane_id].successors:
                lanes[lane_id].successors.append(succ_id)
            if lane_id not in lanes[succ_id].predecessors:
                lanes[succ_id].predecessors.append(lane_id)

    return RoadNetwork(
        layout_name=f"carla_{town_name}",
        lanes=lanes,
        metadata={"source": "carla", "town_name": town_name},
    )
