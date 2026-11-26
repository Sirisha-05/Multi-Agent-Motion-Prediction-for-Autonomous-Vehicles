"""Road geometry builders, lane boundary helpers, and lane-graph connectivity validation."""

from __future__ import annotations

import numpy as np

from mobi05.core.geometry import wrap_angle
from mobi05.core.schemas import (
    LaneMarkingType,
    LaneSegment,
    RoadNetwork,
    TrafficControl,
    TrafficLightState,
)


def compute_lane_boundaries(
    centerline: np.ndarray,
    lane_width: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute left and right boundary polylines parallel to a 2D centerline."""
    pts = np.asarray(centerline, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 2:
        raise ValueError(f"Centerline must have shape [N>=2, 2], got {pts.shape}")

    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-6)
    # Left normal is (-ty, tx)
    left_normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    half_w = np.float32(lane_width * 0.5)
    left_boundary = (pts + half_w * left_normals).astype(np.float32)
    right_boundary = (pts - half_w * left_normals).astype(np.float32)
    return left_boundary, right_boundary


def make_lane_segment(
    lane_id: str,
    centerline: np.ndarray,
    lane_width: float = 3.5,
    left_marking: LaneMarkingType = LaneMarkingType.DASHED_WHITE,
    right_marking: LaneMarkingType = LaneMarkingType.SOLID_WHITE,
    is_intersection: bool = False,
    is_crosswalk: bool = False,
    has_stop_sign: bool = False,
    traffic_light_state: TrafficLightState = TrafficLightState.NONE,
    speed_limit_mps: float = 13.89,
    left_neighbor_id: str | None = None,
    right_neighbor_id: str | None = None,
) -> LaneSegment:
    """Create a geometrically consistent LaneSegment with derived boundaries."""
    pts = np.asarray(centerline, dtype=np.float32)
    left_b, right_b = compute_lane_boundaries(pts, lane_width=lane_width)
    return LaneSegment(
        lane_id=lane_id,
        centerline=pts,
        left_boundary=left_b,
        right_boundary=right_b,
        left_marking=left_marking,
        right_marking=right_marking,
        is_intersection=is_intersection,
        is_crosswalk=is_crosswalk,
        has_stop_sign=has_stop_sign,
        traffic_light_state=traffic_light_state,
        speed_limit_mps=speed_limit_mps,
        left_neighbor_id=left_neighbor_id,
        right_neighbor_id=right_neighbor_id,
    )


def make_cubic_bezier_centerline(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    num_points: int = 16,
) -> np.ndarray:
    """Sample a smooth cubic Bezier curve [num_points, 2] between endpoints p0 and p3."""
    t = np.linspace(0.0, 1.0, num_points, dtype=np.float32)[:, None]
    omt = 1.0 - t
    pts = (
        (omt**3) * p0[None, :]
        + 3.0 * (omt**2) * t * p1[None, :]
        + 3.0 * omt * (t**2) * p2[None, :]
        + (t**3) * p3[None, :]
    )
    return pts.astype(np.float32)


def make_crosswalk_control(
    control_id: str,
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    width: float = 3.0,
) -> tuple[LaneSegment, TrafficControl]:
    """Create both a crosswalk TrafficControl polygon and an associated LaneSegment."""
    p0 = np.asarray(start_xy, dtype=np.float32)
    p1 = np.asarray(end_xy, dtype=np.float32)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length < 1e-4:
        raise ValueError("Crosswalk start and end points must be distinct.")
    tangent = d / length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    half_w = np.float32(width * 0.5)
    polygon = np.stack(
        [
            p0 - half_w * normal,
            p1 - half_w * normal,
            p1 + half_w * normal,
            p0 + half_w * normal,
        ],
        axis=0,
    ).astype(np.float32)
    centerline = np.linspace(p0, p1, 8, dtype=np.float32)
    seg = make_lane_segment(
        lane_id=f"{control_id}_lane",
        centerline=centerline,
        lane_width=width,
        left_marking=LaneMarkingType.CROSSWALK,
        right_marking=LaneMarkingType.CROSSWALK,
        is_crosswalk=True,
        speed_limit_mps=2.0,
    )
    ctrl = TrafficControl(
        control_id=control_id,
        control_type="crosswalk",
        position=((p0 + p1) * 0.5).astype(np.float32),
        heading=float(np.arctan2(tangent[1], tangent[0])),
        polygon=polygon,
    )
    return seg, ctrl


def connect_lanes(network: RoadNetwork, pred_id: str, succ_id: str) -> None:
    """Connect predecessor lane to successor lane symmetrically."""
    pred = network.lanes[pred_id]
    succ = network.lanes[succ_id]
    if succ_id not in pred.successors:
        pred.successors.append(succ_id)
    if pred_id not in succ.predecessors:
        succ.predecessors.append(pred_id)


def _lane_start_heading(seg: LaneSegment) -> float:
    d = seg.centerline[1] - seg.centerline[0]
    return float(np.arctan2(d[1], d[0]))


def _lane_end_heading(seg: LaneSegment) -> float:
    d = seg.centerline[-1] - seg.centerline[-2]
    return float(np.arctan2(d[1], d[0]))


def validate_road_network(
    network: RoadNetwork,
    max_gap_m: float = 0.75,
    max_heading_jump_deg: float = 60.0,
) -> list[str]:
    """Validate lane geometry, reciprocal graph links, and connection continuity."""
    errors: list[str] = []
    if not network.lanes:
        errors.append("RoadNetwork has zero lanes.")
        return errors

    for key, seg in network.lanes.items():
        if key != seg.lane_id:
            errors.append(f"Lane key {key!r} mismatches lane_id {seg.lane_id!r}.")
        if seg.centerline.ndim != 2 or seg.centerline.shape[0] < 2 or seg.centerline.shape[1] != 2:
            errors.append(f"Lane {key!r} has invalid centerline shape {seg.centerline.shape}.")
            continue
        if not np.isfinite(seg.centerline).all():
            errors.append(f"Lane {key!r} has non-finite coordinates.")
        seg_len = float(np.sum(np.linalg.norm(np.diff(seg.centerline, axis=0), axis=1)))
        if seg_len < 0.25:
            errors.append(f"Lane {key!r} is degenerately short ({seg_len:.3f} m).")

        for succ_id in seg.successors:
            if succ_id not in network.lanes:
                errors.append(f"Lane {key!r} references missing successor {succ_id!r}.")
                continue
            succ = network.lanes[succ_id]
            if key not in succ.predecessors:
                errors.append(f"Asymmetric link: {key!r} -> {succ_id!r} missing in predecessors.")
            gap = float(np.linalg.norm(seg.centerline[-1] - succ.centerline[0]))
            if gap > max_gap_m:
                errors.append(f"Discontinuity {key!r} -> {succ_id!r}: gap {gap:.3f} m > {max_gap_m} m.")
            d_yaw = abs(float(wrap_angle(_lane_end_heading(seg) - _lane_start_heading(succ))))
            if np.rad2deg(d_yaw) > max_heading_jump_deg:
                errors.append(
                    f"Heading jump {key!r} -> {succ_id!r}: {np.rad2deg(d_yaw):.1f} deg > {max_heading_jump_deg} deg."
                )

        for pred_id in seg.predecessors:
            if pred_id not in network.lanes:
                errors.append(f"Lane {key!r} references missing predecessor {pred_id!r}.")
            elif key not in network.lanes[pred_id].successors:
                errors.append(f"Asymmetric link: {pred_id!r} -> {key!r} missing in successors.")

        for nbr_id in (seg.left_neighbor_id, seg.right_neighbor_id):
            if nbr_id is not None and nbr_id not in network.lanes:
                errors.append(f"Lane {key!r} references missing neighbor {nbr_id!r}.")

    return errors


def assert_valid_road_network(network: RoadNetwork, **kwargs: float) -> None:
    """Raise ValueError if any lane-graph geometric or topological check fails."""
    errors = validate_road_network(network, **kwargs)
    if errors:
        raise ValueError("Invalid RoadNetwork:\n- " + "\n- ".join(errors))
