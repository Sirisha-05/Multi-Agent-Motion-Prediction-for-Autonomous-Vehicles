"""Parametric road layout generators for the MOBI-05 Road Environment Studio."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from mobi05.core.schemas import (
    LaneMarkingType,
    RoadNetwork,
    TrafficControl,
    TrafficLightState,
)
from mobi05.studio.road_elements import (
    connect_lanes,
    make_crosswalk_control,
    make_cubic_bezier_centerline,
    make_lane_segment,
)


def _line_points(start: tuple[float, float], end: tuple[float, float], num: int = 24) -> np.ndarray:
    p0 = np.array(start, dtype=np.float32)
    p1 = np.array(end, dtype=np.float32)
    return np.linspace(p0, p1, num, dtype=np.float32)


def _wire_bidirectional_pair(
    lanes: dict[str, Any],
    id_a: str,
    id_b: str,
) -> None:
    """Link opposite-direction adjacent lanes? No—same-direction neighbors only."""
    lanes[id_a].left_neighbor_id = id_b
    lanes[id_b].right_neighbor_id = id_a


def build_straight_multilane(
    num_lanes_per_dir: int = 2,
    length: float = 240.0,
    lane_width: float = 3.5,
    with_crosswalk: bool = True,
    signal_state: TrafficLightState = TrafficLightState.GREEN,
) -> RoadNetwork:
    """Build a straight multi-lane bidirectional road with markings and optional crosswalk."""
    net = RoadNetwork(layout_name="straight_multilane", metadata={"lane_width": lane_width})
    half_len = length * 0.5

    # Eastbound lanes (y < 0, heading 0): lane 0 is inner (nearest median), lane k is outer
    eb_ids: list[str] = []
    for idx in range(num_lanes_per_dir):
        y = -(idx + 0.5) * lane_width
        lane_id = f"eb_lane_{idx}"
        eb_ids.append(lane_id)
        left_mark = LaneMarkingType.DOUBLE_YELLOW if idx == 0 else LaneMarkingType.DASHED_WHITE
        right_mark = LaneMarkingType.SOLID_WHITE if idx == num_lanes_per_dir - 1 else LaneMarkingType.DASHED_WHITE
        net.lanes[lane_id] = make_lane_segment(
            lane_id=lane_id,
            centerline=_line_points((-half_len, y), (half_len, y), 32),
            lane_width=lane_width,
            left_marking=left_mark,
            right_marking=right_mark,
            traffic_light_state=signal_state if with_crosswalk else TrafficLightState.NONE,
            speed_limit_mps=16.67,
        )
    for idx in range(num_lanes_per_dir - 1):
        # Outer lane (idx+1) has inner lane (idx) on its left
        net.lanes[eb_ids[idx]].right_neighbor_id = eb_ids[idx + 1]
        net.lanes[eb_ids[idx + 1]].left_neighbor_id = eb_ids[idx]

    # Westbound lanes (y > 0, heading pi)
    wb_ids: list[str] = []
    for idx in range(num_lanes_per_dir):
        y = (idx + 0.5) * lane_width
        lane_id = f"wb_lane_{idx}"
        wb_ids.append(lane_id)
        left_mark = LaneMarkingType.DOUBLE_YELLOW if idx == 0 else LaneMarkingType.DASHED_WHITE
        right_mark = LaneMarkingType.SOLID_WHITE if idx == num_lanes_per_dir - 1 else LaneMarkingType.DASHED_WHITE
        net.lanes[lane_id] = make_lane_segment(
            lane_id=lane_id,
            centerline=_line_points((half_len, y), (-half_len, y), 32),
            lane_width=lane_width,
            left_marking=left_mark,
            right_marking=right_mark,
            traffic_light_state=signal_state if with_crosswalk else TrafficLightState.NONE,
            speed_limit_mps=16.67,
        )
    for idx in range(num_lanes_per_dir - 1):
        net.lanes[wb_ids[idx]].right_neighbor_id = wb_ids[idx + 1]
        net.lanes[wb_ids[idx + 1]].left_neighbor_id = wb_ids[idx]

    if with_crosswalk:
        cw_span = num_lanes_per_dir * lane_width + 1.0
        cw_seg, cw_ctrl = make_crosswalk_control(
            "cw_mid",
            np.array([15.0, -cw_span], dtype=np.float32),
            np.array([15.0, cw_span], dtype=np.float32),
            width=3.5,
        )
        net.lanes[cw_seg.lane_id] = cw_seg
        net.controls.append(cw_ctrl)
        net.controls.append(
            TrafficControl(
                control_id="tl_mid_eb",
                control_type="traffic_light",
                position=np.array([12.0, -cw_span], dtype=np.float32),
                heading=0.0,
                state=signal_state,
            )
        )
    return net


def build_curved_road(
    radius: float = 75.0,
    arc_deg: float = 90.0,
    straight_ext: float = 55.0,
    lane_width: float = 3.5,
) -> RoadNetwork:
    """Build a tangent-continuous curved bidirectional road (entry -> arc -> exit)."""
    net = RoadNetwork(layout_name="curved_road", metadata={"radius": radius, "arc_deg": arc_deg})
    arc_rad = np.deg2rad(arc_deg)
    thetas = np.linspace(-np.pi * 0.5, -np.pi * 0.5 + arc_rad, 28, dtype=np.float32)

    for dir_name, r_offset, reverse in [
        ("outer_ccw", +0.5 * lane_width, False),
        ("inner_cw", -0.5 * lane_width, True),
    ]:
        r = radius + r_offset
        arc_pts = np.stack([r * np.cos(thetas), r * np.sin(thetas)], axis=-1).astype(np.float32)
        if reverse:
            arc_pts = arc_pts[::-1].copy()

        # Tangent at start and end of arc_pts
        t_start = arc_pts[1] - arc_pts[0]
        t_start = t_start / np.linalg.norm(t_start)
        t_end = arc_pts[-1] - arc_pts[-2]
        t_end = t_end / np.linalg.norm(t_end)

        entry_pts = np.linspace(arc_pts[0] - straight_ext * t_start, arc_pts[0], 14, dtype=np.float32)
        exit_pts = np.linspace(arc_pts[-1], arc_pts[-1] + straight_ext * t_end, 14, dtype=np.float32)

        entry_id = f"{dir_name}_entry"
        curve_id = f"{dir_name}_curve"
        exit_id = f"{dir_name}_exit"
        for lid, pts in [(entry_id, entry_pts), (curve_id, arc_pts), (exit_id, exit_pts)]:
            net.lanes[lid] = make_lane_segment(
                lane_id=lid,
                centerline=pts,
                lane_width=lane_width,
                left_marking=LaneMarkingType.DOUBLE_YELLOW,
                right_marking=LaneMarkingType.SOLID_WHITE,
                speed_limit_mps=13.89,
            )
        connect_lanes(net, entry_id, curve_id)
        connect_lanes(net, curve_id, exit_id)

    return net


def build_four_way_intersection(
    arm_length: float = 95.0,
    box_half: float = 12.0,
    lane_width: float = 3.5,
    signalized: bool = True,
) -> RoadNetwork:
    """Build a 4-way intersection with straight, left-turn, and right-turn connectors."""
    net = RoadNetwork(
        layout_name="four_way_intersection",
        metadata={"box_half": box_half, "lane_width": lane_width, "signalized": signalized},
    )
    hw = 0.5 * lane_width

    # Approaches in/out: W (left, -x), E (right, +x), S (bottom, -y), N (top, +y)
    # Right-hand traffic:
    # W->E incoming at y = -hw (-box_half-arm -> -box_half); outgoing W->W_out at y = +hw (-box_half -> -box_half-arm)
    # E->W incoming at y = +hw (+box_half+arm -> +box_half); outgoing E_out at y = -hw (+box_half -> +box_half+arm)
    # S->N incoming at x = +hw (-box_half-arm -> -box_half); outgoing S_out at x = -hw (-box_half -> -box_half-arm)
    # N->S incoming at x = -hw (+box_half+arm -> +box_half); outgoing N_out at x = +hw (+box_half -> +box_half+arm)
    arms = {
        "W": ((-box_half - arm_length, -hw), (-box_half, -hw), (-box_half, hw), (-box_half - arm_length, hw), TrafficLightState.GREEN),
        "E": ((box_half + arm_length, hw), (box_half, hw), (box_half, -hw), (box_half + arm_length, -hw), TrafficLightState.GREEN),
        "S": ((hw, -box_half - arm_length), (hw, -box_half), (-hw, -box_half), (-hw, -box_half - arm_length), TrafficLightState.RED),
        "N": ((-hw, box_half + arm_length), (-hw, box_half), (hw, box_half), (hw, box_half + arm_length), TrafficLightState.RED),
    }

    for name, (in_s, in_e, out_s, out_e, tl_state) in arms.items():
        net.lanes[f"{name}_in"] = make_lane_segment(
            lane_id=f"{name}_in",
            centerline=_line_points(in_s, in_e, 20),
            lane_width=lane_width,
            left_marking=LaneMarkingType.DOUBLE_YELLOW,
            right_marking=LaneMarkingType.SOLID_WHITE,
            has_stop_sign=not signalized,
            traffic_light_state=tl_state if signalized else TrafficLightState.NONE,
        )
        net.lanes[f"{name}_out"] = make_lane_segment(
            lane_id=f"{name}_out",
            centerline=_line_points(out_s, out_e, 20),
            lane_width=lane_width,
            left_marking=LaneMarkingType.DOUBLE_YELLOW,
            right_marking=LaneMarkingType.SOLID_WHITE,
        )

    # Interior movements: (from_arm, to_arm, ctrl_scale_in, ctrl_scale_out)
    # Note: W_in goes East (+x), E_out goes East (+x); S_in goes North (+y), N_out goes North (+y)
    # Let's define movement triplets (in_arm -> out_arm):
    # W -> E (straight), W -> S (right), W -> N (left)
    # E -> W (straight), E -> N (right), E -> S (left)
    # S -> N (straight), S -> E (right), S -> W (left)
    # N -> S (straight), N -> W (right), N -> E (left)
    movements = [
        ("W", "E", "straight"),
        ("W", "S", "right"),
        ("W", "N", "left"),
        ("E", "W", "straight"),
        ("E", "N", "right"),
        ("E", "S", "left"),
        ("S", "N", "straight"),
        ("S", "E", "right"),
        ("S", "W", "left"),
        ("N", "S", "straight"),
        ("N", "W", "right"),
        ("N", "E", "left"),
    ]
    for src, dst, kind in movements:
        in_seg = net.lanes[f"{src}_in"]
        out_seg = net.lanes[f"{dst}_out"]
        p0 = in_seg.centerline[-1]
        p3 = out_seg.centerline[0]
        t_in = in_seg.centerline[-1] - in_seg.centerline[-2]
        t_in = t_in / np.linalg.norm(t_in)
        t_out = out_seg.centerline[1] - out_seg.centerline[0]
        t_out = t_out / np.linalg.norm(t_out)

        if kind == "straight":
            pts = np.linspace(p0, p3, 14, dtype=np.float32)
        else:
            chord = float(np.linalg.norm(p3 - p0))
            handle = chord * (0.55 if kind == "left" else 0.50)
            p1 = p0 + handle * t_in
            p2 = p3 - handle * t_out
            pts = make_cubic_bezier_centerline(p0, p1, p2, p3, num_points=16)

        conn_id = f"conn_{src}_to_{dst}"
        net.lanes[conn_id] = make_lane_segment(
            lane_id=conn_id,
            centerline=pts,
            lane_width=lane_width,
            left_marking=LaneMarkingType.NONE,
            right_marking=LaneMarkingType.NONE,
            is_intersection=True,
            speed_limit_mps=11.11 if kind == "straight" else 8.33,
        )
        connect_lanes(net, f"{src}_in", conn_id)
        connect_lanes(net, conn_id, f"{dst}_out")

    # Crosswalks & Traffic Controls around box_half
    cw_offset = box_half - 1.5
    cw_specs = [
        ("cw_W", (-cw_offset, -lane_width * 1.3), (-cw_offset, lane_width * 1.3)),
        ("cw_E", (cw_offset, -lane_width * 1.3), (cw_offset, lane_width * 1.3)),
        ("cw_S", (-lane_width * 1.3, -cw_offset), (lane_width * 1.3, -cw_offset)),
        ("cw_N", (-lane_width * 1.3, cw_offset), (lane_width * 1.3, cw_offset)),
    ]
    for cid, s_xy, e_xy in cw_specs:
        cw_seg, cw_ctrl = make_crosswalk_control(
            cid,
            np.array(s_xy, dtype=np.float32),
            np.array(e_xy, dtype=np.float32),
            width=2.8,
        )
        net.lanes[cw_seg.lane_id] = cw_seg
        net.controls.append(cw_ctrl)

    for name, (_, in_e, _, _, tl_state) in arms.items():
        ctrl_type = "traffic_light" if signalized else "stop_sign"
        net.controls.append(
            TrafficControl(
                control_id=f"{ctrl_type}_{name}",
                control_type=ctrl_type,  # type: ignore[arg-type]
                position=np.array(in_e, dtype=np.float32),
                state=tl_state if signalized else TrafficLightState.NONE,
            )
        )

    return net


def build_t_junction(
    arm_length: float = 95.0,
    box_half: float = 11.0,
    lane_width: float = 3.5,
    stop_controlled: bool = True,
) -> RoadNetwork:
    """Build a 3-way T-junction (East-West main road + South minor stem)."""
    net = RoadNetwork(
        layout_name="t_junction",
        metadata={"box_half": box_half, "lane_width": lane_width, "stop_controlled": stop_controlled},
    )
    hw = 0.5 * lane_width
    arms = {
        "W": ((-box_half - arm_length, -hw), (-box_half, -hw), (-box_half, hw), (-box_half - arm_length, hw), False),
        "E": ((box_half + arm_length, hw), (box_half, hw), (box_half, -hw), (box_half + arm_length, -hw), False),
        "S": ((hw, -box_half - arm_length), (hw, -box_half), (-hw, -box_half), (-hw, -box_half - arm_length), stop_controlled),
    }
    for name, (in_s, in_e, out_s, out_e, has_stop) in arms.items():
        net.lanes[f"{name}_in"] = make_lane_segment(
            lane_id=f"{name}_in",
            centerline=_line_points(in_s, in_e, 20),
            lane_width=lane_width,
            left_marking=LaneMarkingType.DOUBLE_YELLOW,
            right_marking=LaneMarkingType.SOLID_WHITE,
            has_stop_sign=has_stop,
        )
        net.lanes[f"{name}_out"] = make_lane_segment(
            lane_id=f"{name}_out",
            centerline=_line_points(out_s, out_e, 20),
            lane_width=lane_width,
            left_marking=LaneMarkingType.DOUBLE_YELLOW,
            right_marking=LaneMarkingType.SOLID_WHITE,
        )
        if has_stop:
            net.controls.append(
                TrafficControl(
                    control_id=f"stop_{name}",
                    control_type="stop_sign",
                    position=np.array(in_e, dtype=np.float32),
                )
            )

    movements = [
        ("W", "E", "straight"),
        ("W", "S", "right"),
        ("E", "W", "straight"),
        ("E", "S", "left"),
        ("S", "E", "right"),
        ("S", "W", "left"),
    ]
    for src, dst, kind in movements:
        in_seg = net.lanes[f"{src}_in"]
        out_seg = net.lanes[f"{dst}_out"]
        p0, p3 = in_seg.centerline[-1], out_seg.centerline[0]
        t_in = in_seg.centerline[-1] - in_seg.centerline[-2]
        t_in /= np.linalg.norm(t_in)
        t_out = out_seg.centerline[1] - out_seg.centerline[0]
        t_out /= np.linalg.norm(t_out)
        if kind == "straight":
            pts = np.linspace(p0, p3, 14, dtype=np.float32)
        else:
            chord = float(np.linalg.norm(p3 - p0))
            pts = make_cubic_bezier_centerline(p0, p0 + 0.52 * chord * t_in, p3 - 0.52 * chord * t_out, p3, 16)
        conn_id = f"conn_{src}_to_{dst}"
        net.lanes[conn_id] = make_lane_segment(
            lane_id=conn_id,
            centerline=pts,
            lane_width=lane_width,
            left_marking=LaneMarkingType.NONE,
            right_marking=LaneMarkingType.NONE,
            is_intersection=True,
            speed_limit_mps=11.11 if kind == "straight" else 8.33,
        )
        connect_lanes(net, f"{src}_in", conn_id)
        connect_lanes(net, conn_id, f"{dst}_out")

    cw_seg, cw_ctrl = make_crosswalk_control(
        "cw_S",
        np.array([-lane_width * 1.2, -(box_half - 1.5)], dtype=np.float32),
        np.array([lane_width * 1.2, -(box_half - 1.5)], dtype=np.float32),
        width=2.8,
    )
    net.lanes[cw_seg.lane_id] = cw_seg
    net.controls.append(cw_ctrl)
    return net


def build_roundabout(
    ring_radius: float = 20.0,
    arm_length: float = 85.0,
    lane_width: float = 3.8,
) -> RoadNetwork:
    """Build a 4-arm single-lane counterclockwise roundabout with connected ring & flared arms."""
    net = RoadNetwork(
        layout_name="roundabout",
        metadata={"ring_radius": ring_radius, "lane_width": lane_width},
    )
    # 4 ring quadrants between entry/exit anchor angles:
    # Arm angles: E=0, N=pi/2, W=pi, S=3pi/2.
    # For each arm at angle alpha:
    # - incoming lane meets ring at alpha - delta_a (right side of arm facing ring)
    # - outgoing lane leaves ring at alpha + delta_a
    #Wait: counterclockwise ring increases angle!
    # At East arm (alpha=0): approach from +x heading West (-x) -> right-hand incoming is y > 0 (angle +delta_a -> NO! Wait: approaching East->West, right side is +y, so entry is at +delta_a? Wait: if ring goes CCW (increasing angle), at angle +0, tangent is +y (North). Coming from East (+x) heading -x, turning RIGHT to go CCW (+y) means entry is at -delta_a or +delta_a? Let's trace!
    # At South (alpha = -pi/2), tangent of CCW ring is +x (East). Incoming from South heading North (+y) is at x > 0 (right side), so it enters the ring at angle -pi/2 + delta_a? Let's check exact coordinates!
    # South incoming: x = +half_w, y from -R-arm to -(R + flare). Tangent +y turns right into ring tangent (+x at angle -pi/2 + delta)! Wait: at angle -pi/2, ring tangent is (+1, 0). At angle 0, ring tangent is (0, +1). So from South (+y) turning right to go (+x) -> enters near -pi/2 + 0.12? No, x=+half_w is at angle > -pi/2! Wait: at angle -pi/2, x = 0, y = -R. At x = +half_w, angle is > -pi/2 (~ -pi/2 + asin(hw/R)). YES!
    # Outgoing at South: x = -half_w, heading -y (angle < -pi/2, i.e., -pi/2 - asin(hw/R)).
    # Let's check CCW order around the circle:
    # S_out (-pi/2 - da) -> S_in (-pi/2 + da) -> E_out (0 - da) -> E_in (0 + da) -> N_out (pi/2 - da) -> N_in (pi/2 + da) -> W_out (pi - da) -> W_in (pi + da) -> S_out!
    # Look how geometrically exact that is: 8 ring arcs connecting every exit/entry anchor cleanly!
    da = 0.22  # radians (~12.6 deg) half-separation for entry/exit junctions on ring
    arm_defs = [
        ("S", -0.5 * np.pi),
        ("E", 0.0),
        ("N", 0.5 * np.pi),
        ("W", np.pi),
    ]
    # Ring junction angles in CCW order: (name, angle)
    ring_nodes: list[tuple[str, float]] = []
    for name, alpha in arm_defs:
        ring_nodes.append((f"{name}_exit_j", alpha - da))
        ring_nodes.append((f"{name}_entry_j", alpha + da))

    # Build 8 ring segments
    n_nodes = len(ring_nodes)
    for i in range(n_nodes):
        n0, a0 = ring_nodes[i]
        n1, a1 = ring_nodes[(i + 1) % n_nodes]
        if a1 <= a0:
            a1 += 2.0 * np.pi
        thetas = np.linspace(a0, a1, 14, dtype=np.float32)
        pts = np.stack([ring_radius * np.cos(thetas), ring_radius * np.sin(thetas)], axis=-1).astype(np.float32)
        seg_id = f"ring_{n0}_to_{n1}"
        net.lanes[seg_id] = make_lane_segment(
            lane_id=seg_id,
            centerline=pts,
            lane_width=lane_width,
            left_marking=LaneMarkingType.SOLID_WHITE,
            right_marking=LaneMarkingType.DASHED_WHITE,
            is_intersection=True,
            speed_limit_mps=9.72,
        )

    # Connect ring loop
    for i in range(n_nodes):
        curr_id = f"ring_{ring_nodes[i][0]}_to_{ring_nodes[(i + 1) % n_nodes][0]}"
        next_id = f"ring_{ring_nodes[(i + 1) % n_nodes][0]}_to_{ring_nodes[(i + 2) % n_nodes][0]}"
        connect_lanes(net, curr_id, next_id)

    # Build entry & exit arms + tangent-matched Bezier connectors into/out of ring_nodes
    outer_r = ring_radius + 14.0
    hw = 0.5 * lane_width
    for idx, (name, alpha) in enumerate(arm_defs):
        u_rad = np.array([np.cos(alpha), np.sin(alpha)], dtype=np.float32)
        # Right-hand vector when facing INWARD (-u_rad) is CCW (+tangent = (-sin a, cos a))?
        # Wait: facing inward (-u_rad): at South (alpha=-pi/2), u_rad=(0,-1), inward=(0,+1), right is (+1,0)=(-sin a, cos a)!
        u_right_inward = np.array([-np.sin(alpha), np.cos(alpha)], dtype=np.float32)

        in_start = (outer_r + arm_length) * u_rad + hw * u_right_inward
        in_end = outer_r * u_rad + hw * u_right_inward
        out_start = outer_r * u_rad - hw * u_right_inward
        out_end = (outer_r + arm_length) * u_rad - hw * u_right_inward

        net.lanes[f"{name}_in"] = make_lane_segment(
            lane_id=f"{name}_in",
            centerline=np.linspace(in_start, in_end, 18, dtype=np.float32),
            lane_width=lane_width,
            left_marking=LaneMarkingType.DOUBLE_YELLOW,
            right_marking=LaneMarkingType.SOLID_WHITE,
            has_stop_sign=True,
        )
        net.lanes[f"{name}_out"] = make_lane_segment(
            lane_id=f"{name}_out",
            centerline=np.linspace(out_start, out_end, 18, dtype=np.float32),
            lane_width=lane_width,
            left_marking=LaneMarkingType.DOUBLE_YELLOW,
            right_marking=LaneMarkingType.SOLID_WHITE,
        )

        # Entry flare: in_end -> ring entry node (alpha + da), tangent = CCW tangent at (alpha + da)
        a_entry = alpha + da
        p3_in = np.array([ring_radius * np.cos(a_entry), ring_radius * np.sin(a_entry)], dtype=np.float32)
        t_ring_in = np.array([-np.sin(a_entry), np.cos(a_entry)], dtype=np.float32)
        t_arm_in = -u_rad
        entry_conn = make_cubic_bezier_centerline(
            in_end, in_end + 6.0 * t_arm_in, p3_in - 6.0 * t_ring_in, p3_in, num_points=12
        )
        entry_cid = f"{name}_entry_conn"
        net.lanes[entry_cid] = make_lane_segment(
            lane_id=entry_cid,
            centerline=entry_conn,
            lane_width=lane_width,
            is_intersection=True,
            speed_limit_mps=8.33,
        )
        connect_lanes(net, f"{name}_in", entry_cid)
        # Entry node is ring_nodes[2*idx + 1]
        ring_after_entry = f"ring_{ring_nodes[2 * idx + 1][0]}_to_{ring_nodes[(2 * idx + 2) % n_nodes][0]}"
        connect_lanes(net, entry_cid, ring_after_entry)

        # Exit flare: ring exit node (alpha - da) -> out_start
        a_exit = alpha - da
        p0_out = np.array([ring_radius * np.cos(a_exit), ring_radius * np.sin(a_exit)], dtype=np.float32)
        t_ring_out = np.array([-np.sin(a_exit), np.cos(a_exit)], dtype=np.float32)
        t_arm_out = u_rad
        exit_conn = make_cubic_bezier_centerline(
            p0_out, p0_out + 6.0 * t_ring_out, out_start - 6.0 * t_arm_out, out_start, num_points=12
        )
        exit_cid = f"{name}_exit_conn"
        net.lanes[exit_cid] = make_lane_segment(
            lane_id=exit_cid,
            centerline=exit_conn,
            lane_width=lane_width,
            is_intersection=True,
            speed_limit_mps=9.72,
        )
        ring_before_exit = f"ring_{ring_nodes[(2 * idx - 1) % n_nodes][0]}_to_{ring_nodes[2 * idx][0]}"
        connect_lanes(net, ring_before_exit, exit_cid)
        connect_lanes(net, exit_cid, f"{name}_out")

    return net


def build_merging_lane(
    lane_width: float = 3.5,
) -> RoadNetwork:
    """Build a 2-lane mainline highway with an angled acceleration on-ramp merging cleanly."""
    net = RoadNetwork(layout_name="merging_lane", metadata={"lane_width": lane_width})
    # Mainline: x in [-110, 0] (pre-merge) and [0, 120] (post-merge), y = +1.75 (inner) and -1.75 (outer)
    # Ramp: approaches from (-90, -24) to (-25, -5.25), then smooth taper (-25, -5.25) -> (0, -1.75) joining main_outer_post!
    y_inner = +0.5 * lane_width
    y_outer = -0.5 * lane_width

    net.lanes["main_inner"] = make_lane_segment(
        lane_id="main_inner",
        centerline=_line_points((-110.0, y_inner), (120.0, y_inner), 40),
        lane_width=lane_width,
        left_marking=LaneMarkingType.SOLID_WHITE,
        right_marking=LaneMarkingType.DASHED_WHITE,
        speed_limit_mps=22.22,
    )
    net.lanes["main_outer_pre"] = make_lane_segment(
        lane_id="main_outer_pre",
        centerline=_line_points((-110.0, y_outer), (0.0, y_outer), 20),
        lane_width=lane_width,
        left_marking=LaneMarkingType.DASHED_WHITE,
        right_marking=LaneMarkingType.SOLID_WHITE,
        speed_limit_mps=22.22,
    )
    net.lanes["main_outer_post"] = make_lane_segment(
        lane_id="main_outer_post",
        centerline=_line_points((0.0, y_outer), (120.0, y_outer), 22),
        lane_width=lane_width,
        left_marking=LaneMarkingType.DASHED_WHITE,
        right_marking=LaneMarkingType.SOLID_WHITE,
        speed_limit_mps=22.22,
    )
    connect_lanes(net, "main_outer_pre", "main_outer_post")

    # Ramp approach + smooth S-taper into (0, y_outer) with horizontal exit tangent
    p_ramp_start = np.array([-95.0, -22.0], dtype=np.float32)
    p_ramp_join = np.array([-35.0, -7.0], dtype=np.float32)
    net.lanes["ramp_approach"] = make_lane_segment(
        lane_id="ramp_approach",
        centerline=np.linspace(p_ramp_start, p_ramp_join, 16, dtype=np.float32),
        lane_width=lane_width,
        left_marking=LaneMarkingType.SOLID_WHITE,
        right_marking=LaneMarkingType.SOLID_WHITE,
        speed_limit_mps=16.67,
    )
    t_ramp = (p_ramp_join - p_ramp_start) / np.linalg.norm(p_ramp_join - p_ramp_start)
    p_merge_end = np.array([0.0, y_outer], dtype=np.float32)
    t_main = np.array([1.0, 0.0], dtype=np.float32)
    taper_pts = make_cubic_bezier_centerline(
        p_ramp_join,
        p_ramp_join + 14.0 * t_ramp,
        p_merge_end - 14.0 * t_main,
        p_merge_end,
        num_points=16,
    )
    net.lanes["ramp_merge"] = make_lane_segment(
        lane_id="ramp_merge",
        centerline=taper_pts,
        lane_width=lane_width,
        left_marking=LaneMarkingType.DASHED_WHITE,
        right_marking=LaneMarkingType.SOLID_WHITE,
        speed_limit_mps=19.44,
    )
    connect_lanes(net, "ramp_approach", "ramp_merge")
    connect_lanes(net, "ramp_merge", "main_outer_post")
    return net


LAYOUT_BUILDERS: dict[str, Callable[..., RoadNetwork]] = {
    "straight_multilane": build_straight_multilane,
    "curved_road": build_curved_road,
    "four_way_intersection": build_four_way_intersection,
    "t_junction": build_t_junction,
    "roundabout": build_roundabout,
    "merging_lane": build_merging_lane,
}


def build_layout(name: str, **kwargs: Any) -> RoadNetwork:
    """Build a parameterized RoadNetwork by layout name."""
    key = name.strip().lower()
    if key not in LAYOUT_BUILDERS:
        available = ", ".join(sorted(LAYOUT_BUILDERS.keys()))
        raise KeyError(f"Unknown layout {name!r}. Available: [{available}]")
    return LAYOUT_BUILDERS[key](**kwargs)
