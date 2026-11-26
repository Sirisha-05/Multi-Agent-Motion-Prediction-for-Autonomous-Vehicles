"""Deterministic Scenario Laboratory generators (8 primary + 5 extensible scenarios)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from mobi05.core.schemas import AgentType, RawScene, TrafficLightState
from mobi05.studio.agents_sim import AgentSimSpec, rollout_agents
from mobi05.studio.layouts import build_layout

PRIMARY_SCENARIOS: tuple[str, ...] = (
    "straight_driving",
    "left_turn",
    "right_turn",
    "lane_change",
    "dense_intersection",
    "sudden_braking",
    "pedestrian_crossing",
    "merging_traffic",
)

EXTENSIBLE_SCENARIOS: tuple[str, ...] = (
    "unprotected_left_turn",
    "vehicle_cut_in",
    "pedestrian_emergence",
    "emergency_braking",
    "multi_agent_conflict",
)

ALL_SCENARIOS: tuple[str, ...] = PRIMARY_SCENARIOS + EXTENSIBLE_SCENARIOS


def _make_raw_scene(
    scene_id: str,
    scenario_name: str,
    layout_name: str,
    network: Any,
    specs: list[AgentSimSpec],
    seed: int,
    dt: float,
    t_obs: int,
    t_pred: int,
    obs_noise_std_m: float,
) -> RawScene:
    rng = np.random.default_rng(seed)
    tracks = rollout_agents(
        network=network,
        specs=specs,
        dt=dt,
        t_obs=t_obs,
        t_pred=t_pred,
        rng=rng,
        obs_noise_std_m=obs_noise_std_m,
    )
    focal_id = next(sp.agent_id for sp in specs if sp.is_focal)
    return RawScene(
        scene_id=scene_id,
        source="synthetic",
        is_synthetic=True,
        dt=dt,
        t_obs=t_obs,
        t_pred=t_pred,
        focal_agent_id=focal_id,
        road_network=network,
        agents=tracks,
        scenario_tags=[scenario_name],
        metadata={
            "label": "SYNTHETIC",
            "scenario": scenario_name,
            "layout": layout_name,
            "seed": seed,
            "timestamps": (np.arange(t_obs + t_pred, dtype=np.float32) * dt).tolist(),
        },
    )


def gen_straight_driving(
    seed: int = 42,
    dt: float = 0.1,
    t_obs: int = 50,
    t_pred: int = 60,
    obs_noise_std_m: float = 0.04,
) -> RawScene:
    rng = np.random.default_rng(seed)
    use_curve = bool(rng.integers(0, 2))
    if use_curve:
        net = build_layout("curved_road")
        lanes_main = ["outer_ccw_entry", "outer_ccw_curve", "outer_ccw_exit"]
        lanes_opp = ["inner_cw_entry", "inner_cw_curve", "inner_cw_exit"]
    else:
        net = build_layout("straight_multilane", with_crosswalk=False)
        lanes_main = ["eb_lane_0"]
        lanes_opp = ["wb_lane_0"]

    v_ego = float(rng.uniform(11.0, 15.0))
    specs = [
        AgentSimSpec("ego", AgentType.VEHICLE, lanes_main, s_init=25.0, v_init=v_ego, v_target=v_ego + 1.0, is_focal=True, lead_agent_id="lead_1"),
        AgentSimSpec("lead_1", AgentType.VEHICLE, lanes_main, s_init=52.0, v_init=v_ego - 0.5, v_target=v_ego),
        AgentSimSpec("rear_1", AgentType.VEHICLE, lanes_main, s_init=4.0, v_init=v_ego, v_target=v_ego, lead_agent_id="ego"),
        AgentSimSpec("opp_1", AgentType.HEAVY_VEHICLE, lanes_opp, s_init=30.0, v_init=12.0, v_target=12.0),
    ]
    return _make_raw_scene(f"syn_straight_{seed}", "straight_driving", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_left_turn(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("four_way_intersection", signalized=True)
    v_ego = float(rng.uniform(8.5, 11.0))
    specs = [
        AgentSimSpec("ego", AgentType.VEHICLE, ["W_in", "conn_W_to_N", "N_out"], s_init=32.0, v_init=v_ego, v_target=9.0, is_focal=True),
        AgentSimSpec("lead_turn", AgentType.VEHICLE, ["W_in", "conn_W_to_N", "N_out"], s_init=55.0, v_init=9.5, v_target=9.5),
        AgentSimSpec("cross_stop", AgentType.VEHICLE, ["N_in", "conn_N_to_S", "S_out"], s_init=48.0, v_init=6.0, v_target=10.0, stop_at_s=92.0),
        AgentSimSpec("opp_right", AgentType.CYCLIST, ["E_in", "conn_E_to_N", "N_out"], s_init=58.0, v_init=5.5, v_target=5.5),
    ]
    return _make_raw_scene(f"syn_left_turn_{seed}", "left_turn", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_right_turn(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("t_junction" if rng.integers(0, 2) else "four_way_intersection")
    v_ego = float(rng.uniform(7.5, 10.5))
    specs = [
        AgentSimSpec("ego", AgentType.VEHICLE, ["W_in", "conn_W_to_S", "S_out"], s_init=35.0, v_init=v_ego, v_target=8.5, is_focal=True),
        AgentSimSpec("main_follow", AgentType.VEHICLE, ["W_in", "conn_W_to_E", "E_out"], s_init=14.0, v_init=11.0, v_target=12.0, lead_agent_id="ego"),
        AgentSimSpec("opp_main", AgentType.VEHICLE, ["E_in", "conn_E_to_W", "W_out"], s_init=35.0, v_init=12.0, v_target=12.0),
        AgentSimSpec("ped_cw", AgentType.PEDESTRIAN, ["cw_S_lane"], s_init=0.5, v_init=1.3, v_target=1.4),
    ]
    return _make_raw_scene(f"syn_right_turn_{seed}", "right_turn", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_lane_change(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("straight_multilane", num_lanes_per_dir=2, with_crosswalk=False)
    v_ego = float(rng.uniform(13.0, 16.5))
    lc_start = float(rng.uniform(4.0, 5.5))
    specs = [
        AgentSimSpec(
            "ego",
            AgentType.VEHICLE,
            ["eb_lane_1"],
            s_init=30.0,
            v_init=v_ego,
            v_target=v_ego + 1.5,
            is_focal=True,
            lateral_offset_init=0.0,
            lateral_offset_target=3.5,
            lane_change_t_start=lc_start,
            lane_change_t_end=lc_start + 3.0,
        ),
        AgentSimSpec("slow_ahead", AgentType.HEAVY_VEHICLE, ["eb_lane_1"], s_init=68.0, v_init=9.5, v_target=9.5),
        AgentSimSpec("inner_ahead", AgentType.VEHICLE, ["eb_lane_0"], s_init=85.0, v_init=16.0, v_target=16.0),
        AgentSimSpec("inner_rear", AgentType.VEHICLE, ["eb_lane_0"], s_init=12.0, v_init=14.0, v_target=14.5),
        AgentSimSpec("wb_1", AgentType.VEHICLE, ["wb_lane_0"], s_init=30.0, v_init=14.0, v_target=14.0),
    ]
    return _make_raw_scene(f"syn_lane_change_{seed}", "lane_change", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_dense_intersection(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("four_way_intersection", signalized=True)
    specs = [
        AgentSimSpec("ego", AgentType.VEHICLE, ["W_in", "conn_W_to_E", "E_out"], s_init=34.0, v_init=10.5, v_target=11.0, is_focal=True, lead_agent_id="w_lead"),
        AgentSimSpec("w_lead", AgentType.VEHICLE, ["W_in", "conn_W_to_N", "N_out"], s_init=54.0, v_init=9.5, v_target=9.5),
        AgentSimSpec("w_follow", AgentType.VEHICLE, ["W_in", "conn_W_to_S", "S_out"], s_init=15.0, v_init=10.0, v_target=10.5, lead_agent_id="ego"),
        AgentSimSpec("e_1", AgentType.VEHICLE, ["E_in", "conn_E_to_W", "W_out"], s_init=38.0, v_init=10.5, v_target=10.5),
        AgentSimSpec("e_2", AgentType.CYCLIST, ["E_in", "conn_E_to_N", "N_out"], s_init=60.0, v_init=5.5, v_target=5.5),
        AgentSimSpec("n_stop_1", AgentType.VEHICLE, ["N_in", "conn_N_to_S", "S_out"], s_init=48.0, v_init=7.0, v_target=9.0, stop_at_s=92.0),
        AgentSimSpec("s_stop_1", AgentType.HEAVY_VEHICLE, ["S_in", "conn_S_to_N", "N_out"], s_init=42.0, v_init=6.5, v_target=8.5, stop_at_s=91.0),
        AgentSimSpec("ped_1", AgentType.PEDESTRIAN, ["cw_N_lane"], s_init=0.4, v_init=1.35, v_target=1.35),
        AgentSimSpec("ped_2", AgentType.PEDESTRIAN, ["cw_S_lane"], s_init=1.2, v_init=1.25, v_target=1.25),
        AgentSimSpec("w_late", AgentType.VEHICLE, ["W_in", "conn_W_to_E", "E_out"], s_init=4.0, v_init=11.0, v_target=11.0, active_t_start=int(rng.integers(5, 18))),
    ]
    return _make_raw_scene(f"syn_dense_inter_{seed}", "dense_intersection", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_sudden_braking(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("straight_multilane", with_crosswalk=True, signal_state=TrafficLightState.YELLOW)
    v_init = float(rng.uniform(13.0, 15.5))
    specs = [
        AgentSimSpec("lead_braker", AgentType.VEHICLE, ["eb_lane_0"], s_init=62.0, v_init=v_init, v_target=v_init, brake_t_start=4.2, brake_t_end=7.0, brake_decel=-5.5),
        AgentSimSpec("ego", AgentType.VEHICLE, ["eb_lane_0"], s_init=40.0, v_init=v_init, v_target=v_init, is_focal=True, lead_agent_id="lead_braker"),
        AgentSimSpec("tail_1", AgentType.VEHICLE, ["eb_lane_0"], s_init=18.0, v_init=v_init, v_target=v_init, lead_agent_id="ego"),
        AgentSimSpec("adj_1", AgentType.VEHICLE, ["eb_lane_1"], s_init=35.0, v_init=14.0, v_target=14.0),
    ]
    return _make_raw_scene(f"syn_sudden_brake_{seed}", "sudden_braking", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_pedestrian_crossing(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("straight_multilane", with_crosswalk=True, signal_state=TrafficLightState.GREEN)
    cw_xy = np.array([15.0, -1.75], dtype=np.float32)
    ped_speed = float(rng.uniform(1.25, 1.65))
    specs = [
        AgentSimSpec("ped_cross_1", AgentType.PEDESTRIAN, ["cw_mid_lane"], s_init=0.2, v_init=ped_speed, v_target=ped_speed),
        AgentSimSpec("ped_cross_2", AgentType.PEDESTRIAN, ["cw_mid_lane"], s_init=1.5, v_init=ped_speed * 0.9, v_target=ped_speed * 0.9),
        AgentSimSpec(
            "ego",
            AgentType.VEHICLE,
            ["eb_lane_0"],
            s_init=52.0,
            v_init=12.0,
            v_target=12.0,
            is_focal=True,
            conflict_point_xy=cw_xy,
            conflict_yield_to_id="ped_cross_1",
            conflict_stop_s=129.0,  # Stop just before x=15 (s=135)
            conflict_clear_radius_m=9.0,
        ),
        AgentSimSpec("follower", AgentType.VEHICLE, ["eb_lane_0"], s_init=30.0, v_init=11.5, v_target=11.5, lead_agent_id="ego"),
    ]
    return _make_raw_scene(f"syn_ped_cross_{seed}", "pedestrian_crossing", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_merging_traffic(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    rng = np.random.default_rng(seed)
    net = build_layout("merging_lane")
    v_ramp = float(rng.uniform(13.0, 16.0))
    specs = [
        AgentSimSpec("ego", AgentType.VEHICLE, ["ramp_approach", "ramp_merge", "main_outer_post"], s_init=18.0, v_init=v_ramp, v_target=19.0, is_focal=True),
        AgentSimSpec("main_outer_lead", AgentType.VEHICLE, ["main_outer_pre", "main_outer_post"], s_init=65.0, v_init=19.0, v_target=19.0),
        AgentSimSpec("main_outer_lag", AgentType.HEAVY_VEHICLE, ["main_outer_pre", "main_outer_post"], s_init=10.0, v_init=17.5, v_target=18.0),
        AgentSimSpec("main_inner_1", AgentType.VEHICLE, ["main_inner"], s_init=38.0, v_init=21.0, v_target=21.0),
    ]
    return _make_raw_scene(f"syn_merge_{seed}", "merging_traffic", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


# --- 5 Extensible Scenarios ---


def gen_unprotected_left_turn(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    net = build_layout("four_way_intersection", signalized=False)
    conflict_pt = np.array([0.0, 1.75], dtype=np.float32)
    specs = [
        AgentSimSpec("oncoming_1", AgentType.VEHICLE, ["E_in", "conn_E_to_W", "W_out"], s_init=32.0, v_init=12.5, v_target=12.5),
        AgentSimSpec(
            "ego",
            AgentType.VEHICLE,
            ["W_in", "conn_W_to_N", "N_out"],
            s_init=34.0,
            v_init=9.0,
            v_target=9.5,
            is_focal=True,
            conflict_point_xy=conflict_pt,
            conflict_yield_to_id="oncoming_1",
            conflict_stop_s=94.0,
            conflict_clear_radius_m=24.0,
        ),
        AgentSimSpec("rear_ego", AgentType.VEHICLE, ["W_in", "conn_W_to_E", "E_out"], s_init=12.0, v_init=9.0, v_target=10.0, lead_agent_id="ego"),
    ]
    return _make_raw_scene(f"syn_unprot_left_{seed}", "unprotected_left_turn", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_vehicle_cut_in(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    net = build_layout("straight_multilane", num_lanes_per_dir=2, with_crosswalk=False)
    specs = [
        AgentSimSpec(
            "cut_in_car",
            AgentType.VEHICLE,
            ["eb_lane_1"],
            s_init=46.0,
            v_init=16.5,
            v_target=14.0,
            lateral_offset_init=0.0,
            lateral_offset_target=3.5,
            lane_change_t_start=4.2,
            lane_change_t_end=6.4,
        ),
        AgentSimSpec("ego", AgentType.VEHICLE, ["eb_lane_0"], s_init=30.0, v_init=15.0, v_target=15.0, is_focal=True, lead_agent_id="cut_in_car"),
        AgentSimSpec("outer_slow", AgentType.HEAVY_VEHICLE, ["eb_lane_1"], s_init=95.0, v_init=10.0, v_target=10.0),
    ]
    return _make_raw_scene(f"syn_cut_in_{seed}", "vehicle_cut_in", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_pedestrian_emergence(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    net = build_layout("straight_multilane", with_crosswalk=True, signal_state=TrafficLightState.GREEN)
    cw_xy = np.array([15.0, -1.75], dtype=np.float32)
    specs = [
        AgentSimSpec("occluding_truck", AgentType.HEAVY_VEHICLE, ["eb_lane_1"], s_init=120.0, v_init=0.0, v_target=0.0),
        AgentSimSpec("emergent_ped", AgentType.PEDESTRIAN, ["cw_mid_lane"], s_init=1.0, v_init=1.6, v_target=1.7, active_t_start=25),
        AgentSimSpec(
            "ego",
            AgentType.VEHICLE,
            ["eb_lane_0"],
            s_init=48.0,
            v_init=12.5,
            v_target=12.5,
            is_focal=True,
            conflict_point_xy=cw_xy,
            conflict_yield_to_id="emergent_ped",
            conflict_stop_s=129.0,
            conflict_clear_radius_m=8.0,
        ),
    ]
    return _make_raw_scene(f"syn_ped_emerge_{seed}", "pedestrian_emergence", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_emergency_braking(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    net = build_layout("straight_multilane", with_crosswalk=False)
    specs = [
        AgentSimSpec("lead_hazard", AgentType.VEHICLE, ["eb_lane_0"], s_init=64.0, v_init=18.0, v_target=18.0, brake_t_start=4.8, brake_t_end=7.8, brake_decel=-7.2),
        AgentSimSpec("ego", AgentType.VEHICLE, ["eb_lane_0"], s_init=40.0, v_init=18.0, v_target=18.0, is_focal=True, lead_agent_id="lead_hazard"),
        AgentSimSpec("tail_1", AgentType.VEHICLE, ["eb_lane_0"], s_init=18.0, v_init=18.0, v_target=18.0, lead_agent_id="ego"),
        AgentSimSpec("adj_cyc", AgentType.CYCLIST, ["eb_lane_1"], s_init=50.0, v_init=6.0, v_target=6.0),
    ]
    return _make_raw_scene(f"syn_emerg_brake_{seed}", "emergency_braking", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


def gen_multi_agent_conflict(seed: int = 42, dt: float = 0.1, t_obs: int = 50, t_pred: int = 60, obs_noise_std_m: float = 0.04) -> RawScene:
    net = build_layout("roundabout")
    ring_path_s = [
        "S_in",
        "S_entry_conn",
        "ring_S_entry_j_to_E_exit_j",
        "ring_E_exit_j_to_E_entry_j",
        "ring_E_entry_j_to_N_exit_j",
        "N_exit_conn",
        "N_out",
    ]
    ring_circ_w = [
        "W_in",
        "W_entry_conn",
        "ring_W_entry_j_to_S_exit_j",
        "ring_S_exit_j_to_S_entry_j",
        "ring_S_entry_j_to_E_exit_j",
        "E_exit_conn",
        "E_out",
    ]
    conflict_pt = np.array([4.0, -19.5], dtype=np.float32)
    specs = [
        AgentSimSpec("circulating_w", AgentType.VEHICLE, ring_circ_w, s_init=58.0, v_init=9.0, v_target=9.0),
        AgentSimSpec(
            "ego",
            AgentType.VEHICLE,
            ring_path_s,
            s_init=32.0,
            v_init=9.0,
            v_target=9.0,
            is_focal=True,
            conflict_point_xy=conflict_pt,
            conflict_yield_to_id="circulating_w",
            conflict_stop_s=84.0,
            conflict_clear_radius_m=18.0,
        ),
        AgentSimSpec("e_approach", AgentType.VEHICLE, ["E_in", "E_entry_conn", "ring_E_entry_j_to_N_exit_j", "N_exit_conn", "N_out"], s_init=36.0, v_init=8.5, v_target=8.5),
        AgentSimSpec("n_exit", AgentType.CYCLIST, ["N_in", "N_entry_conn", "ring_N_entry_j_to_W_exit_j", "W_exit_conn", "W_out"], s_init=45.0, v_init=5.5, v_target=5.5),
    ]
    return _make_raw_scene(f"syn_conflict_{seed}", "multi_agent_conflict", net.layout_name, net, specs, seed, dt, t_obs, t_pred, obs_noise_std_m)


SCENARIO_GENERATORS: dict[str, Callable[..., RawScene]] = {
    "straight_driving": gen_straight_driving,
    "left_turn": gen_left_turn,
    "right_turn": gen_right_turn,
    "lane_change": gen_lane_change,
    "dense_intersection": gen_dense_intersection,
    "sudden_braking": gen_sudden_braking,
    "pedestrian_crossing": gen_pedestrian_crossing,
    "merging_traffic": gen_merging_traffic,
    "unprotected_left_turn": gen_unprotected_left_turn,
    "vehicle_cut_in": gen_vehicle_cut_in,
    "pedestrian_emergence": gen_pedestrian_emergence,
    "emergency_braking": gen_emergency_braking,
    "multi_agent_conflict": gen_multi_agent_conflict,
}


def generate_scenario(name: str, seed: int = 42, **kwargs: Any) -> RawScene:
    """Generate a labeled SYNTHETIC RawScene for any registered scenario."""
    key = name.strip().lower()
    if key not in SCENARIO_GENERATORS:
        available = ", ".join(sorted(SCENARIO_GENERATORS.keys()))
        raise KeyError(f"Unknown scenario {name!r}. Available: [{available}]")
    return SCENARIO_GENERATORS[key](seed=seed, **kwargs)
