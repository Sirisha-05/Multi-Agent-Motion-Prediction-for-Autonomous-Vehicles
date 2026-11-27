"""Modular live CARLA scenario recorder (lazy ``import carla``, no sensors).

Designed to connect to a running CARLA 0.9.14/0.9.15 server in synchronous
10 Hz mode (``no_rendering_mode=True`` for RTX 3050 4 GB VRAM safety), spawn
vehicles and AI pedestrians, record actor state + map topology, and save
atomic offline ``CarlaTrace`` JSON files to ``data/raw/carla_traces/``.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mobi05.adapters.carla_map import convert_carla_map_to_road_network
from mobi05.adapters.carla_trace import (
    CarlaTrace,
    CarlaTraceActor,
    CarlaTraceLane,
    save_carla_trace,
)

logger = logging.getLogger(__name__)

SUPPORTED_CARLA_TOWNS: tuple[str, ...] = ("Town01", "Town03", "Town05")


@dataclass
class CarlaRecorderConfig:
    """Configuration for live synchronous CARLA scenario recording."""

    host: str = "localhost"
    port: int = 2000
    timeout_sec: float = 45.0
    town_name: str = "Town01"
    scenario_type: str = "mixed_traffic"
    dt: float = 0.1
    t_obs: int = 50
    t_pred: int = 60
    num_vehicles: int = 10
    num_pedestrians: int = 6
    seed: int = 42
    no_rendering_mode: bool = True
    out_dir: str | Path = "data/raw/carla_traces"
    extra_config: dict[str, Any] = field(default_factory=dict)


class CarlaScenarioRecorder:
    """Synchronous 10 Hz CARLA recorder with lazy ``carla`` import and safe cleanup."""

    def __init__(self, config: CarlaRecorderConfig | None = None) -> None:
        self.cfg = config or CarlaRecorderConfig()
        if self.cfg.town_name not in SUPPORTED_CARLA_TOWNS:
            logger.warning(
                "Town %r not in primary validated towns %s; proceeding anyway.",
                self.cfg.town_name,
                SUPPORTED_CARLA_TOWNS,
            )

    @staticmethod
    def _import_carla() -> Any:
        try:
            import carla  # type: ignore[import-not-found]
            return carla
        except ImportError as exc:
            raise ImportError(
                "The 'carla' Python package is not installed. "
                "Install CARLA 0.9.15 client before running live recording."
            ) from exc

    def record_scenario(self, scenario_id: str | None = None) -> Path:
        """Connect to live CARLA server, record 110 ticks at 10 Hz, save trace atomically."""
        carla = self._import_carla()
        rng = random.Random(self.cfg.seed)
        scen_id = scenario_id or f"{self.cfg.town_name.lower()}_{self.cfg.scenario_type}_s{self.cfg.seed}"

        client = carla.Client(self.cfg.host, self.cfg.port)
        client.set_timeout(self.cfg.timeout_sec)
        world = client.load_world(self.cfg.town_name)
        original_settings = world.get_settings()

        spawned_vehicles: list[Any] = []
        spawned_walkers: list[Any] = []
        walker_controllers: list[Any] = []
        tm: Any | None = None

        try:
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.cfg.dt
            settings.no_rendering_mode = self.cfg.no_rendering_mode
            world.apply_settings(settings)

            tm = client.get_trafficmanager()
            tm.set_synchronous_mode(True)
            tm.set_random_device_seed(self.cfg.seed)

            bp_lib = world.get_blueprint_library()
            spawn_points = world.get_map().get_spawn_points()
            rng.shuffle(spawn_points)

            # Spawn vehicles (no RGB/LiDAR sensors)
            veh_bps = bp_lib.filter("vehicle.*")
            for sp in spawn_points[: self.cfg.num_vehicles]:
                bp = rng.choice(veh_bps)
                actor = world.try_spawn_actor(bp, sp)
                if actor is not None:
                    actor.set_autopilot(True, tm.get_port())
                    spawned_vehicles.append(actor)

            if not spawned_vehicles:
                raise RuntimeError(f"Failed to spawn any vehicles in {self.cfg.town_name}.")

            # Spawn pedestrians with AI controllers
            walker_bps = bp_lib.filter("walker.pedestrian.*")
            ctrl_bp = bp_lib.find("controller.ai.walker")
            for _ in range(self.cfg.num_pedestrians):
                loc = world.get_random_location_from_navigation()
                if loc is None:
                    continue
                wp = carla.Transform(loc)
                w_actor = world.try_spawn_actor(rng.choice(walker_bps), wp)
                if w_actor is not None:
                    spawned_walkers.append(w_actor)
                    ctrl = world.try_spawn_actor(ctrl_bp, carla.Transform(), attach_to=w_actor)
                    if ctrl is not None:
                        walker_controllers.append(ctrl)

            world.tick()
            for ctrl in walker_controllers:
                ctrl.start()
                dest = world.get_random_location_from_navigation()
                if dest is not None:
                    ctrl.go_to_location(dest)
                ctrl.set_max_speed(1.4)

            t_total = self.cfg.t_obs + self.cfg.t_pred
            tracked = [(v, "vehicle") for v in spawned_vehicles] + [(w, "pedestrian") for w in spawned_walkers]
            buffers: dict[str, dict[str, Any]] = {}
            for actor, atype in tracked:
                bb = actor.bounding_box
                buffers[str(actor.id)] = {
                    "actor_type": atype,
                    "positions": [],
                    "velocities": [],
                    "headings": [],
                    "yaw_rate": [],
                    "valid_mask": [],
                    "length": float(2.0 * bb.extent.x),
                    "width": float(2.0 * bb.extent.y),
                }

            timestamps: list[float] = []
            for step in range(t_total):
                world.tick()
                timestamps.append(round(step * self.cfg.dt, 4))
                for actor, _ in tracked:
                    aid = str(actor.id)
                    if not actor.is_alive:
                        buffers[aid]["positions"].append([0.0, 0.0])
                        buffers[aid]["velocities"].append([0.0, 0.0])
                        buffers[aid]["headings"].append(0.0)
                        buffers[aid]["yaw_rate"].append(None)
                        buffers[aid]["valid_mask"].append(False)
                        continue
                    tf = actor.get_transform()
                    vel = actor.get_velocity()
                    ang_vel = actor.get_angular_velocity() if hasattr(actor, "get_angular_velocity") else None
                    # Convert CARLA left-handed (x, y, yaw) -> right-handed (x, -y, -yaw)
                    buffers[aid]["positions"].append([float(tf.location.x), -float(tf.location.y)])
                    buffers[aid]["velocities"].append([float(vel.x), -float(vel.y)])
                    buffers[aid]["headings"].append(-math.radians(float(tf.rotation.yaw)))
                    buffers[aid]["yaw_rate"].append(
                        -math.radians(float(ang_vel.z)) if ang_vel is not None else None
                    )
                    buffers[aid]["valid_mask"].append(True)

            focal_id = str(spawned_vehicles[0].id)
            road_net = convert_carla_map_to_road_network(world.get_map(), town_name=self.cfg.town_name)
            trace_lanes = [
                CarlaTraceLane(
                    lane_id=ln.lane_id,
                    centerline=ln.centerline.tolist(),
                    left_boundary=ln.left_boundary.tolist() if ln.left_boundary is not None else None,
                    right_boundary=ln.right_boundary.tolist() if ln.right_boundary is not None else None,
                    is_intersection=ln.is_intersection,
                    speed_limit_mps=ln.speed_limit_mps,
                    predecessors=ln.predecessors,
                    successors=ln.successors,
                    left_neighbor_id=ln.left_neighbor_id,
                    right_neighbor_id=ln.right_neighbor_id,
                )
                for ln in road_net.lanes.values()
            ]
            trace_actors = [
                CarlaTraceActor(
                    actor_id=aid,
                    actor_type=buf["actor_type"],
                    positions=buf["positions"],
                    velocities=buf["velocities"],
                    headings=buf["headings"],
                    valid_mask=buf["valid_mask"],
                    length=buf["length"],
                    width=buf["width"],
                    is_focal=(aid == focal_id),
                    yaw_rate=buf["yaw_rate"],
                )
                for aid, buf in buffers.items()
            ]
            trace = CarlaTrace(
                scenario_id=scen_id,
                scenario_type=self.cfg.scenario_type,
                town_name=self.cfg.town_name,
                dt=self.cfg.dt,
                sampling_hz=round(1.0 / self.cfg.dt, 2),
                t_obs=self.cfg.t_obs,
                t_pred=self.cfg.t_pred,
                timestamps=timestamps,
                focal_actor_id=focal_id,
                seed=self.cfg.seed,
                scenario_config={
                    "num_vehicles": self.cfg.num_vehicles,
                    "num_pedestrians": self.cfg.num_pedestrians,
                    "no_rendering_mode": self.cfg.no_rendering_mode,
                    **self.cfg.extra_config,
                },
                actors=trace_actors,
                lanes=trace_lanes,
            )
            out_path = Path(self.cfg.out_dir) / f"trace_{scen_id}.json"
            return save_carla_trace(trace, out_path)
        finally:
            for ctrl in walker_controllers:
                try:
                    ctrl.stop()
                    ctrl.destroy()
                except Exception:
                    pass
            for actor in spawned_walkers + spawned_vehicles:
                try:
                    actor.destroy()
                except Exception:
                    pass
            if tm is not None:
                try:
                    tm.set_synchronous_mode(False)
                except Exception:
                    pass
            try:
                world.apply_settings(original_settings)
            except Exception:
                pass
