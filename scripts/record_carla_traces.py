"""Standalone CARLA 0.9.15 10 Hz scenario recorder (stdlib + numpy + lazy carla only).

Designed to run inside the isolated CARLA Python 3.10 environment
(``D:\\CARLA_0.9.15\\.venv_carla310``) without importing ``mobi05`` modules that
transitively require PyTorch or PyYAML.

Outputs schema-v1.0.0 ``CarlaTrace`` JSON files atomically to
``data/raw/carla_traces/``.
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import random
import signal
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CARLA_TRACE_SCHEMA_VERSION = "1.0.0"
DEFAULT_CARLA_EXE = r"D:\CARLA_0.9.15\WindowsNoEditor\CarlaUE4.exe"
SUPPORTED_TOWNS: tuple[str, ...] = ("Town01", "Town03", "Town05")
MAX_SCENARIOS_LIMIT = 20


@dataclass
class StandaloneRecorderConfig:
    """Configuration for standalone CARLA 0.9.15 synchronous 10 Hz recording."""

    host: str = "127.0.0.1"
    port: int = 2000
    startup_timeout_sec: float = 90.0
    api_timeout_sec: float = 45.0
    record_timeout_sec: float = 120.0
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
    carla_exe: str = DEFAULT_CARLA_EXE
    extra_config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.api_timeout_sec < 45.0:
            raise ValueError(f"api_timeout_sec must be >= 45.0s for CARLA map loading, got {self.api_timeout_sec}")
        if self.startup_timeout_sec <= 0 or self.record_timeout_sec <= 0:
            raise ValueError("startup_timeout_sec and record_timeout_sec must be > 0")
        if self.dt <= 0 or abs(self.dt - 0.1) > 1e-6:
            raise ValueError(f"CARLA recording requires 10 Hz (dt=0.1), got dt={self.dt}")
        if self.t_obs != 50 or self.t_pred != 60:
            raise ValueError(f"Expected t_obs=50 and t_pred=60, got {self.t_obs}/{self.t_pred}")


def is_port_open(host: str = "127.0.0.1", port: int = 2000) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


class CarlaServerProcess:
    """Exact-PID lifecycle manager for a CARLA server started by this script."""

    def __init__(
        self,
        exe_path: str = DEFAULT_CARLA_EXE,
        host: str = "127.0.0.1",
        port: int = 2000,
        startup_timeout_sec: float = 90.0,
        launch_if_stopped: bool = True,
    ) -> None:
        self.exe_path = exe_path
        self.host = host
        self.port = port
        self.startup_timeout_sec = startup_timeout_sec
        self.launch_if_stopped = launch_if_stopped
        self.proc: subprocess.Popen[bytes] | None = None
        self.started_by_us = False

    def __enter__(self) -> CarlaServerProcess:
        if is_port_open(self.host, self.port):
            return self
        if not self.launch_if_stopped:
            raise ConnectionError(f"CARLA server not listening on {self.host}:{self.port} and launch_if_stopped=False")
        if not Path(self.exe_path).exists():
            raise FileNotFoundError(f"CARLA executable not found: {self.exe_path}")

        args = [
            self.exe_path,
            "-nullrhi",
            "-nosound",
            f"-carla-rpc-port={self.port}",
            "-log",
        ]
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self.proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self.started_by_us = True

        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"CarlaUE4 (PID={self.proc.pid}) exited early with code {self.proc.returncode}")
            if is_port_open(self.host, self.port):
                return self
            time.sleep(2.0)

        self.close()
        raise TimeoutError(f"Timed out after {self.startup_timeout_sec}s waiting for CARLA on {self.host}:{self.port}")

    def close(self) -> None:
        if not self.started_by_us or self.proc is None:
            return
        if self.proc.poll() is None:
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
            try:
                if ctrl_break is not None:
                    self.proc.send_signal(ctrl_break)
                else:
                    self.proc.terminate()
                self.proc.wait(timeout=10)
            except (subprocess.TimeoutExpired, OSError):
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    self.proc.kill()
                self.proc.wait(timeout=5)
        self.started_by_us = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _wp_xy(wp: Any) -> tuple[float, float]:
    loc = wp.transform.location
    return float(loc.x), -float(loc.y)


def _wp_lane_key(wp: Any) -> str:
    return f"r{wp.road_id}_l{wp.lane_id}_s{getattr(wp, 'section_id', 0)}"


def _compute_boundaries(centerline: np.ndarray, lane_width: float) -> tuple[np.ndarray, np.ndarray]:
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


def extract_carla_map_lanes(carla_map: Any, step_m: float = 2.0, max_points_per_segment: int = 100) -> list[dict[str, Any]]:
    """Extract schema-v1.0.0 lane dicts from a CARLA ``carla.Map``."""
    topology = carla_map.get_topology()
    lanes: dict[str, dict[str, Any]] = {}
    segment_by_start_key: dict[str, str] = {}
    raw_edges: list[tuple[str, Any, Any]] = []

    for idx, (wp_start, wp_end) in enumerate(topology):
        lane_id = f"{_wp_lane_key(wp_start)}_{idx}"
        pts: list[tuple[float, float]] = [_wp_xy(wp_start)]
        curr = wp_start
        end_xy = _wp_xy(wp_end)

        for _ in range(max_points_per_segment):
            if math.hypot(pts[-1][0] - end_xy[0], pts[-1][1] - end_xy[1]) <= step_m * 0.75:
                break
            nxt_list = curr.next(step_m)
            if not nxt_list:
                break
            curr = nxt_list[0]
            xy = _wp_xy(curr)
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

        lanes[lane_id] = {
            "lane_id": lane_id,
            "centerline": cl.tolist(),
            "left_boundary": left_b.tolist(),
            "right_boundary": right_b.tolist(),
            "is_intersection": bool(getattr(wp_start, "is_junction", False)),
            "speed_limit_mps": float(getattr(wp_start, "speed_limit", 13.89)),
            "predecessors": [],
            "successors": [],
            "left_neighbor_id": _wp_lane_key(left_wp) if left_wp is not None else None,
            "right_neighbor_id": _wp_lane_key(right_wp) if right_wp is not None else None,
        }
        segment_by_start_key.setdefault(_wp_lane_key(wp_start), lane_id)
        raw_edges.append((lane_id, wp_start, wp_end))

    for lane_id, _, wp_end in raw_edges:
        succ_id = segment_by_start_key.get(_wp_lane_key(wp_end))
        if succ_id and succ_id != lane_id:
            if succ_id not in lanes[lane_id]["successors"]:
                lanes[lane_id]["successors"].append(succ_id)
            if lane_id not in lanes[succ_id]["predecessors"]:
                lanes[succ_id]["predecessors"].append(lane_id)

    return list(lanes.values())


# ---------------------------------------------------------------------------
# Hard-link support detection (for atomic no-overwrite publication)
# ---------------------------------------------------------------------------

#: errno codes that definitively indicate a filesystem does not support hard links.
#: PermissionError (EACCES) and generic I/O errors are intentionally excluded —
#: they must propagate without triggering the O_CREAT|O_EXCL fallback.
_HARDLINK_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    e
    for e in [
        getattr(errno, "ENOTSUP", None),    # POSIX: operation not supported
        getattr(errno, "EOPNOTSUPP", None), # older POSIX alias
        errno.EXDEV,                         # cross-device link (guard: same-dir should never hit)
    ]
    if e is not None
)

#: Windows winerror codes from CreateHardLink that mean this process cannot use hard links
#: at this location.  Write access to the directory was already verified (unique_tmp was
#: successfully written) before os.link() is called, so these codes are specifically about
#: hard-link creation being unavailable — not about the directory being unwritable.
#:
#:   ERROR_INVALID_FUNCTION (1)  — FAT32: hard links not supported by filesystem
#:   ERROR_NOT_SUPPORTED   (50) — exFAT / some ReFS: hard links not supported
#:   ERROR_ACCESS_DENIED   (5)  — Windows restricts CreateHardLink in certain locations
#:                                 (e.g. temp dirs under UAC policy, volume ACLs).
#:                                 Distinct from a directory-level write-permission denial,
#:                                 which would have failed at unique_tmp.open() first.
_HARDLINK_UNSUPPORTED_WINERRORS: frozenset[int] = frozenset([1, 5, 50])


def _is_hardlink_unsupported(exc: OSError) -> bool:
    """Return True only when *exc* indicates the filesystem cannot create hard links.

    PermissionError and arbitrary I/O errors return False so they propagate unchanged.
    """
    if exc.errno in _HARDLINK_UNSUPPORTED_ERRNOS:
        return True
    win_err = getattr(exc, "winerror", None)
    return win_err is not None and win_err in _HARDLINK_UNSUPPORTED_WINERRORS


def _publish_no_overwrite(tmp_path: Path, target: Path) -> None:
    """Atomically publish *tmp_path* as *target* without overwriting.

    Primary path (NTFS / ext4 / APFS):
        ``os.link(tmp, target)`` is a single kernel call.  If *target* exists, the
        kernel returns ``FileExistsError`` atomically — no TOCTOU window.  On success
        both names reference the same inode; we then unlink the private tmp name.
        *target* is **never** deleted by this function.

    Fallback path (FAT32 / exFAT / network filesystems without hard-link support):
        ``O_CREAT | O_EXCL`` atomically claims *target* (empty placeholder).  We own
        the placeholder because we created it; ``os.replace`` fills it atomically.
        Only the placeholder **we just created** is removed if ``os.replace`` fails.

    Raises:
        FileExistsError: *target* already exists; it is never touched.
        PermissionError / OSError: propagated unchanged; no fallback attempted.
    """
    try:
        os.link(str(tmp_path), str(target))
        # Success: target is now visible with complete data.  Remove our private name.
        tmp_path.unlink(missing_ok=True)
        return
    except FileExistsError:
        raise  # target existed before we tried; we never touched it
    except OSError as exc:
        if not _is_hardlink_unsupported(exc):
            raise  # PermissionError or unexpected I/O error — propagate, do not fall back

    # --- Fallback: O_CREAT | O_EXCL + os.replace ----------------------------
    # Only reached when os.link raised a filesystem-capability OSError (not
    # PermissionError, not FileExistsError).
    try:
        fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        raise  # another writer published target between our link attempt and here

    # We exclusively own the empty placeholder (O_CREAT|O_EXCL guarantees it).
    # Fill it atomically; on failure, remove only our placeholder.
    try:
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            target.unlink(missing_ok=True)  # safe: we own this empty placeholder
        except OSError:
            pass
        raise


def validate_trace_dict(payload: dict[str, Any]) -> None:
    """Validate schema v1.0.0 CARLA trace dict before saving."""
    t_total = int(payload["t_obs"]) + int(payload["t_pred"])
    ts = np.asarray(payload["timestamps"], dtype=np.float64)
    if len(ts) != t_total or not np.isfinite(ts).all() or (t_total > 1 and np.any(np.diff(ts) <= 0)):
        raise ValueError("Invalid or non-increasing timestamps in CARLA trace.")
    if not payload.get("actors"):
        raise ValueError("CARLA trace must contain at least one actor.")
    actor_ids = [a["actor_id"] for a in payload["actors"]]
    if payload["focal_actor_id"] not in actor_ids:
        raise ValueError("focal_actor_id not found in actors.")
    for a in payload["actors"]:
        vm = np.asarray(a["valid_mask"], dtype=bool)
        pos = np.asarray(a["positions"], dtype=np.float32)
        vel = np.asarray(a["velocities"], dtype=np.float32)
        hdg = np.asarray(a["headings"], dtype=np.float32)
        if pos.shape != (t_total, 2) or vel.shape != (t_total, 2) or len(hdg) != t_total or len(vm) != t_total:
            raise ValueError(f"Actor {a['actor_id']} has invalid sequence length (expected {t_total}).")
        if vm.any() and not (np.isfinite(pos[vm]).all() and np.isfinite(vel[vm]).all() and np.isfinite(hdg[vm]).all()):
            raise ValueError(f"Actor {a['actor_id']} has non-finite values on valid frames.")
        if a.get("yaw_rate") is not None:
            if len(a["yaw_rate"]) != t_total:
                raise ValueError(f"Actor {a['actor_id']} yaw_rate length != {t_total}")
            for yr in a["yaw_rate"]:
                if yr is not None and not np.isfinite(float(yr)):
                    raise ValueError(f"Actor {a['actor_id']} has non-finite yaw_rate.")


def save_trace_atomic(payload: dict[str, Any], out_path: str | Path) -> Path:
    """Validate and atomically publish a CarlaTrace JSON file without overwriting.

    1. Serialises the validated payload to a unique private ``.tmp`` file in the
       same directory (guaranteeing same-volume for hard-link eligibility).
    2. Writes, flushes, and closes the file completely before publication.
    3. Publishes via ``_publish_no_overwrite``:
       - Primary (NTFS / POSIX): ``os.link(tmp, target)`` — atomic, no-overwrite.
       - Fallback (FAT32 / exFAT): ``O_CREAT|O_EXCL`` + ``os.replace``.
    4. On success: the private ``.tmp`` is consumed or unlinked; *target* is complete.
    5. On any failure: only the private ``.tmp`` is cleaned up.  *target* is never
       deleted, even if it was created as an empty placeholder in the fallback path
       (we own that placeholder exclusively via ``O_CREAT|O_EXCL``).

    Raises:
        FileExistsError: *target* already exists; it is never modified or deleted.
        PermissionError / OSError: propagated unchanged from the underlying syscall.
    """
    validate_trace_dict(payload)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    unique_tmp = target.parent / f".{target.stem}_{uuid.uuid4().hex}{target.suffix}.tmp"
    try:
        # Write, flush and close before any publish attempt.
        json_text = json.dumps(payload, indent=2)
        with unique_tmp.open("w", encoding="utf-8") as fh:
            fh.write(json_text)
            fh.flush()
        try:
            _publish_no_overwrite(unique_tmp, target)
        except FileExistsError:
            raise FileExistsError(
                f"CARLA trace already exists and will not be overwritten: {target}\n"
                f"Delete or rename the existing file, or choose a different --seed."
            ) from None
    except Exception:
        # Clean up only our private .tmp; never touch target.
        try:
            unique_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _import_carla() -> Any:
    try:
        import carla  # type: ignore[import-not-found]
        return carla
    except ImportError as exc:
        raise ImportError(
            "The 'carla' Python package is not installed. "
            "Run with D:\\CARLA_0.9.15\\.venv_carla310\\Scripts\\python.exe."
        ) from exc


def record_single_scenario(
    cfg: StandaloneRecorderConfig,
    scenario_id: str | None = None,
    carla_mod: Any | None = None,
) -> Path:
    """Connect to CARLA, record 110 ticks at 10 Hz, clean up actors/TM/settings, save trace."""
    cfg.validate()
    carla = carla_mod if carla_mod is not None else _import_carla()
    rng = random.Random(cfg.seed)
    scen_id = scenario_id or f"{cfg.town_name.lower()}_{cfg.scenario_type}_s{cfg.seed}"

    client = carla.Client(cfg.host, cfg.port)
    client.set_timeout(cfg.api_timeout_sec)
    world = client.load_world(cfg.town_name)
    original_settings = world.get_settings()

    spawned_vehicles: list[Any] = []
    spawned_walkers: list[Any] = []
    walker_controllers: list[Any] = []
    tm: Any | None = None

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.dt
        settings.no_rendering_mode = cfg.no_rendering_mode
        world.apply_settings(settings)

        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(cfg.seed)

        bp_lib = world.get_blueprint_library()
        spawn_points = list(world.get_map().get_spawn_points())
        rng.shuffle(spawn_points)

        veh_bps = list(bp_lib.filter("vehicle.*"))
        for sp in spawn_points[: cfg.num_vehicles]:
            actor = world.try_spawn_actor(rng.choice(veh_bps), sp)
            if actor is not None:
                actor.set_autopilot(True, tm.get_port())
                spawned_vehicles.append(actor)

        if not spawned_vehicles:
            raise RuntimeError(f"Failed to spawn any vehicles in {cfg.town_name}.")

        walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
        ctrl_bp = bp_lib.find("controller.ai.walker") if cfg.num_pedestrians > 0 and walker_bps else None
        for _ in range(cfg.num_pedestrians):
            loc = world.get_random_location_from_navigation()
            if loc is None or not walker_bps:
                continue
            w_actor = world.try_spawn_actor(rng.choice(walker_bps), carla.Transform(loc))
            if w_actor is not None:
                spawned_walkers.append(w_actor)
                if ctrl_bp is not None:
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

        t_total = cfg.t_obs + cfg.t_pred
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
        t_rec_start = time.monotonic()
        for step in range(t_total):
            if (time.monotonic() - t_rec_start) > cfg.record_timeout_sec:
                raise TimeoutError(
                    f"Recording exceeded record_timeout_sec={cfg.record_timeout_sec}s at step {step}/{t_total}"
                )
            world.tick()
            timestamps.append(round(step * cfg.dt, 4))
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
                buffers[aid]["positions"].append([float(tf.location.x), -float(tf.location.y)])
                buffers[aid]["velocities"].append([float(vel.x), -float(vel.y)])
                buffers[aid]["headings"].append(-math.radians(float(tf.rotation.yaw)))
                buffers[aid]["yaw_rate"].append(-math.radians(float(ang_vel.z)) if ang_vel is not None else None)
                buffers[aid]["valid_mask"].append(True)

        focal_id = str(spawned_vehicles[0].id)
        payload = {
            "schema_version": CARLA_TRACE_SCHEMA_VERSION,
            "scenario_id": scen_id,
            "scenario_type": cfg.scenario_type,
            "town_name": cfg.town_name,
            "dt": cfg.dt,
            "sampling_hz": round(1.0 / cfg.dt, 2),
            "t_obs": cfg.t_obs,
            "t_pred": cfg.t_pred,
            "timestamps": timestamps,
            "focal_actor_id": focal_id,
            "seed": cfg.seed,
            "scenario_config": {
                "num_vehicles": cfg.num_vehicles,
                "num_pedestrians": cfg.num_pedestrians,
                "no_rendering_mode": cfg.no_rendering_mode,
                **cfg.extra_config,
            },
            "coordinate_system": "right_handed_xy_meters",
            "units": "meters",
            "actors": [
                {
                    "actor_id": aid,
                    "actor_type": buf["actor_type"],
                    "positions": buf["positions"],
                    "velocities": buf["velocities"],
                    "headings": buf["headings"],
                    "yaw_rate": buf["yaw_rate"],
                    "valid_mask": buf["valid_mask"],
                    "length": buf["length"],
                    "width": buf["width"],
                    "is_focal": (aid == focal_id),
                }
                for aid, buf in buffers.items()
            ],
            "lanes": extract_carla_map_lanes(world.get_map()),
        }
        return save_trace_atomic(payload, Path(cfg.out_dir) / f"trace_{scen_id}.json")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone CARLA 0.9.15 10 Hz scenario recorder.")
    parser.add_argument("--town", default="Town01", choices=list(SUPPORTED_TOWNS))
    parser.add_argument("--scenario-type", default="mixed_traffic")
    parser.add_argument("--num-scenarios", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-vehicles", type=int, default=10)
    parser.add_argument("--num-pedestrians", type=int, default=6)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--startup-timeout", type=float, default=90.0)
    parser.add_argument("--api-timeout", type=float, default=45.0)
    parser.add_argument("--record-timeout", type=float, default=120.0)
    parser.add_argument("--out-dir", default="data/raw/carla_traces")
    parser.add_argument("--carla-exe", default=DEFAULT_CARLA_EXE)
    parser.add_argument("--launch-server", action="store_true", help="Launch CARLA -nullrhi if port is closed.")
    args = parser.parse_args()

    if args.num_scenarios < 1 or args.num_scenarios > MAX_SCENARIOS_LIMIT:
        raise ValueError(f"--num-scenarios must be in [1, {MAX_SCENARIOS_LIMIT}], got {args.num_scenarios}")

    with CarlaServerProcess(
        exe_path=args.carla_exe,
        host=args.host,
        port=args.port,
        startup_timeout_sec=args.startup_timeout,
        launch_if_stopped=args.launch_server,
    ):
        for idx in range(args.num_scenarios):
            scen_seed = args.seed + idx
            cfg = StandaloneRecorderConfig(
                host=args.host,
                port=args.port,
                startup_timeout_sec=args.startup_timeout,
                api_timeout_sec=args.api_timeout,
                record_timeout_sec=args.record_timeout,
                town_name=args.town,
                scenario_type=args.scenario_type,
                num_vehicles=args.num_vehicles,
                num_pedestrians=args.num_pedestrians,
                seed=scen_seed,
                out_dir=args.out_dir,
                carla_exe=args.carla_exe,
            )
            out_file = record_single_scenario(cfg)
            print(f"[record_carla_traces] Saved {out_file}")


if __name__ == "__main__":
    main()
