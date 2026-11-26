"""SE(2) coordinate transforms, angle utilities, and polyline resampling."""

from __future__ import annotations

import numpy as np


def wrap_angle(angles: np.ndarray | float) -> np.ndarray | float:
    """Wrap angles in radians to the principal interval [-pi, pi)."""
    return (np.asarray(angles) + np.pi) % (2.0 * np.pi) - np.pi


def world_to_focal_points(
    points: np.ndarray,
    origin_xy: np.ndarray,
    origin_yaw: float,
) -> np.ndarray:
    """Transform 2D world coordinates [..., 2] into the focal-agent SE(2) frame."""
    pts = np.asarray(points, dtype=np.float32)
    origin = np.asarray(origin_xy, dtype=np.float32)
    shifted = pts - origin
    cos_y = np.float32(np.cos(-origin_yaw))
    sin_y = np.float32(np.sin(-origin_yaw))
    x_local = shifted[..., 0] * cos_y - shifted[..., 1] * sin_y
    y_local = shifted[..., 0] * sin_y + shifted[..., 1] * cos_y
    return np.stack([x_local, y_local], axis=-1).astype(np.float32)


def focal_to_world_points(
    points: np.ndarray,
    origin_xy: np.ndarray,
    origin_yaw: float,
) -> np.ndarray:
    """Transform focal-frame 2D coordinates [..., 2] back into world coordinates."""
    pts = np.asarray(points, dtype=np.float32)
    origin = np.asarray(origin_xy, dtype=np.float32)
    cos_y = np.float32(np.cos(origin_yaw))
    sin_y = np.float32(np.sin(origin_yaw))
    x_world = pts[..., 0] * cos_y - pts[..., 1] * sin_y + origin[0]
    y_world = pts[..., 0] * sin_y + pts[..., 1] * cos_y + origin[1]
    return np.stack([x_world, y_world], axis=-1).astype(np.float32)


def world_to_focal_vectors(vectors: np.ndarray, origin_yaw: float) -> np.ndarray:
    """Rotate 2D velocity/tangent vectors [..., 2] into the focal-agent frame."""
    vecs = np.asarray(vectors, dtype=np.float32)
    cos_y = np.float32(np.cos(-origin_yaw))
    sin_y = np.float32(np.sin(-origin_yaw))
    vx = vecs[..., 0] * cos_y - vecs[..., 1] * sin_y
    vy = vecs[..., 0] * sin_y + vecs[..., 1] * cos_y
    return np.stack([vx, vy], axis=-1).astype(np.float32)


def world_to_focal_headings(headings: np.ndarray | float, origin_yaw: float) -> np.ndarray | float:
    """Convert world heading angle(s) into focal-agent relative heading(s) in [-pi, pi)."""
    return wrap_angle(np.asarray(headings, dtype=np.float32) - np.float32(origin_yaw))


def resample_polyline(points: np.ndarray, num_points: int) -> np.ndarray:
    """Uniformly resample a 2D polyline [N, 2] by arc length to [num_points, 2]."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected polyline of shape [N, 2], got {pts.shape}")
    if len(pts) == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    if len(pts) == 1:
        return np.repeat(pts, num_points, axis=0)

    deltas = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_len = float(cum_dist[-1])
    if total_len < 1e-6:
        return np.repeat(pts[:1], num_points, axis=0)

    target_dist = np.linspace(0.0, total_len, num_points, dtype=np.float32)
    x_interp = np.interp(target_dist, cum_dist, pts[:, 0])
    y_interp = np.interp(target_dist, cum_dist, pts[:, 1])
    return np.stack([x_interp, y_interp], axis=-1).astype(np.float32)


def min_distance_point_to_polyline(point: np.ndarray, polyline: np.ndarray) -> float:
    """Compute exact minimum Euclidean distance from a 2D point to a polyline."""
    pt = np.asarray(point, dtype=np.float32)
    poly = np.asarray(polyline, dtype=np.float32)
    if len(poly) == 0:
        return float("inf")
    if len(poly) == 1:
        return float(np.linalg.norm(pt - poly[0]))

    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ap = pt[None, :] - a
    ab_len_sq = np.sum(ab * ab, axis=1)
    safe_denom = np.where(ab_len_sq > 1e-12, ab_len_sq, 1.0)
    t = np.clip(np.sum(ap * ab, axis=1) / safe_denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    dists = np.linalg.norm(pt[None, :] - proj, axis=1)
    return float(np.min(dists))
