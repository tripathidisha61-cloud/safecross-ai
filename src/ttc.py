"""Trajectory smoothing, kinematics, and pedestrian-vehicle TTC / CPA math.

Implements surrogate safety measures from the traffic conflict technique:
- Time-to-Collision (TTC) using edge-to-edge clearance between object footprints.
- Closest Point of Approach (CPA): t* = -(p . v) / ||v||^2 and d_cpa = ||p + v*t*||.
- Time-window regression / Savitzky-Golay / moving-average velocity smoothing
  so behavior is invariant to camera frame rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class TrackState:
    """World-space state of one tracked object at a single timestamp."""

    frame_idx: int
    timestamp_s: float
    track_id: int
    cls_name: str
    pos_m: np.ndarray        # (X, Y) in meters
    vel_ms: np.ndarray       # (vx, vy) in m/s
    speed_ms: float
    heading_rad: float
    decel_ms2: float         # Positive value indicates braking/deceleration
    turning: bool
    heading_reversal: bool = False  # Abrupt pedestrian reversal proxy (>= ~100 deg over ~1 s)
    box_xyxy: tuple[float, float, float, float] | None = None
    foot_px: tuple[float, float] | None = None


def estimate_velocity(times: Sequence[float], xs: Sequence[float], ys: Sequence[float]) -> np.ndarray:
    """Least-squares linear regression slope (vx, vy) in m/s over a short time window."""
    t = np.asarray(times, dtype=np.float64)
    if t.size < 2 or float(t[-1] - t[0]) < 1e-6:
        return np.zeros(2, dtype=np.float64)
    t_rel = t - t[0]
    vx = float(np.polyfit(t_rel, np.asarray(xs, dtype=np.float64), 1)[0])
    vy = float(np.polyfit(t_rel, np.asarray(ys, dtype=np.float64), 1)[0])
    return np.array([vx, vy], dtype=np.float64)


def smooth_positions(
    xs: np.ndarray,
    ys: np.ndarray,
    method: str = "regression",
    window_len: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 2D trajectory positions to reduce bounding-box jitter."""
    n = len(xs)
    if n < 3 or window_len < 3:
        return xs.copy(), ys.copy()

    w = min(window_len, n)
    if w % 2 == 0:
        w -= 1
    if w < 3:
        return xs.copy(), ys.copy()

    if method == "savgol":
        try:
            from scipy.signal import savgol_filter  # type: ignore

            polyorder = min(2, w - 1)
            return savgol_filter(xs, w, polyorder), savgol_filter(ys, w, polyorder)
        except Exception:
            pass

    if method in ("moving_avg", "savgol"):
        kernel = np.ones(w, dtype=np.float64) / w
        pad = w // 2
        x_pad = np.pad(xs, pad, mode="edge")
        y_pad = np.pad(ys, pad, mode="edge")
        return np.convolve(x_pad, kernel, mode="valid"), np.convolve(y_pad, kernel, mode="valid")

    # For "regression", raw positions are kept slightly smoothed only lightly or untouched
    # because velocity itself is computed via window linear regression.
    return xs.copy(), ys.copy()


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    """Smallest unsigned angular difference in degrees between two headings."""
    diff = (a_rad - b_rad + math.pi) % (2.0 * math.pi) - math.pi
    return abs(math.degrees(diff))


def build_track_states(
    frame_indices: Sequence[int],
    timestamps_s: Sequence[float],
    track_id: int,
    cls_name: str,
    world_points_m: Sequence[Sequence[float]],
    velocity_window_s: float = 0.5,
    smoothing_method: str = "regression",
    stationary_speed_ms: float = 0.3,
    turning_heading_deg: float = 25.0,
    reversal_heading_deg: float = 100.0,
    reversal_min_speed_ms: float = 0.5,
    boxes_xyxy: Sequence[tuple[float, float, float, float]] | None = None,
    feet_px: Sequence[tuple[float, float]] | None = None,
) -> list[TrackState]:
    """Compute smoothed positions, velocities, deceleration, and turning flags for a track."""
    n = len(timestamps_s)
    if n == 0:
        return []

    t = np.asarray(timestamps_s, dtype=np.float64)
    pts = np.asarray(world_points_m, dtype=np.float64)
    dt_med = float(np.median(np.diff(t))) if n > 1 else 0.04
    window_len = max(3, int(round(velocity_window_s / max(dt_med, 1e-3))))
    xs, ys = smooth_positions(pts[:, 0], pts[:, 1], method=smoothing_method, window_len=window_len)

    vels = np.zeros((n, 2), dtype=np.float64)
    speeds = np.zeros(n, dtype=np.float64)
    headings = np.zeros(n, dtype=np.float64)

    for i in range(n):
        t_cur = t[i]
        # Window centered on past [t_cur - velocity_window_s, t_cur] for causal stability
        lo = i
        while lo > 0 and (t_cur - t[lo - 1]) <= velocity_window_s:
            lo -= 1
        hi = i + 1
        if hi - lo < 2 and i + 1 < n:
            hi = i + 2
        if hi - lo >= 2:
            v = estimate_velocity(t[lo:hi], xs[lo:hi], ys[lo:hi])
        else:
            v = np.zeros(2, dtype=np.float64)
        spd = float(np.linalg.norm(v))
        if spd < stationary_speed_ms:
            v = np.zeros(2, dtype=np.float64)
            spd = 0.0
        vels[i] = v
        speeds[i] = spd
        headings[i] = math.atan2(v[1], v[0]) if spd > 0 else (headings[i - 1] if i > 0 else 0.0)

    # Acceleration/deceleration, turning change, and abrupt heading-reversal proxy
    decels = np.zeros(n, dtype=np.float64)
    turn_flags = [False] * n
    reversal_flags = [False] * n
    for i in range(n):
        # Deceleration over ~0.4 s
        j = i
        while j > 0 and (t[i] - t[j]) < 0.4:
            j -= 1
        if j < i and (t[i] - t[j]) > 1e-3:
            accel = (speeds[i] - speeds[j]) / (t[i] - t[j])
            decels[i] = max(0.0, -accel)

        # Heading change over ~2.0 s (turning vehicles)
        k = i
        while k > 0 and (t[i] - t[k]) < 2.0:
            k -= 1
        if k < i and speeds[i] >= 1.0 and speeds[k] >= 1.0:
            turn_flags[i] = _angle_diff_deg(headings[i], headings[k]) >= turning_heading_deg

        # Abrupt heading reversal over ~1.0 s (pedestrian evasive-action proxy)
        r = i
        while r > 0 and (t[i] - t[r]) < 1.0:
            r -= 1
        if r < i and speeds[i] >= reversal_min_speed_ms and speeds[r] >= reversal_min_speed_ms:
            reversal_flags[i] = _angle_diff_deg(headings[i], headings[r]) >= reversal_heading_deg

    states: list[TrackState] = []
    for i in range(n):
        states.append(
            TrackState(
                frame_idx=int(frame_indices[i]),
                timestamp_s=float(t[i]),
                track_id=int(track_id),
                cls_name=cls_name,
                pos_m=np.array([xs[i], ys[i]], dtype=np.float64),
                vel_ms=vels[i],
                speed_ms=float(speeds[i]),
                heading_rad=float(headings[i]),
                decel_ms2=float(decels[i]),
                turning=turn_flags[i],
                heading_reversal=reversal_flags[i],
                box_xyxy=boxes_xyxy[i] if boxes_xyxy is not None else None,
                foot_px=feet_px[i] if feet_px is not None else None,
            )
        )
    return states


def pair_metrics(
    p_ped: np.ndarray | Sequence[float],
    v_ped: np.ndarray | Sequence[float],
    p_veh: np.ndarray | Sequence[float],
    v_veh: np.ndarray | Sequence[float],
    veh_radius: float = 1.0,
    ped_radius: float = 0.4,
    min_closing_speed: float = 0.1,
) -> dict[str, float]:
    """Compute TTC, DRAC, closing speed, distance, and Closest Point of Approach (CPA).

    Parameters
    ----------
    p_ped, p_veh : (X, Y) positions in meters.
    v_ped, v_veh : (vx, vy) velocities in m/s.
    veh_radius, ped_radius : effective radii in meters for edge-to-edge gap.
    min_closing_speed : ignore tiny closing speeds below this (m/s).

    Notes
    -----
    - ``ttc``: edge-to-edge clearance divided by closing speed (seconds).
    - ``drac``: Deceleration Rate to Avoid Collision = ``closing^2 / (2 * gap)``
      (m/s^2); values above ~3.35 m/s^2 are often cited in literature as hard braking.
    """
    p = np.asarray(p_ped, dtype=np.float64) - np.asarray(p_veh, dtype=np.float64)
    v = np.asarray(v_ped, dtype=np.float64) - np.asarray(v_veh, dtype=np.float64)
    dist = float(np.linalg.norm(p))
    v2 = float(np.dot(v, v))

    if v2 < 1e-4:
        return {
            "dist": dist,
            "closing": 0.0,
            "ttc": math.inf,
            "drac": 0.0,
            "t_star": math.inf,
            "d_cpa": dist,
        }

    t_star = float(-np.dot(p, v) / v2)
    d_cpa = float(np.linalg.norm(p + v * t_star)) if t_star > 0.0 else dist

    closing = float(-np.dot(p, v) / (dist + 1e-6))
    gap = max(dist - (veh_radius + ped_radius), 0.0)
    if closing > min_closing_speed:
        ttc = gap / closing
        drac = (closing * closing) / (2.0 * max(gap, 0.25))
    else:
        ttc = math.inf
        drac = 0.0

    return {
        "dist": dist,
        "closing": closing,
        "ttc": float(ttc),
        "drac": float(drac),
        "t_star": float(t_star) if t_star > 0.0 else math.inf,
        "d_cpa": d_cpa,
    }


def compute_pair_pet(
    ped_states: Sequence[TrackState],
    veh_states: Sequence[TrackState],
    conflict_radius_m: float = 1.5,
) -> float:
    """Compute approximate Post-Encroachment Time (PET) for one ped-vehicle pair.

    Finds spatial cells where both users' trajectories overlap within
    ``conflict_radius_m`` and returns the smallest positive time gap (seconds)
    between the first user leaving and the second arriving. Returns ``inf`` if
    their paths never share the same conflict point.
    """
    if not ped_states or not veh_states:
        return math.inf

    # Fast spatial check via vectorized pairwise distances (subsample for very long tracks)
    p_step = max(1, len(ped_states) // 120)
    v_step = max(1, len(veh_states) // 120)
    p_sub = ped_states[::p_step]
    v_sub = veh_states[::v_step]

    p_pos = np.array([s.pos_m for s in p_sub], dtype=np.float64)
    v_pos = np.array([s.pos_m for s in v_sub], dtype=np.float64)
    p_t = np.array([s.timestamp_s for s in p_sub], dtype=np.float64)
    v_t = np.array([s.timestamp_s for s in v_sub], dtype=np.float64)

    diff = p_pos[:, None, :] - v_pos[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    matches = np.argwhere(dists <= conflict_radius_m)
    if matches.size == 0:
        return math.inf

    min_pet = math.inf
    # For each matched pair of indices, take the absolute time separation
    dt_mat = np.abs(p_t[matches[:, 0]] - v_t[matches[:, 1]])
    if dt_mat.size > 0:
        min_pet = float(np.min(dt_mat))
    return min_pet


def is_conflict(
    metrics: dict[str, float],
    veh_speed_ms: float,
    nm_cfg: dict[str, Any],
) -> bool:
    """Return True if a pedestrian-vehicle pair meets all near-miss criteria."""
    return (
        metrics["ttc"] < float(nm_cfg.get("ttc_threshold", 2.0))
        and metrics["dist"] < float(nm_cfg.get("dist_threshold", 8.0))
        and metrics["d_cpa"] < float(nm_cfg.get("cpa_threshold", 1.5))
        and veh_speed_ms > float(nm_cfg.get("min_vehicle_speed", 1.5))
    )
