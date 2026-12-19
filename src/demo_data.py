"""Synthetic junction trajectory generator for pipeline smoke tests and UI demos.

All generated rows carry ``is_synthetic=True`` and must NEVER be reported as
real-world validation results.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.ttc import TrackState, build_track_states


def _linear_track(
    track_id: int,
    cls_name: str,
    start_m: tuple[float, float],
    vel_ms: tuple[float, float],
    t_start_s: float,
    duration_s: float,
    fps: float,
    noise_std_m: float,
    rng: np.random.Generator,
    brake_at_s: float | None = None,
    curve_rate_rads: float = 0.0,
) -> list[TrackState]:
    n = max(12, int(round(duration_s * fps)))
    dt = 1.0 / fps
    frames: list[int] = []
    times: list[float] = []
    pts: list[tuple[float, float]] = []

    x, y = start_m
    vx, vy = vel_ms
    for i in range(n):
        t = t_start_s + i * dt
        f_idx = int(round(t * fps))
        if curve_rate_rads != 0.0:
            c = math.cos(curve_rate_rads * dt)
            s = math.sin(curve_rate_rads * dt)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        if brake_at_s is not None and t >= brake_at_s:
            speed = math.hypot(vx, vy)
            new_speed = max(0.4, speed - 3.8 * dt)
            if speed > 1e-6:
                vx, vy = vx * (new_speed / speed), vy * (new_speed / speed)
        x += vx * dt
        y += vy * dt
        nx = x + float(rng.normal(0.0, noise_std_m))
        ny = y + float(rng.normal(0.0, noise_std_m))
        frames.append(f_idx)
        times.append(t)
        pts.append((nx, ny))

    return build_track_states(
        frame_indices=frames,
        timestamps_s=times,
        track_id=track_id,
        cls_name=cls_name,
        world_points_m=pts,
        velocity_window_s=0.5,
        smoothing_method="savgol",
    )


def generate_synthetic_tracks(seed: int = 42, fps: float = 20.0) -> dict[int, list[TrackState]]:
    """Build synthetic pedestrian-vehicle trajectories exercising every zone & rule.

    Scenarios included:
    - High-speed conflicts at ``crossing_A`` (triggers raised-crossing suggestion).
    - Turning-vehicle conflicts at ``left_turn`` (triggers protected turn phase suggestion).
    - Outside-crossing pedestrian conflicts at ``midblock`` (triggers relocate/extend crossing).
    - Lower-volume crossing traffic at ``crossing_B`` for exposure normalization contrast.
    - Non-conflict background pedestrians to produce realistic exposure counts.
    """
    rng = np.random.default_rng(seed)
    tracks: dict[int, list[TrackState]] = {}
    tid = 1

    # 1. Six high-speed crossing_A near-misses (vehicles brake sharply and pass just behind/ahead: realistic 0.35-1.35s TTC)
    for i in range(6):
        t0 = 10.0 + i * 18.0
        veh_cls = "bus" if i in (1, 4) else "car"
        speed = 10.2 + (i % 3) * 0.6  # ~37-41 km/h initial approach
        tracks[tid] = _linear_track(
            tid, "person", (2.2 + (i % 3) * 0.7, 0.35), (0.0, 1.3), t0, 5.0, fps, 0.02, rng
        )
        tid += 1
        tracks[tid] = _linear_track(
            tid, veh_cls, (-14.2 - (i % 3) * 0.9, 2.0), (speed, 0.0), t0, 4.5, fps, 0.025, rng, brake_at_s=t0 + 0.35
        )
        tid += 1

    # 2. Five turning-vehicle near-misses in left_turn zone (evening hours)
    for i in range(5):
        t0 = 140.0 + i * 20.0
        veh_cls = "motorcycle" if i % 2 == 0 else "car"
        tracks[tid] = _linear_track(
            tid, "person", (-3.0 + (i % 2) * 0.7, 4.95), (0.0, 1.25), t0, 5.0, fps, 0.02, rng
        )
        tid += 1
        tracks[tid] = _linear_track(
            tid,
            veh_cls,
            (-12.8 - (i % 2) * 0.5, 4.15),
            (7.0, 1.5),
            t0,
            4.8,
            fps,
            0.025,
            rng,
            curve_rate_rads=0.33,
            brake_at_s=t0 + 0.55,
        )
        tid += 1

    # 3. Five midblock jaywalking conflicts (outside marked crossings)
    for i in range(5):
        t0 = 260.0 + i * 22.0
        veh_cls = "truck" if i == 2 else ("motorcycle" if i % 2 == 0 else "car")
        tracks[tid] = _linear_track(
            tid, "person", (10.5 + (i % 3) * 0.6, 0.45), (0.0, 1.35), t0, 5.0, fps, 0.02, rng
        )
        tid += 1
        tracks[tid] = _linear_track(
            tid, veh_cls, (-4.5 - (i % 2) * 0.7, 2.2), (9.0, 0.0), t0, 4.8, fps, 0.025, rng, brake_at_s=t0 + 0.45
        )
        tid += 1

    # 4. Two lower-speed events at crossing_B
    for i in range(2):
        t0 = 390.0 + i * 25.0
        tracks[tid] = _linear_track(
            tid, "person", (4.8 + i * 0.5, 7.25), (0.0, 1.2), t0, 5.0, fps, 0.02, rng
        )
        tid += 1
        tracks[tid] = _linear_track(
            tid, "car", (-6.8 - i * 0.6, 8.85), (7.1, 0.0), t0, 4.6, fps, 0.025, rng, brake_at_s=t0 + 0.45
        )
        tid += 1

    # 5. Safe background pedestrian crossings for exposure normalization
    for i in range(24):
        zone_x = 1.5 + (i % 5) * 1.0
        t0 = 5.0 + i * 16.0
        tracks[tid] = _linear_track(
            tid, "person", (zone_x, 0.1), (0.0, 1.3), t0, 4.0, fps, 0.02, rng
        )
        tid += 1
    for i in range(10):
        tracks[tid] = _linear_track(
            tid, "person", (2.0 + (i % 4) * 1.2, 7.1), (0.0, 1.25), 12.0 + i * 32.0, 4.0, fps, 0.02, rng
        )
        tid += 1

    return tracks


def attach_synthetic_demo_metadata(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Populate realistic timestamps (mixing day/night hours) on synthetic events only."""
    for idx, ev in enumerate(events):
        if ev["zone"] == "left_turn":
            hr = "19" if idx % 2 == 0 else "20"
            ev["wall_time"] = ev["wall_time"].replace("17:", f"{hr}:").replace("18:", "21:")
        elif ev["zone"] == "crossing_B":
            ev["wall_time"] = ev["wall_time"].replace("17:", "14:")
        elif ev["zone"] == "midblock":
            ev["wall_time"] = ev["wall_time"].replace("17:", "16:")
        elif idx % 3 == 0:
            ev["wall_time"] = ev["wall_time"].replace("17:", "18:")
        ev["is_synthetic"] = True
    return events
