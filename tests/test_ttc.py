"""Unit tests for TTC, CPA, trajectory smoothing, and the event state machine."""

import math
import numpy as np

from src.events import detect_near_miss_events, extract_event_replays
from src.ttc import build_track_states, compute_pair_pet, is_conflict, pair_metrics


def test_ttc_basic_head_on():
    # Car at origin moving +x at 5 m/s, pedestrian 10 m ahead standing still -> TTC = 2.0 s
    m = pair_metrics(
        np.array([10.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([5.0, 0.0]),
        veh_radius=0.0,
        ped_radius=0.0,
    )
    assert abs(m["ttc"] - 2.0) < 1e-6
    assert abs(m["t_star"] - 2.0) < 1e-6
    assert m["d_cpa"] < 1e-6
    # DRAC = closing^2 / (2 * gap) = 25 / 20 = 1.25 m/s^2
    assert abs(m["drac"] - 1.25) < 1e-6


def test_pet_crossing_paths():
    frames = list(range(30))
    times = [i * 0.1 for i in frames]
    # Pedestrian reaches (0, 0) at t=1.0 s, vehicle reaches (0, 0) at t=2.2 s -> PET = 1.2 s
    ped_states = build_track_states(frames, times, 1, "person", [(0.0, -1.0 + t) for t in times])
    veh_states = build_track_states(frames, times, 2, "car", [(-11.0 + 5.0 * t, 0.0) for t in times])
    pet_exact = compute_pair_pet(ped_states, veh_states, conflict_radius_m=0.05)
    assert abs(pet_exact - 1.2) < 1e-6
    # With a 0.5 m conflict circle: ped leaves circle around t=1.4-1.5s, vehicle enters at t=2.1s -> PET=0.7s
    pet_zone = compute_pair_pet(ped_states, veh_states, conflict_radius_m=0.5)
    assert abs(pet_zone - 0.7) < 0.15


def test_ttc_edge_to_edge_clearance():
    # Center gap 10 m, radii sum = 1.4 m -> edge gap = 8.6 m, closing = 5 m/s -> TTC = 1.72 s
    m = pair_metrics([10.0, 0.0], [0.0, 0.0], [0.0, 0.0], [5.0, 0.0], veh_radius=1.0, ped_radius=0.4)
    assert abs(m["ttc"] - (8.6 / 5.0)) < 1e-6


def test_moving_apart_returns_inf():
    m = pair_metrics([10.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0])
    assert math.isinf(m["ttc"])
    assert math.isinf(m["t_star"])


def test_parallel_motion_no_conflict():
    m = pair_metrics([0.0, 5.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0])
    assert math.isinf(m["ttc"])
    assert m["d_cpa"] == 5.0


def test_side_pass_rejected_by_cpa():
    # Car moving +x at 8 m/s passes 5 m beside stationary pedestrian
    m = pair_metrics([10.0, 5.0], [0.0, 0.0], [0.0, 0.0], [8.0, 0.0], veh_radius=1.0, ped_radius=0.4)
    assert abs(m["d_cpa"] - 5.0) < 1e-6
    cfg = {"ttc_threshold": 2.0, "dist_threshold": 15.0, "cpa_threshold": 1.5, "min_vehicle_speed": 1.5}
    assert is_conflict(m, veh_speed_ms=8.0, nm_cfg=cfg) is False


def test_velocity_recovers_known_walking_speed():
    fps = 20.0
    frames = list(range(40))
    times = [i / fps for i in frames]
    # Walking along +y at exactly 1.3 m/s
    pts = [(2.0, 1.3 * t) for t in times]
    states = build_track_states(frames, times, 1, "person", pts, velocity_window_s=0.5)
    # Check mid-track estimate
    assert abs(states[25].speed_ms - 1.3) < 1e-3
    assert abs(states[25].vel_ms[1] - 1.3) < 1e-3


def test_pedestrian_abrupt_heading_reversal():
    fps = 10.0
    frames = list(range(30))
    times = [i / fps for i in frames]
    # Pedestrian walks forward (+x at 1.2 m/s) then abruptly jumps back (-x at 1.2 m/s) at t=1.5s
    pts = [(1.2 * t, 0.0) if t <= 1.5 else (1.2 * 1.5 - 1.2 * (t - 1.5), 0.0) for t in times]
    states = build_track_states(frames, times, 1, "person", pts, velocity_window_s=0.5)
    assert any(s.heading_reversal for s in states[15:])


def test_parked_vehicle_filtered_out():
    m = pair_metrics([2.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.5, 0.0])
    cfg = {"ttc_threshold": 3.0, "dist_threshold": 8.0, "cpa_threshold": 1.5, "min_vehicle_speed": 1.5}
    assert is_conflict(m, veh_speed_ms=0.5, nm_cfg=cfg) is False


def test_event_state_machine_consolidates_single_encounter():
    fps = 10.0
    n = 40
    frames = list(range(n))
    times = [i / fps for i in frames]
    ped_pts = [(2.0, 0.0 + 0.0 * t) for t in times]
    veh_pts = [(-10.0 + 6.0 * t, 0.0) for t in times]

    ped_states = build_track_states(frames, times, 1, "person", ped_pts, velocity_window_s=0.5)
    veh_states = build_track_states(frames, times, 2, "car", veh_pts, velocity_window_s=0.5)
    cfg = {
        "video": {"start_time": "2026-01-15 17:30:00"},
        "near_miss": {
            "ttc_threshold": 2.0,
            "dist_threshold": 8.0,
            "cpa_threshold": 1.5,
            "min_vehicle_speed": 1.5,
            "min_duration_s": 0.3,
            "close_gap_s": 1.0,
            "cooldown_s": 3.0,
            "ped_radius_m": 0.4,
            "vehicle_radii_m": {"car": 1.0},
        },
        "zones": {"crossing_A": [[-1, -2], [6, -2], [6, 2], [-1, 2]]},
        "marked_crossings": ["crossing_A"],
    }
    events, exposure = detect_near_miss_events({1: ped_states, 2: veh_states}, cfg, "test.mp4")
    assert len(events) == 1
    assert events[0]["zone"] == "crossing_A"
    assert events[0]["min_ttc"] < 2.0
    assert exposure[0]["pedestrian_crossings"] == 1
    replays = extract_event_replays(events, {1: ped_states, 2: veh_states}, cfg)
    assert "1" in replays and len(replays["1"]) >= 5
    assert {"t", "px", "py", "vx", "vy", "dist", "ttc", "drac"}.issubset(replays["1"][0].keys())
