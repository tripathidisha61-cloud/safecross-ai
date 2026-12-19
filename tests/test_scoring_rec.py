"""Unit tests for scoring, exposure normalization, recommendations, and rider filtering."""

from src.detect_track import Detection, mark_two_wheeler_riders
from src.recommend import recommend_for_zone
from src.scoring import compute_event_severity, is_night_hour, rank_zones, score_events


BASE_CFG = {
    "near_miss": {"ttc_threshold": 2.0, "dist_threshold": 8.0},
    "scoring": {
        "ttc_weight": 0.6,
        "dist_weight": 0.4,
        "vehicle_weight": {"truck": 1.0, "bus": 1.0, "car": 0.8, "motorcycle": 0.6, "bicycle": 0.3},
        "night_hours": [18, 6],
        "night_factor": 1.2,
    },
    "recommendation": {
        "min_events_for_rec": 5,
        "high_speed_kmh": 30.0,
        "low_ttc_s": 1.5,
        "night_share_threshold": 0.5,
        "turning_share_threshold": 0.4,
        "outside_crossing_share_threshold": 0.4,
        "red_signal_share_threshold": 0.3,
    },
}


def test_severity_bounds():
    assert abs(compute_event_severity(0.0, 0.0, BASE_CFG) - 1.0) < 1e-6
    assert abs(compute_event_severity(2.0, 8.0, BASE_CFG) - 0.0) < 1e-6
    mid = compute_event_severity(1.0, 4.0, BASE_CFG)
    assert abs(mid - 0.5) < 1e-6


def test_night_hour_wraparound():
    assert is_night_hour(19, [18, 6]) is True
    assert is_night_hour(2, [18, 6]) is True
    assert is_night_hour(12, [18, 6]) is False
    assert is_night_hour(6, [18, 6]) is False


def test_exposure_normalization():
    events = [
        {"zone": "busy", "min_ttc": 1.0, "min_dist": 3.0, "veh_class": "car", "veh_speed_kmh": 25.0, "wall_time": "2026-01-15 12:00:00"},
        {"zone": "busy", "min_ttc": 1.0, "min_dist": 3.0, "veh_class": "car", "veh_speed_kmh": 25.0, "wall_time": "2026-01-15 12:05:00"},
        {"zone": "quiet", "min_ttc": 1.0, "min_dist": 3.0, "veh_class": "car", "veh_speed_kmh": 25.0, "wall_time": "2026-01-15 12:10:00"},
    ]
    exposure = [
        {"zone": "busy", "pedestrian_crossings": 100},
        {"zone": "quiet", "pedestrian_crossings": 10},
    ]
    score_events(events, BASE_CFG)
    ranked = rank_zones(events, exposure_rows=exposure, cfg=BASE_CFG)
    # Raw score puts busy first, but normalized conflict rate shows quiet is 5x riskier per crossing
    assert ranked[0]["zone"] == "busy"
    by_zone = {r["zone"]: r for r in ranked}
    assert by_zone["busy"]["conflicts_per_100_crossings"] == 2.0
    assert by_zone["quiet"]["conflicts_per_100_crossings"] == 10.0


def test_recommendations_rules_and_min_events():
    few = [{"min_ttc": 1.0, "veh_speed_kmh": 40.0, "is_night": True, "turning": True, "outside_crossing": True, "signal_state": "red"}] * 2
    assert "Insufficient evidence" in recommend_for_zone("z", few, BASE_CFG)[0]["recommendation"]

    many = [
        {
            "min_ttc": 1.1,
            "veh_speed_kmh": 38.0,
            "is_night": True,
            "turning": True,
            "outside_crossing": True,
            "signal_state": "red",
            "clip_path": f"results/clips/e{i}.mp4",
        }
        for i in range(6)
    ]
    recs = recommend_for_zone("crossing_A", many, BASE_CFG)
    titles = " | ".join(r["recommendation"] for r in recs)
    assert "Raised crossing" in titles
    assert "lighting" in titles
    assert "Protected turn phase" in titles
    assert "Relocate, widen, or extend" in titles
    assert "Signal timing" in titles


def test_rider_overlap_exclusion():
    bike = Detection(0, 0.0, 10, "motorcycle", (100, 200, 180, 300), (140, 300))
    rider = Detection(0, 0.0, 11, "person", (110, 175, 170, 275), (140, 275))
    walker = Detection(0, 0.0, 12, "person", (400, 200, 440, 310), (420, 310))
    mark_two_wheeler_riders([bike, rider, walker], overlap_threshold=0.5)
    assert rider.is_rider is True
    assert walker.is_rider is False
