"""Unit tests for SVG junction map and printable HTML authority report generation."""

from src.report import build_authority_report_html, render_topdown_svg


def test_svg_and_html_report_generation():
    cfg = {
        "near_miss": {"ttc_threshold": 2.0},
        "calibration": {"roi_m": [[-6, -4], [16, -4], [16, 12], [-6, 12]]},
        "zones": {"crossing_A": [[0, 0], [6, 0], [6, 3], [0, 3]]},
        "marked_crossings": ["crossing_A"],
    }
    events = [
        {
            "event_id": 1,
            "video": "demo.mp4",
            "zone": "crossing_A",
            "veh_class": "car",
            "min_ttc": 0.95,
            "min_dist": 3.1,
            "max_drac": 4.2,
            "x_m": 2.5,
            "y_m": 1.5,
            "is_synthetic": True,
        }
    ]
    hotspots = [
        {
            "rank": 1,
            "zone": "crossing_A",
            "events": 1,
            "zone_score": 0.72,
            "median_ttc_s": 0.95,
            "median_speed_kmh": 34.0,
            "pedestrian_crossings": 12,
            "conflicts_per_100_crossings": 8.33,
        }
    ]
    recs = [
        {
            "zone": "crossing_A",
            "recommendation": "Suggested: Raised crossing",
            "rationale": "Based on 1 event (unit test fixture).",
            "event_count": 1,
            "priority": "High",
        }
    ]
    summary = {
        "video": "demo.mp4",
        "is_synthetic": True,
        "sensitivity": [{"ttc_threshold_s": 2.0, "events_retained": 1, "top_zone": "crossing_A", "ranking": ["crossing_A"]}],
    }

    svg = render_topdown_svg(events, cfg)
    assert "<svg" in svg and "</svg>" in svg
    assert "crossing_A" in svg

    html_doc = build_authority_report_html(events, hotspots, recs, cfg, summary=summary)
    assert "<!DOCTYPE html>" in html_doc
    assert "Synthetic Demo Notice" in html_doc
    assert "Suggested: Raised crossing" in html_doc
    assert "4.2 m/s²" in html_doc
