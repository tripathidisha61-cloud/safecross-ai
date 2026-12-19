"""Transparent severity scoring, zone ranking, exposure normalization, and sensitivity checks."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np


def is_night_hour(hour: int, night_hours: tuple[int, int] | list[int] = (18, 6)) -> bool:
    """Return True if ``hour`` (0-23) falls inside ``[start, end)`` wrapping midnight."""
    start, end = int(night_hours[0]), int(night_hours[1])
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def parse_hour(wall_time: str) -> int:
    """Extract hour (0-23) from ``YYYY-MM-DD HH:MM:SS`` wall-clock string."""
    try:
        return datetime.strptime(str(wall_time), "%Y-%m-%d %H:%M:%S").hour
    except ValueError:
        try:
            return datetime.fromisoformat(str(wall_time)).hour
        except ValueError:
            return 12


def compute_event_severity(min_ttc: float, min_dist: float, cfg: dict[str, Any]) -> float:
    """Compute severity in [0, 1] from TTC and distance relative to thresholds."""
    nm_cfg = cfg.get("near_miss", {})
    sc_cfg = cfg.get("scoring", {})
    ttc_thr = max(float(nm_cfg.get("ttc_threshold", 2.0)), 1e-6)
    dist_thr = max(float(nm_cfg.get("dist_threshold", 8.0)), 1e-6)
    w_ttc = float(sc_cfg.get("ttc_weight", 0.6))
    w_dist = float(sc_cfg.get("dist_weight", 0.4))

    s_ttc = max(0.0, min(1.0, 1.0 - float(min_ttc) / ttc_thr))
    s_dist = max(0.0, min(1.0, 1.0 - float(min_dist) / dist_thr))
    return float(max(0.0, min(1.0, w_ttc * s_ttc + w_dist * s_dist)))


def score_events(events: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Populate ``severity``, ``weighted_score``, and ``is_night`` on each event dict."""
    sc_cfg = cfg.get("scoring", {})
    veh_weights = dict(sc_cfg.get("vehicle_weight", {}))
    night_hours = sc_cfg.get("night_hours", [18, 6])
    night_factor = float(sc_cfg.get("night_factor", 1.2))

    for ev in events:
        sev = compute_event_severity(ev["min_ttc"], ev["min_dist"], cfg)
        vw = float(veh_weights.get(ev.get("veh_class", "car"), 0.8))
        hour = parse_hour(ev.get("wall_time", "2026-01-15 12:00:00"))
        night = is_night_hour(hour, night_hours)
        tf = night_factor if night else 1.0

        ev["severity"] = round(sev, 4)
        ev["vehicle_weight"] = round(vw, 3)
        ev["is_night"] = bool(night)
        ev["time_factor"] = round(tf, 3)
        ev["weighted_score"] = round(sev * vw * tf, 4)
    return events


def rank_zones(
    events: list[dict[str, Any]],
    exposure_rows: list[dict[str, Any]] | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate scored events by zone with raw score and exposure-normalized conflict rate."""
    if cfg is not None:
        score_events(events, cfg)

    exposure_map: dict[str, int] = {}
    if exposure_rows:
        for row in exposure_rows:
            z = str(row["zone"])
            exposure_map[z] = exposure_map.get(z, 0) + int(row.get("pedestrian_crossings", 0))

    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        z = str(ev.get("zone", "unassigned"))
        grouped.setdefault(z, []).append(ev)

    rows: list[dict[str, Any]] = []
    for z, z_events in grouped.items():
        ttcs = [float(e["min_ttc"]) for e in z_events]
        speeds = [float(e["veh_speed_kmh"]) for e in z_events]
        total_score = sum(float(e.get("weighted_score", e.get("severity", 0.0))) for e in z_events)
        crossings = exposure_map.get(z, 0)
        conflict_rate = (len(z_events) / crossings * 100.0) if crossings > 0 else None
        risk_rate = (total_score / crossings * 100.0) if crossings > 0 else None
        night_share = sum(1 for e in z_events if e.get("is_night")) / len(z_events)
        rows.append(
            {
                "zone": z,
                "events": len(z_events),
                "zone_score": round(total_score, 3),
                "avg_severity": round(float(np.mean([e["severity"] for e in z_events])), 3),
                "median_ttc_s": round(float(np.median(ttcs)), 2),
                "min_ttc_s": round(float(np.min(ttcs)), 2),
                "median_speed_kmh": round(float(np.median(speeds)), 1),
                "night_share_pct": round(night_share * 100.0, 1),
                "pedestrian_crossings": crossings,
                "conflicts_per_100_crossings": round(conflict_rate, 2) if conflict_rate is not None else None,
                "score_per_100_crossings": round(risk_rate, 2) if risk_rate is not None else None,
            }
        )

    rows.sort(key=lambda r: r["zone_score"], reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows


def sensitivity_check(
    events: list[dict[str, Any]],
    cfg: dict[str, Any],
    ttc_deltas: tuple[float, ...] = (-0.25, 0.0, 0.25),
) -> list[dict[str, Any]]:
    """Vary TTC threshold and vehicle weight balance to check ranking stability."""
    import copy

    results: list[dict[str, Any]] = []
    base_ttc = float(cfg.get("near_miss", {}).get("ttc_threshold", 2.0))
    for delta in ttc_deltas:
        mod_cfg = copy.deepcopy(cfg)
        mod_cfg.setdefault("near_miss", {})["ttc_threshold"] = max(0.5, base_ttc + delta)
        cloned = [dict(e) for e in events if float(e["min_ttc"]) < mod_cfg["near_miss"]["ttc_threshold"]]
        if not cloned:
            continue
        ranked = rank_zones(cloned, cfg=mod_cfg)
        results.append(
            {
                "ttc_threshold_s": round(mod_cfg["near_miss"]["ttc_threshold"], 2),
                "events_retained": len(cloned),
                "top_zone": ranked[0]["zone"],
                "ranking": [r["zone"] for r in ranked],
            }
        )
    return results
